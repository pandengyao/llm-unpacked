"""Qwen3-0.6B-Base 整模型只量化权重：RTN、GPTQ、AWQ（简化版）的 WikiText-2 困惑度。

和论文一致的地方：
- 格点：每组非对称 min-max（步长 Δ = (max − min) / (2^b − 1)，整数零点 z = round(−min / Δ)），
  组沿输入维切，group 128；"per-row" 表示每个输出通道（每行）一组。GPTQ 论文第 5 节、AWQ 论文第 5.1 节。
- GPTQ：论文第 4 节算法 1。H = 2XXᵀ，对角线加 1% 平均对角值的阻尼，逆 Hessian 取 Cholesky 上三角，
  每 128 列做一次块外更新；分组时，每到一组的第一列，用当时已经补偿过的权重定这一组的格点（官方 gptq.py 的做法）。
  逐块推进：一个 Transformer 块里的 7 个线性层用同一份块输入统计 H，量化完再用量化后的块算下一块的输入（第 5 节）。
- AWQ：论文第 3.2 节式 (4)(5)。s = mean|X|^α（再除以 sqrt(max s · min s) 归一化，官方 auto_scale.py 的做法），
  α 在 {0, 0.05, …, 0.95} 里搜索，目标是这一组线性层的输出平方误差。共用一个输入的线性层一起缩放：
  q/k/v（1/s 并进前面的 RMSNorm）、gate/up（并进 FFN 前的 RMSNorm）、down（并进 up_proj 的输出行）。
  o_proj 不缩放：Qwen3-0.6B 的 v_proj 输出 1024 维、o_proj 输入 2048 维，官方实现在形状不一致时也跳过。
  没有实现官方的权重裁剪搜索（auto_clip），所以这里的 AWQ 比官方版本弱一些。
  AWQ 的块输入用全精度模型的（官方实现也是先在全精度模型上搜缩放，最后统一量化）。

和论文不同的地方（受限于一台 M2 笔记本的 CPU）：
- 校准数据：C4 英文验证集第一个分片里随机取 32 段、每段 512 个 token（GPTQ 论文用 C4 训练集 128 段 × 2048）。
  AWQ 搜索 α 时只用其中 4 段（2048 个 token）算误差。
- 评测：WikiText-2 raw 测试集开头 8 × 1024 个 token（和本站 GQA 页同一口径），float32。

用法：python3 -I scripts/gptq/ptq_model.py <模型目录> <wikitext test.parquet> <c4-validation.00000-of-00008.json.gz>
"""
import gzip
import json
import math
import random
import sys
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, WIKI, C4 = sys.argv[1], sys.argv[2], sys.argv[3]
NSEG, SEG = 32, 512
AWQ_SEG = 4
EVAL_SEQ, EVAL_NSEQ = 1024, 8
BATCH = 8
torch.manual_seed(0)
torch.set_grad_enabled(False)


# ---------- 量化器 ----------
def qparams(w, bits):
    """w: (rows, cols)。每行一组非对称 min-max 参数（min/max 包含 0，和官方 GPTQ/AWQ 一样）。"""
    maxq = 2 ** bits - 1
    lo = torch.clamp(w.min(dim=1, keepdim=True).values, max=0)
    hi = torch.clamp(w.max(dim=1, keepdim=True).values, min=0)
    scale = (hi - lo) / maxq
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    zero = torch.round(-lo / scale)
    return scale, zero, maxq


def fake_q(w, scale, zero, maxq):
    q = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
    return scale * (q - zero)


def rtn(w, bits, group):
    if group is None:
        return fake_q(w, *qparams(w, bits))
    out = torch.empty_like(w)
    for j in range(0, w.shape[1], group):
        sl = slice(j, j + group)
        out[:, sl] = fake_q(w[:, sl], *qparams(w[:, sl], bits))
    return out


def gptq(w, H, bits, group, blocksize=128, damp=0.01):
    W = w.clone().float()
    H = H.clone()
    cols = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(cols)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    params = qparams(W, bits) if group is None else None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        H1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if group is not None and (i1 + i) % group == 0:
                params = qparams(W[:, i1 + i:i1 + i + group] if i == 0 else
                                 torch.cat([W1[:, i:], W[:, i2:]], dim=1)[:, :group], bits)
            wcol = W1[:, i]
            q = fake_q(wcol[:, None], *params)[:, 0]
            Q1[:, i] = q
            err = (wcol - q) / H1[i, i]
            W1[:, i:] -= err[:, None] @ H1[i, i:][None, :]
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


def awq_scale_search(ws, x_full, x_loss, bits, group):
    """ws: 共用输入的几个权重矩阵；x_full: (n, in) 全部校准输入；x_loss: 算误差用的子集。返回最好的 s 和 α。"""
    sx = x_full.abs().mean(dim=0)
    W = torch.cat(ws, dim=0)
    ref = x_loss @ W.T
    best = (float('inf'), None, None)
    for i in range(20):
        a = i / 20
        s = sx.pow(a).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()
        weff = rtn(W * s, bits, group) / s
        loss = (x_loss @ weff.T - ref).pow(2).mean().item()
        if loss < best[0]:
            best = (loss, s, a)
    return best[1], best[2]


# ---------- 数据 ----------
def load_data(tok):
    text = '\n'.join(t for t in pd.read_parquet(WIKI)['text'].tolist() if t.strip())
    ids = tok(text, return_tensors='pt').input_ids[0]
    evals = [ids[i * EVAL_SEQ:(i + 1) * EVAL_SEQ] for i in range(EVAL_NSEQ)]
    docs = []
    with gzip.open(C4, 'rt') as f:
        for line in f:
            docs.append(json.loads(line)['text'])
            if len(docs) >= 20000:
                break
    rng = random.Random(0)
    segs = []
    while len(segs) < NSEG:
        d = tok(docs[rng.randrange(len(docs))], return_tensors='pt').input_ids[0]
        if len(d) > SEG:
            j = rng.randrange(len(d) - SEG)
            segs.append(d[j:j + SEG])
    return evals, torch.stack(segs)


def ppl(model, evals):
    nll, n = 0.0, 0
    for c in evals:
        out = model(c[None], labels=c[None])
        nll += out.loss.item() * (len(c) - 1)
        n += len(c) - 1
    return math.exp(nll / n)


# ---------- 逐块推进 ----------
class Stop(Exception):
    pass


def block_inputs(model, calib):
    """抓第 0 块的输入（嵌入）和调用参数。"""
    layer0 = model.model.layers[0]
    caught = {}

    def pre(mod, args, kwargs):
        caught.setdefault('h', []).append(args[0] if args else kwargs['hidden_states'])
        caught['kw'] = {k: v for k, v in kwargs.items() if k != 'hidden_states'}
        raise Stop

    h = layer0.register_forward_pre_hook(pre, with_kwargs=True)
    for b in range(0, len(calib), BATCH):
        try:
            model(calib[b:b + BATCH], use_cache=False)
        except Stop:
            pass
    h.remove()
    return torch.cat(caught['h']), caught['kw']


def run_layer(layer, hs, kw):
    outs = []
    for b in range(0, len(hs), BATCH):
        o = layer(hs[b:b + BATCH], **kw)
        outs.append(o[0] if isinstance(o, tuple) else o)
    return torch.cat(outs)


def linears(layer):
    a, m = layer.self_attn, layer.mlp
    return {'q': a.q_proj, 'k': a.k_proj, 'v': a.v_proj, 'o': a.o_proj,
            'gate': m.gate_proj, 'up': m.up_proj, 'down': m.down_proj}


def collect(layer, hs, kw, want_x=False):
    """跑一遍这一块，给每个线性层累积 H = 2XXᵀ / n；want_x 时把输入也留下（AWQ 用）。"""
    mods = linears(layer)
    H = {k: torch.zeros(m.in_features, m.in_features) for k, m in mods.items()}
    cnt = {k: 0 for k in mods}
    xs = {k: [] for k in mods}
    hooks = []
    for k, m in mods.items():
        def f(mod, inp, out, k=k):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            n = x.shape[0]
            H[k] *= cnt[k] / (cnt[k] + n)
            cnt[k] += n
            x2 = math.sqrt(2 / cnt[k]) * x
            H[k] += x2.T @ x2
            if want_x and k in ('q', 'gate', 'down'):
                xs[k].append(x)
        hooks.append(m.register_forward_hook(f))
    out = run_layer(layer, hs, kw)
    for h in hooks:
        h.remove()
    return H, ({k: torch.cat(v) for k, v in xs.items() if v} if want_x else None), out


def quantize_model(method, bits, group, calib, evals):
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
    if method == 'rtn':
        for layer in model.model.layers:
            for m in linears(layer).values():
                m.weight.data = rtn(m.weight.data, bits, group)
        return ppl(model, evals), time.time() - t0, None
    hs, kw = block_inputs(model, calib)
    alphas = []
    for li, layer in enumerate(model.model.layers):
        mods = linears(layer)
        if method == 'gptq':
            H, _, _ = collect(layer, hs, kw)
            for k, m in mods.items():
                m.weight.data = gptq(m.weight.data, H[k], bits, group)
            hs = run_layer(layer, hs, kw)          # 用量化后的块算下一块的输入
        else:  # awq
            _, X, out_fp = collect(layer, hs, kw, want_x=True)
            nl = AWQ_SEG * SEG
            for names in (('q', 'k', 'v'), ('gate', 'up'), ('down',)):
                xf = X[names[0]]
                s, a = awq_scale_search([mods[n].weight.data for n in names], xf, xf[:nl], bits, group)
                alphas.append(a)
                for n in names:
                    w = mods[n].weight.data
                    mods[n].weight.data = rtn(w * s, bits, group) / s   # = Q(W·s)·diag(1/s)，等价于把 1/s 并进前一个算子
            mods['o'].weight.data = rtn(mods['o'].weight.data, bits, group)
            hs = out_fp                             # 全精度块的输出作为下一块的输入
        print(f'    第 {li} 块完成（{time.time() - t0:.0f} s）', flush=True)
    return ppl(model, evals), time.time() - t0, alphas


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    evals, calib = load_data(tok)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
    print(f'16 位基线困惑度：{ppl(base, evals):.3f}', flush=True)
    del base
    configs = [(4, 128), (3, 128), (4, None), (3, None)]
    for bits, group in configs:
        gname = 'per-row' if group is None else f'g{group}'
        for method in ('rtn', 'gptq', 'awq'):
            if method == 'awq' and group is None:
                continue
            p, dt, alphas = quantize_model(method, bits, group, calib, evals)
            extra = ''
            if alphas:
                extra = '  α 的中位数 %.2f（q/k/v %.2f，gate/up %.2f，down %.2f）' % (
                    sorted(alphas)[len(alphas) // 2],
                    sorted(alphas[0::3])[len(alphas[0::3]) // 2], sorted(alphas[1::3])[len(alphas[1::3]) // 2],
                    sorted(alphas[2::3])[len(alphas[2::3]) // 2])
            print(f'{bits} 位 {gname:<8} {method.upper():<5} 困惑度 {p:10.3f}（{dt:.0f} s）{extra}', flush=True)


if __name__ == '__main__':
    main()
