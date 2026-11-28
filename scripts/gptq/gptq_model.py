"""Qwen3-0.6B-Base 的 RTN 与 GPTQ（4 位、group 128）实测：单层输出误差 + 整模型困惑度。

GPTQ 按论文第 4 节的算法实现（逐列量化、用逆 Hessian 的 Cholesky 因子上三角信息补偿尚未量化的列、
每 128 列做一次块外更新、Hessian 对角线加 1% 阻尼）。逐层推进：量化完一个 Transformer 块后，
用已经量化过的模型重新算下一块的输入，和论文第 5 节的“逐块传递”一致。

用法：python3 -I scripts/gptq/gptq_model.py <模型目录> <test.parquet> [<train.parquet>]

输出：
1. 第 12 层 mlp.down_proj 上，per-row 与 g128 两种粒度下 RTN / GPTQ 的输出相对误差；
2. 整模型 4 位量化后的 WikiText-2 困惑度：RTN 与 GPTQ，两种粒度。
"""
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, DATA = sys.argv[1], sys.argv[2]
BITS = 4
GROUP = 128
CALIB_TOKENS = 512
EVAL_SEQ, EVAL_NSEQ = 1024, 4


def gptq(W, X, bits=BITS, group=None, damp=0.01, blocksize=128):
    """W: (out, in) float32；X: (tokens, in) float32。对称窄范围格点，零点为 0。"""
    W = W.astype(np.float32).copy()
    out_dim, in_dim = W.shape
    k = 2 ** (bits - 1) - 1
    X = X.astype(np.float32)
    H = 2 * (X.T @ X)
    d = np.diag(H).copy()
    H[np.diag_indices_from(H)] += damp * d.mean()
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T   # 上三角，含逆 Hessian 的信息
    Wq = np.zeros_like(W)
    Err = np.zeros_like(W)

    def scale_of(col_slice):
        if group:
            j0 = col_slice.start
            g = j0 // group
            sl = slice(g * group, min((g + 1) * group, in_dim))
            return np.maximum(np.abs(W[:, sl]).max(axis=1, keepdims=True), 1e-12) / k
        return np.maximum(np.abs(W).max(axis=1, keepdims=True), 1e-12) / k

    for i1 in range(0, in_dim, blocksize):
        i2 = min(i1 + blocksize, in_dim)
        W1 = W[:, i1:i2].copy()
        Err1 = np.zeros_like(W1)
        H1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            w = W1[:, i]
            step = scale_of(slice(col, col + 1))[:, 0]
            q = np.clip(np.rint(w / step), -k, k) * step
            Wq[:, col] = q
            e = (w - q) / H1[i, i]
            Err1[:, i] = e
            W1[:, i:] -= np.outer(e, H1[i, i:])
        Err[:, i1:i2] = Err1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Wq, scale_of(slice(0, 1))[:, 0]


def rtn(W, bits=BITS, group=None):
    k = 2 ** (bits - 1) - 1
    W = W.astype(np.float32)
    if not group:
        step = np.maximum(np.abs(W).max(axis=1, keepdims=True), 1e-12) / k
        return np.clip(np.rint(W / step), -k, k) * step
    out = W.copy()
    for j in range(0, W.shape[1], group):
        sl = slice(j, min(j + group, W.shape[1]))
        step = np.maximum(np.abs(W[:, sl]).max(axis=1, keepdims=True), 1e-12) / k
        out[:, sl] = np.clip(np.rint(W[:, sl] / step), -k, k) * step
    return out


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def linear_modules(model):
    for layer in model.model.layers:
        a = layer.self_attn
        m = layer.mlp
        yield from (a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj)


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
    text = '\n'.join(t for t in pd.read_parquet(DATA)['text'].tolist() if t.strip())
    ids = tok(text, return_tensors='pt').input_ids[0]
    chunks = [ids[i * EVAL_SEQ:(i + 1) * EVAL_SEQ] for i in range(EVAL_NSEQ)]
    calib = ids[CALIB_TOKENS:CALIB_TOKENS * 2]

    @torch.no_grad()
    def ppl(label, mdl):
        nll, n = 0.0, 0
        for c in chunks:
            out = mdl(c[None], labels=c[None])
            nll += out.loss.item() * (len(c) - 1)
            n += len(c) - 1
        v = math.exp(nll / n)
        print(f'  困惑度 {label}: {v:.3f}', flush=True)
        return v

    print('全精度基线', flush=True)
    ppl('16 位', model)

    # 单层对照
    lin = model.model.layers[12].mlp.down_proj
    store = {}
    def grab_in(m, inp, out):
        store.setdefault('x', inp[0].detach().reshape(-1, inp[0].shape[-1]).float())

    hook = lin.register_forward_hook(grab_in)
    with torch.no_grad():
        model(calib[None])
    hook.remove()
    X = store['x'].numpy().astype(np.float32)
    W = lin.weight.detach().float().numpy()
    ref = W @ X.T
    print('\n第 12 层 mlp.down_proj（%d × %d，%d 个校准 token）' % (W.shape[0], W.shape[1], X.shape[0]))
    for gran in (None, GROUP):
        name = 'per-row' if gran is None else f'g{GROUP}'
        t1 = time.time()
        wq_g, _ = gptq(W, X, group=gran)
        print(f'  {name}: RTN {rel(rtn(W, group=gran) @ X.T, ref):.4f}  GPTQ {rel(wq_g @ X.T, ref):.4f}'
              f'  （GPTQ 用了 {time.time() - t1:.1f} s）', flush=True)

    # 整模型：逐块量化并传递
    for gran in (None, GROUP):
        name = 'per-row' if gran is None else f'g{GROUP}'
        model2 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
        mods = list(linear_modules(model2))
        for li in range(len(model2.model.layers)):
            block = mods[li * 7:(li + 1) * 7]
            store = {}
            hooks = []
            for mi, mm in enumerate(block):
                def grab(m, inp, out, key=f'{li}-{mi}'):
                    store.setdefault(key, inp[0].detach().reshape(-1, inp[0].shape[-1]).float())
                hooks.append(mm.register_forward_hook(grab))
            with torch.no_grad():
                model2(calib[None])
            for h in hooks:
                h.remove()
            for mi, mm in enumerate(block):
                Xb = store[f'{li}-{mi}'].numpy().astype(np.float32)
                Wh = mm.weight.detach().float().numpy()
                wq, _ = gptq(Wh, Xb, group=gran)
                mm.weight.data = torch.from_numpy(wq.astype(np.float32)).to(mm.weight.dtype)
        ppl(f'GPTQ 4 位 {name}（{time.time() - t0:.0f} s）', model2)
        del model2

        model3 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
        for mm in linear_modules(model3):
            Wh = mm.weight.detach().float().numpy()
            mm.weight.data = torch.from_numpy(rtn(Wh, group=gran).astype(np.float32)).to(mm.weight.dtype)
        ppl(f'RTN 4 位 {name}', model3)
        del model3


if __name__ == '__main__':
    main()
