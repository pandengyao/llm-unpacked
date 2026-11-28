"""SmoothQuant 的实测：Qwen3-0.6B-Base 一个线性层（或共用输入的一组线性层）在 per-tensor W8A8 下的迁移强度 α 扫描。

做法和论文第 4 节一致：s_j = max|X_j|^α / max|W_j|^(1-α)，先做等价变换 (X/s)·(W·s)ᵀ，再对两边都用
per-tensor 对称 INT8（格点 -127..127，步长 = 整个张量的 max|·| / 127）。激活的步长按这批 token 的实际最大值定
（相当于 per-tensor 动态量化）。没有做算子融合（数学上等价，这里直接在矩阵上算）。

一组线性层共用一个输入时（q/k/v 共用注意力前 RMSNorm 的输出，gate/up 共用 FFN 前 RMSNorm 的输出），
max|W_j| 取这几个权重矩阵拼在一起后第 j 个输入通道的最大值，和官方实现 smooth_ln_fcs 一致。

用法：
  python3 -I scripts/smoothquant/alpha_sweep.py <模型目录> <test.parquet> <层号> <qkv|gate_up|down> [--json]
不带层号时扫一遍几个候选层，只打印摘要。
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, DATA = sys.argv[1], sys.argv[2]
TOKENS = 512
ALPHAS = [round(0.05 * i, 2) for i in range(21)]


def q8(t):
    """对称、per-tensor、INT8：整个张量一个步长，零点为 0。"""
    step = np.abs(t).max() / 127
    return np.clip(np.rint(t / step), -127, 127) * step


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def tok_rel(a, b):
    """每个 token 单独算相对误差再取中位数：避免少数幅度极大的 token 主导整体范数。"""
    return float(np.median(np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)))


def mods_of(layer, kind):
    if kind == 'qkv':
        a = layer.self_attn
        return [a.q_proj, a.k_proj, a.v_proj]
    if kind == 'gate_up':
        return [layer.mlp.gate_proj, layer.mlp.up_proj]
    return [layer.mlp.down_proj]


def sweep(x, w):
    ref = x @ w.T
    mx = np.abs(x).max(axis=0)
    mw = np.maximum(np.abs(w).max(axis=0), 1e-8)
    base = {'act_max': float(mx.max()), 'w_max': float(mw.max()),
            'act_err': rel(q8(x), x), 'w_err': rel(q8(w), w),
            'out_err': rel(q8(x) @ q8(w).T, ref), 'out_tok': tok_rel(q8(x) @ q8(w).T, ref)}
    rows = []
    for a in ALPHAS:
        s = mx ** a / mw ** (1 - a)
        xs, ws = x / s, w * s
        xq, wq = q8(xs), q8(ws)
        out = xq @ wq.T
        rows.append({'alpha': a, 'act_max': float(np.abs(xs).max()), 'w_max': float(np.abs(ws).max()),
                     'act_err': rel(xq * s, x), 'w_err': rel(wq / s, w),
                     'out_err': rel(out, ref), 'out_tok': tok_rel(out, ref)})
    return mx, mw, base, rows


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
    text = '\n'.join(t for t in pd.read_parquet(DATA)['text'].tolist() if t.strip())
    ids = tok(text, return_tensors='pt').input_ids[0][:TOKENS]

    if len(sys.argv) > 4:
        targets = [(int(sys.argv[3]), sys.argv[4])]
    else:
        targets = [(li, k) for li in (3, 7, 12, 17, 22, 26) for k in ('qkv', 'gate_up', 'down')]
    store, hooks = {}, []
    for li, kind in targets:
        m = mods_of(model.model.layers[li], kind)[0]
        def grab(mod, inp, out, key=(li, kind)):
            store[key] = inp[0].detach().reshape(-1, inp[0].shape[-1]).double().numpy()
        hooks.append(m.register_forward_hook(grab))
    with torch.no_grad():
        model(ids[None])
    for h in hooks:
        h.remove()

    for li, kind in targets:
        x = store[(li, kind)]
        w = np.concatenate([m.weight.detach().double().numpy() for m in mods_of(model.model.layers[li], kind)], axis=0)
        mx, mw, base, rows = sweep(x, w)
        best = min(rows, key=lambda r: r['out_err'])
        r05 = rows[10]
        print(f'第 {li:>2} 层 {kind:<7} 激活通道 max 最大/中位数 {mx.max() / np.median(mx):6.1f}  '
              f'输出误差：不平滑 {base["out_err"]:.4f}（逐 token 中位数 {base["out_tok"]:.4f}），'
              f'α=0.5 {r05["out_err"]:.4f}（{r05["out_tok"]:.4f}），最好 α={best["alpha"]:.2f} {best["out_err"]:.4f}  '
              f'α=0 {rows[0]["out_err"]:.4f}  α=1 {rows[-1]["out_err"]:.4f}', flush=True)
        if len(targets) == 1:
            print('\n  alpha  激活max   权重max   激活误差  权重误差  输出误差  逐token中位数')
            print(f'  不平滑 {base["act_max"]:8.3f} {base["w_max"]:8.4f}  {base["act_err"]:.4f}   {base["w_err"]:.4f}   {base["out_err"]:.4f}   {base["out_tok"]:.4f}')
            for r in rows:
                print(f'  {r["alpha"]:5.2f} {r["act_max"]:8.3f} {r["w_max"]:8.4f}  {r["act_err"]:.4f}   {r["w_err"]:.4f}   {r["out_err"]:.4f}   {r["out_tok"]:.4f}')
            # 交互图用的通道：激活最大的 4 个 + 按激活幅度分位数均匀取的 12 个（从大到小排）
            order = np.argsort(-mx)
            n = len(mx)
            pick = list(order[:4]) + [order[int(q * (n - 1))] for q in np.linspace(0.08, 0.97, 12)]
            print('\n  激活 max 的中位数 %.4f；权重 max 的中位数 %.4f' % (np.median(mx), np.median(mw)))
            if '--json' in sys.argv:
                print('  ch:', json.dumps([int(c) for c in pick]))
                print('  mX:', json.dumps([round(float(mx[c]), 4) for c in pick]))
                print('  mW:', json.dumps([round(float(mw[c]), 5) for c in pick]))
                print('  rows:', json.dumps([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in [dict(base, alpha=None)] + rows], ensure_ascii=False))


if __name__ == '__main__':
    main()
