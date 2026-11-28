"""量化页的实测：Qwen3-0.6B-Base 第 12 层 down_proj，不同位宽、不同粒度的输出误差。

不必下载数据的写法见 README.md。这里假设模型目录和 WikiText-2 的 test.parquet 放在命令行参数里。

用法：python3 -I scripts/quantization/bits_ladder.py <模型目录> <test.parquet>

输出：
1. 一条真实权重（16 个值）和一条真实激活（同一个 token 的 16 个输入通道），给交互图用；
2. 整个矩阵（1024 × 3072）在 2/3/4/8 位、per-tensor / per-row / group 三种粒度下的相对输出误差。
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, DATA = sys.argv[1], sys.argv[2]
LAYER, PROJ = 12, 'mlp.down_proj'
TOKENS = 512


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def q_sym(t, bits, axis=None):
    """对称窄范围：格点 -K..K，K = 2^(b-1)-1，零点为 0。axis=None 表示整个张量共用一组参数。"""
    k = 2 ** (bits - 1) - 1
    mx = np.abs(t).max() if axis is None else np.abs(t).max(axis=axis, keepdims=True)
    step = np.maximum(mx / k, 1e-12)
    return np.clip(np.rint(t / step), -k, k) * step, step


def q_group(w, bits, group):
    """每行沿输入维切成 group 大小的块，每块一组参数（AWQ / GPTQ 常用的 g128）。"""
    k = 2 ** (bits - 1) - 1
    out = w.copy()
    for j in range(0, w.shape[1], group):
        sl = slice(j, min(j + group, w.shape[1]))
        step = np.maximum(np.abs(w[:, sl]).max(axis=1, keepdims=True) / k, 1e-12)
        out[:, sl] = np.clip(np.rint(w[:, sl] / step), -k, k) * step
    return out


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
    text = '\n'.join(t for t in pd.read_parquet(DATA)['text'].tolist() if t.strip())
    ids = tok(text, return_tensors='pt').input_ids[0][:TOKENS]

    captured = {}
    mod = model.model.layers[LAYER]
    for part in PROJ.split('.'):
        mod = getattr(mod, part)
    def grab(m, inp, out):
        # 只记下这一层的输入；hook 返回 None，不替换原来的输出
        captured.setdefault('x', inp[0].detach().reshape(-1, inp[0].shape[-1]).float())

    hook = mod.register_forward_hook(grab)
    with torch.no_grad():
        model(ids[None], labels=ids[None])
    hook.remove()

    x = captured['x'].numpy().astype(np.float64)          # 512 × 3072
    w = mod.weight.detach().float().numpy().astype(np.float64)   # 1024 × 3072
    ref = w @ x.T                                         # 1024 × 512

    print(f'权重 {w.shape}，激活 {x.shape}（{TOKENS} 个 token）')
    print('位宽  粒度          输出相对误差   权重相对误差')
    rows = []
    for bits in (2, 3, 4, 8):
        for name, wq in (
            ('per-tensor', q_sym(w, bits, None)[0]),
            ('per-row', q_sym(w, bits, 1)[0]),
            ('group 128', q_group(w, bits, 128)),
        ):
            out_err = relative((wq @ x.T).ravel(), ref.ravel())
            w_err = relative(wq.ravel(), w.ravel())
            rows.append({'bits': bits, 'granularity': name, 'output': out_err, 'weight': w_err})
            print(f'{bits:>3}   {name:<12} {out_err:12.4f}   {w_err:10.4f}')

    # 交互图用的一条权重：第 20 行（4 位 per-row 误差最接近全部行中位数的一行）的输入通道 1608..1623。
    # 这 16 个通道正好落在第 12 个 128 列的组里，组内最大值就在这 16 个里。
    row, j0 = 20, 1608
    w16 = w[row, j0:j0 + 16]
    print('\n交互图数据（第 %d 行，输入通道 %d..%d）' % (row, j0, j0 + 15))
    print('W:', json.dumps([round(float(v), 6) for v in w16]))
    g = j0 // 128
    print('三种粒度的 max|w|：整个矩阵 %.8f，这一行 %.8f，这一行第 %d 组 %.8f'
          % (np.abs(w).max(), np.abs(w[row]).max(), g, np.abs(w[row, g * 128:(g + 1) * 128]).max()))
    errs = {b: [] for b in (2, 3, 4, 8)}
    for b in errs:
        for i in range(w.shape[0]):
            wq = q_sym(w[i], b, None)[0]
            errs[b].append(relative(wq @ x.T, w[i] @ x.T))
    print('每一行单独算的 per-row 输出相对误差：中位数 / 第 %d 行' % row)
    for b in errs:
        print('  %d 位：%.4f / %.4f' % (b, np.median(errs[b]), errs[b][row]))

    print('\n该层输入通道的幅度（|X| 按通道取最大）：最大 %.2f，中位数 %.2f，最大/中位数 %.1f'
          % (np.abs(x).max(), np.median(np.abs(x).max(axis=0)), np.abs(x).max() / np.median(np.abs(x).max(axis=0))))


if __name__ == '__main__':
    main()
