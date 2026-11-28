"""Qwen3-0.6B-Base 各层线性层输入的激活离群程度，以及 per-tensor W8A8 直接量化的误差。

对每一层的两类输入各量一次：
- q/k/v_proj 的输入（注意力前 RMSNorm 的输出，三个投影共用）
- down_proj 的输入（SwiGLU 的输出）
输出：每个输入通道的 max|X| 的最大值 / 中位数，以及只量化激活（per-tensor 对称 INT8）时这一路的输出相对误差。
用来挑 SmoothQuant 页交互图用哪一层。

用法：python3 -I scripts/smoothquant/outlier_scan.py <模型目录> <test.parquet>
"""
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, DATA = sys.argv[1], sys.argv[2]
TOKENS = 512


def q8(t):
    step = np.abs(t).max() / 127
    return np.clip(np.rint(t / step), -127, 127) * step


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
    text = '\n'.join(t for t in pd.read_parquet(DATA)['text'].tolist() if t.strip())
    ids = tok(text, return_tensors='pt').input_ids[0][:TOKENS]
    store, hooks = {}, []
    for li, layer in enumerate(model.model.layers):
        for name, mod in (('qkv', layer.self_attn.q_proj), ('down', layer.mlp.down_proj)):
            def grab(m, inp, out, key=(li, name)):
                store[key] = inp[0].detach().reshape(-1, inp[0].shape[-1]).double().numpy()
            hooks.append(mod.register_forward_hook(grab))
    with torch.no_grad():
        model(ids[None])
    for h in hooks:
        h.remove()
    print('层  输入      max|X|  通道max中位数  最大/中位数   W8A8 per-tensor 输出误差（只量化激活 / 两边都量化）')
    for li, layer in enumerate(model.model.layers):
        for name, mod in (('qkv', layer.self_attn.q_proj), ('down', layer.mlp.down_proj)):
            x = store[(li, name)]
            w = mod.weight.detach().double().numpy()
            mx = np.abs(x).max(axis=0)
            ref = x @ w.T
            ea = rel(q8(x) @ w.T, ref)
            eb = rel(q8(x) @ q8(w).T, ref)
            print(f'{li:>2}  {name:<5} {mx.max():9.2f}  {np.median(mx):10.3f}  {mx.max() / np.median(mx):10.1f}   {ea:.4f} / {eb:.4f}')
            if mx.max() > 1000:
                big = np.argwhere(np.abs(x) > 100)
                print(f'      |x| > 100 的元素 {len(big)} 个，在 token {sorted(set(big[:, 0].tolist()))}、通道 {sorted(set(big[:, 1].tolist()))}；'
                      f'去掉这些 token 后通道 max 的最大值 {np.delete(np.abs(x), sorted(set(big[:, 0].tolist())), axis=0).max():.2f}')


if __name__ == '__main__':
    main()
