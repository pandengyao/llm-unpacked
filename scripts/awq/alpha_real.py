"""AWQ 机制在真实一层上的实测：Qwen3-0.6B-Base 第 12 层 mlp.down_proj（1024 × 3072），每组 128 个、对称 absmax 格点。

1. 照 AWQ 论文表 2 的做法：按校准激活的平均幅度挑出 1% 的输入通道（31 个），只给它们乘 s，
   看 (a) 步长 Δ 变了的组占比，(b) 这些组的平均 Δ'/Δ，(c) 平均 Δ'/(Δ·s)（显著通道误差上界的比值），
   (d) 这一层的输出相对误差。3 位和 4 位各一遍。
2. AWQ 的搜索空间：s = mean|X|^α，再除以 sqrt(max s · min s) 归一化（官方 auto_scale.py），α 从 0 到 1 扫描。

量化规则：对称窄范围，K = 2^(b−1) − 1，Δ = 组内 max|w| / K，取最近格点；没有裁剪搜索。
输入：WikiText-2 测试集开头 512 个 token 在这一层的真实输入。这一层只是一个例子，不代表整个模型。

用法：python3 -I scripts/awq/alpha_real.py <模型目录> <test.parquet>
"""
import sys

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL, DATA = sys.argv[1], sys.argv[2]
LAYER = 12
TOKENS = 512
GROUP = 128


def steps_of(w, bits):
    k = 2 ** (bits - 1) - 1
    g = w.reshape(w.shape[0], -1, GROUP)
    return np.maximum(np.abs(g).max(axis=2) / k, 1e-12)       # (rows, groups)


def q_group(w, bits):
    k = 2 ** (bits - 1) - 1
    st = steps_of(w, bits)
    g = w.reshape(w.shape[0], -1, GROUP)
    return (np.clip(np.rint(g / st[:, :, None]), -k, k) * st[:, :, None]).reshape(w.shape)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation='eager').eval()
    text = '\n'.join(t for t in pd.read_parquet(DATA)['text'].tolist() if t.strip())
    ids = tok(text, return_tensors='pt').input_ids[0][:TOKENS]
    mod = model.model.layers[LAYER].mlp.down_proj
    store = {}
    def grab(m, inp, out):
        # 只记下输入；返回 None，不替换这一层的输出
        store.setdefault('x', inp[0].detach().reshape(-1, inp[0].shape[-1]))

    h = mod.register_forward_hook(grab)
    with torch.no_grad():
        model(ids[None])
    h.remove()
    x = store['x'].double().numpy()
    w = mod.weight.detach().double().numpy()
    ref = w @ x.T                                  # (out, tokens)
    sx = np.abs(x).mean(axis=0)
    n_sal = int(round(0.01 * w.shape[1]))
    sal = np.argsort(-sx)[:n_sal]
    print(f'第 {LAYER} 层 down_proj：权重 {w.shape}，{TOKENS} 个 token；mean|X| 中位数 {np.median(sx):.3f}，'
          f'最大 {sx.max():.2f}；显著通道 {n_sal} 个（mean|X| 最大的 1%）')

    for bits in (3, 4):
        st0 = steps_of(w, bits)
        touched = np.zeros(st0.shape, bool)
        touched[:, np.unique(sal // GROUP)] = True
        print(f'\n{bits} 位、g{GROUP}：只把 1% 显著通道乘 s（同 AWQ 表 2 的做法）')
        print('   s    Δ 变了的组   这些组平均 Δ\'/Δ   平均 Δ\'/(Δ·s)   输出相对误差')
        for s in (1, 1.25, 1.5, 2, 4, 8):
            sv = np.ones(w.shape[1])
            sv[sal] = s
            ws = w * sv
            st = steps_of(ws, bits)
            ratio = (st / st0)[touched]
            changed = float((ratio > 1 + 1e-9).mean())
            out = rel((q_group(ws, bits) / sv) @ x.T, ref)
            print(f'  {s:<5} {changed * 100:9.1f}%   {ratio.mean():14.3f}   {(ratio / s).mean():14.3f}   {out:12.4f}')

    print('\nAWQ 搜索空间：s = mean|X|^α 归一化后，α 扫描（4 位、3 位）')
    print('  alpha   4 位输出误差   3 位输出误差')
    for i in range(21):
        a = i / 20
        s = np.maximum(sx, 1e-4) ** a
        s = s / np.sqrt(s.max() * s.min())
        e4 = rel((q_group(w * s, 4) / s) @ x.T, ref)
        e3 = rel((q_group(w * s, 3) / s) @ x.T, ref)
        print(f'  {a:5.2f}   {e4:10.4f}   {e3:10.4f}')


if __name__ == '__main__':
    main()
