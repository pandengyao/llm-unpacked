#!/usr/bin/env python3
"""RoPE 页的数字：
1. 数值验证：q 转 mθ、k 转 nθ 后，内积只取决于 m − n（随机向量，128 维）；加法式位置编码不满足。
2. 各对维度的转速和波长：θ_i = base^(−2i/d)，波长 λ_i = 2π / θ_i（转一整圈要多少个位置）。
   列出 Qwen3-0.6B（base 1e6，每头 128 维全转）、DeepSeek-V3（base 1e4，单独 64 维）的最快、最慢一对，以及
   在给定训练长度内转不满一圈的有几对。
只用 numpy。"""
import numpy as np

def rope(x, pos, base):
    d = x.shape[-1]
    th = base ** (-np.arange(0, d, 2) / d)
    a = pos * th
    x1, x2 = x[0::2], x[1::2]
    out = np.empty_like(x)
    out[0::2] = x1 * np.cos(a) - x2 * np.sin(a)
    out[1::2] = x1 * np.sin(a) + x2 * np.cos(a)
    return out

g = np.random.default_rng(0)
q, k = g.standard_normal(128), g.standard_normal(128)
print("1. 相隔 5 个位置，整体挪动：")
for m in [5, 105, 10005]:
    print("   RoPE  q@%d k@%d  内积 %.6f" % (m, m - 5, rope(q, m, 1e4) @ rope(k, m - 5, 1e4)))
P = g.standard_normal((20000, 128)) * 0.5
for m in [5, 105, 10005]:
    print("   相加  q@%d k@%d  内积 %.6f" % (m, m - 5, (q + P[m]) @ (k + P[m - 5])))

print("2. 每对维度的波长（转一圈要多少个位置）：")
for name, base, d, L in [("Qwen3-0.6B", 1e6, 128, 32768), ("DeepSeek-V3 的 RoPE 部分", 1e4, 64, 4096), ("RoFormer 原文设置", 1e4, 128, 512)]:
    i = np.arange(d // 2)
    lam = 2 * np.pi * base ** (2 * i / d)
    print("   %s：base %g，%d 维 = %d 对；最快一对波长 %.2f，最慢一对 %.0f；训练长度 %d 内转不满一圈的 %d 对" % (
        name, base, d, d // 2, lam[0], lam[-1], L, int((lam > L).sum())))
