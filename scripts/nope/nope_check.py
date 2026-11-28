#!/usr/bin/env python3
"""NoPE 页的两条数学事实（只用 numpy，随机权重，不是训练好的模型）：
1. 双向注意力、没有位置编码：把输入顺序打乱，每个词的输出跟着换位置，值完全不变（置换等变）。所以模型分不出顺序。
   因果注意力不满足：打乱顺序，输出会变。
2. 因果注意力 + 输入全相同：每一行都在对同样的 value 求平均，输出完全相同，遮罩本身数不出前面有几个词。
3. Kazemnejad 等 2023（arXiv:2305.19466）定理 1 的构造：key 全相同、value 只在 <bos> 上为 1 → 第 t 个位置输出 1/t。"""
import numpy as np

g = np.random.default_rng(0)
T, d = 8, 16
Wq, Wk, Wv = (g.standard_normal((d, d)) / np.sqrt(d) for _ in range(3))


def attn(X, causal):
    q, k, v = X @ Wq, X @ Wk, X @ Wv
    s = q @ k.T / np.sqrt(d)
    if causal:
        s = np.where(np.tril(np.ones((T, T), bool)), s, -np.inf)
    w = np.exp(s - s.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    return w @ v


X = g.standard_normal((T, d))
perm = g.permutation(T)
for causal in [False, True]:
    a, b = attn(X, causal)[perm], attn(X[perm], causal)
    print("1. %s：打乱顺序后输出和原输出（按同样顺序排）最大差 %.2e" % ("因果" if causal else "双向", np.abs(a - b).max()))

same = np.tile(g.standard_normal(d), (T, 1))
o = attn(same, True)
print("2. 因果 + 8 个相同的输入：各行输出最大差 %.2e" % np.abs(o - o[0]).max())

vals = np.array([1.0] + [0.0] * (T - 1))
out = [vals[: t + 1].mean() for t in range(T)]
print("3. 定理 1 的构造：", " ".join("%.4f" % x for x in out), "= 1/t")
