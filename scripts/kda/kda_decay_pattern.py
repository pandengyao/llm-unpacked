# KDA 页交互图 KdaDecay 用的数（示意，门取常数）。
# KDA（Kimi Linear 论文，arXiv:2510.26692，§3 式 1）把 Gated DeltaNet 的标量门 α_t 换成向量门 Diag(α_t)，每个 key 维度一个保留率。
# 只看衰减这一半（去掉 delta 项）：t 时刻的 query 给 Δ 步以前写入的 token i 的权重是
#   Σ_j q_j k_ij · Π_{s=i+1..t} α_{s,j}
# 门取常数 α_j 时，第 j 维的写入隔 Δ 步还剩 α_j^Δ。假设 q、k 的乘积只落在所选的两维上、各占一半，
# 权重随距离的曲线就是这两维 α_j^Δ 的平均。GDN 的一个头只有一个 α，所有维度同一条曲线。
# 打印三种“只看哪两维”的半衰距离（权重降到距离 0 时一半的距离）和 32 步以前剩多少，和交互图里现算的数核对。
# 用法：python3 -I scripts/kda/kda_decay_pattern.py
import numpy as np

KDA = np.array([0.5, 0.7, 0.82, 0.9, 0.95, 0.98, 0.993, 0.999])
GDN = np.full(8, 0.9)
PICKS = {'最快的两维': [0, 1], '中间两维': [3, 4], '最慢的两维': [6, 7]}


def curve(alpha, dims, dt):
    return float(np.mean(alpha[dims] ** dt))


def half(alpha, dims):
    lo, hi = 0.0, 1e5
    for _ in range(200):
        mid = (lo + hi) / 2
        if curve(alpha, dims, mid) > 0.5:
            lo = mid
        else:
            hi = mid
    return lo


for name, alpha in [('GDN（整头一个门 0.9）', GDN), ('KDA（每维一个门）', KDA)]:
    print(f'== {name}')
    for label, dims in PICKS.items():
        print(f'  {label}：半衰距离 {half(alpha, dims):.1f} 步，32 步以前剩 {curve(alpha, dims, 32) * 100:.1f}%，'
              f'63 步以前剩 {curve(alpha, dims, 63) * 100:.1f}%')

print('\n== 状态大小（和长度无关，按 float32；config 字段见 docs/research/kv-cache-per-model-2026-11.md）')
for name, layers, heads in [('Kimi K3.1 Pro', 69, 96), ('GLM-5.3-Flash', 34, 64)]:
    n = layers * heads * 128 * 128
    print(f'  {name}：{layers} 层 × {heads} 头 × 128 × 128 = {n:,} 个数 = {n * 4 / 2**20:.0f} MiB')
print('  门的开销：GDN 每个 token 每个头 1 个 α，KDA 是 128 个；状态大小两者相同。')
