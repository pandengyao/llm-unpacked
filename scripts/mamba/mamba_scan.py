# Mamba 页交互图 MambaScan 用的数（示意）。
# 单个通道、状态维度 N = 1、A = −1、B = 1 时，Mamba 的选择性 SSM 按零阶保持（ZOH）离散化（Gu、Dao 2023，arXiv:2312.00752，式 4、定理 1）：
#   a_t = exp(−Δ_t)，  B̄_t = 1 − a_t，  h_t = a_t h_{t−1} + (1 − a_t) x_t
# 展开成矩阵 y = M x：M_ij = (1 − a_j) · Π_{s=j+1..i} a_s（j ≤ i）。这就是 Mamba-2 说的“半可分矩阵”/带衰减遮罩的注意力矩阵（arXiv:2405.21060 §3、§5）。
# 12 个词：第 1、4、8 个是要记的（A、B、C），其余是填充词。三种 Δ：固定 0.1、固定 2、选择性（要记的词 0.7，填充词 0.005）。
# 打印最后一行（h_12 里各词的权重）的汇总，和交互图里现算的数核对；也检查固定 Δ 时 M 每条斜线是否相等（即卷积）。
# 用法：python3 -I scripts/mamba/mamba_scan.py
import numpy as np

T = 12
CONTENT = [0, 3, 7]
opts = {
    '固定 Δ = 0.1': np.full(T, 0.1),
    '固定 Δ = 2': np.full(T, 2.0),
    '选择性': np.array([0.7 if i in CONTENT else 0.005 for i in range(T)]),
}
for name, d in opts.items():
    a = np.exp(-d); b = 1 - a
    M = np.zeros((T, T))
    for i in range(T):
        for j in range(i + 1):
            M[i, j] = b[j] * np.prod(a[j + 1:i + 1])
    # 递推和矩阵形式一致
    h = 0.0; x = np.random.default_rng(0).normal(size=T); ys = []
    for t in range(T):
        h = a[t] * h + b[t] * x[t]; ys.append(h)
    assert np.allclose(M @ x, ys)
    w = M[-1]
    toeplitz = all(np.allclose(np.diag(M, -k), np.diag(M, -k)[0]) for k in range(T))
    print(f'{name}：要记的三个词合计 {w[CONTENT].sum() * 100:.1f}%，填充词合计 {(w.sum() - w[CONTENT].sum()) * 100:.1f}%，'
          f'A {w[0] * 100:.1f}%、B {w[3] * 100:.1f}%、C {w[7] * 100:.1f}%，最后一个词 {w[-1] * 100:.1f}%；斜线相等（卷积）：{toeplitz}')

print('\n== Nemotron 3 Ultra 的状态（config：48 个 mamba 块，mamba_num_heads 256，mamba_head_dim 64，ssm_state_size 128）')
n = 48 * 256 * 64 * 128
print(f'  48 × 256 × 64 × 128 = {n:,} 个数，float32 是 {n * 4 / 2**20:.0f} MiB，和长度无关')
per = 12 * 2 * 128 * 2 * 2
print(f'  12 个注意力层每 token：12 × 2 组 × 128 维 × K、V × 2 字节 = {per:,} 字节 = {per / 1024:.0f} KiB；131,072 个 token 是 {per * 131072 / 2**30:.1f} GiB')
