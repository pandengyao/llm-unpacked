# 残差流加宽：混合矩阵连乘以后，信号被放大多少倍。
# 依据 mHC 论文（DeepSeek-AI，arXiv:2512.24880）：
#   §4.1 式 (6)：把混合矩阵限制成双随机矩阵（元素 ≥ 0，每行、每列和都为 1）；
#         性质 1：谱范数 ≤ 1（非扩张）；性质 2：双随机矩阵相乘仍是双随机矩阵。
#   §5.2 与图 3(b)：27B 模型上不加约束的 HC，复合映射的 Amax Gain Magnitude（行和的最大绝对值）峰值接近 3000；
#         mHC 图 7(b) 的峰值约 1.6（Sinkhorn 只做 20 次迭代带来的偏差）。
#   我们复现的是同样的度量：把 L 个矩阵乘起来，取行和绝对值的最大值。
# 用法：python3 -I gain_growth.py
import numpy as np

rng = np.random.default_rng(11)

def amax_gain(M):
    return float(np.abs(M.sum(axis=1)).max())

def sinkhorn(W, iters=20):
    P = np.exp(W - W.max())
    for _ in range(iters):
        P = P / P.sum(axis=1, keepdims=True)
        P = P / P.sum(axis=0, keepdims=True)
    return P

n = 4
layers = [8, 16, 32, 48, 64, 96]

print('== 单个矩阵的 Amax gain（4×4）')
print('  随便初始化（标准正态 × 0.5）：', round(amax_gain(rng.normal(size=(n, n)) * 0.5), 3))
print('  每个矩阵都往「放大一点」偏（单位阵 + 0.05×随机）：')
M = np.eye(n) + 0.05 * rng.normal(size=(n, n))
print('    单个矩阵 gain =', round(amax_gain(M), 3), '；64 层连乘 =', f'{amax_gain(np.linalg.matrix_power(M, 64)):.2e}')
N = np.array([[2., -1.], [-1., 2.]])
print('  只要求行和、列和都为 1 但有负数：[[2,−1],[−1,2]] 的谱范数是', f'{np.linalg.norm(N, 2):.0f}',
      '，L 次幂的谱范数是', f'{np.linalg.norm(np.linalg.matrix_power(N, 2), 2):.0f}', '(L=2)',
      f'{np.linalg.norm(np.linalg.matrix_power(N, 8), 2):.3g}', '(L=8)',
      '(特征值是 3 和 1，所以是 3^L；转成 Amax gain 时正负会互相抵消，这个例子只看谱范数)')

print('\n== 学出来的混合矩阵连乘：HC（不加约束）vs mHC（Sinkhorn 投影到双随机矩阵）')
print('   层数    HC 的 Amax gain      mHC 的 Amax gain')
for L in layers:
    g_hc, g_mhc = [], []
    for _ in range(20):
        # 每次连乘都用一个新矩阵（论文的复合映射就是每层一个矩阵连乘）
        Mh = np.eye(n); Mm = np.eye(n)
        for _ in range(L):
            W = rng.normal(size=(n, n)) * 0.35
            Mh = Mh @ (np.eye(n) + W)
            Mm = Mm @ sinkhorn(W)
        g_hc.append(amax_gain(Mh)); g_mhc.append(amax_gain(Mm))
    print(f'  {L:5d}      {np.mean(g_hc):10.3g}          {np.mean(g_mhc):.3f}')

print('\n  说明：这里的 HC 矩阵取「单位阵 + 0.35×随机」，不代表论文里学到的具体矩阵；')
print('  论文在 27B 模型上实测的峰值是 ≈3000（图 3b），mHC 是 ≈1.6（图 7b，Sinkhorn 20 次迭代的偏差）。')
print('  这里要看的只是「连乘以后会不会越乘越大」这一件事的定性差别。')

print('\n== Sinkhorn 迭代次数与偏差（4×4，20 次以后基本收敛）')
W = rng.normal(size=(n, n))
for it in [1, 2, 5, 10, 20]:
    P = sinkhorn(W, it)
    print(f'  {it:2d} 次：行和最大偏差 {np.abs(P.sum(axis=1) - 1).max():.2e}，列和 {np.abs(P.sum(axis=0) - 1).max():.2e}，'
          f'谱范数 {np.linalg.norm(P, 2):.4f}')

print('\n== 双随机（n=4）的极端：所有元素 1/4 —— 每条流读到的是四条的平均')
P = np.full((n, n), 1 / 4)
print('  gain =', amax_gain(P), '，连乘 96 层后还是', f'{amax_gain(np.linalg.matrix_power(P, 96)):.3f}', '（收敛到同一个平均）')
