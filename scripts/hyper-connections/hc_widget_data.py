# 残差流加宽页交互图的数据（示意）：4 条残差流，60 个子层（mHC 论文 27B 模型是 30 层，
# 注意力和 FFN 分开算就是 60 个子层，论文图 3 的横轴就是这么数的）。
# 每个子层一个 4×4 混合矩阵 H_res，三种约束：
#   free：不加约束，H = I + δ·w wᵀ + σ·G（G 标准正态，w 固定）。每层都在同一个方向上多放大一点（w wᵀ 那一项），
#         单层的行和在 0.99–1.33 之间。不代表论文里学到的具体矩阵。
#         只加随机扰动、没有一致的方向时，连乘不一定变大；连乘会爆，是因为每层的偏差往同一个方向叠。
#   rowcol：只要求每行、每列加起来等于 1，允许负数：H = I + P(δ·v vᵀ + σ·G)P，P = I − 11ᵀ/4（把行和、列和都投成 0），
#         v = (1, −1, 1, −1)/2 是“各条流之间的差”的方向。行和永远是 1，但沿 v 方向每层放大 1+δ 倍左右。
#   ds：双随机（mHC）：H = Sinkhorn(exp(H̃))，H̃ = 3.6·I + 0.5·G（离单位阵不远，混合是渐进的），迭代 20 次（论文 §4.2 的 t_max = 20）。
# 输出三组矩阵，交互图在浏览器里按层连乘，读两个数：
#   行和绝对值的最大值（论文 §3.1 的 Amax Gain Magnitude，前向那一半）
#   谱范数：任意输入被放大的最大倍数
# 用法：python3 -I hc_widget_data.py <输出 json>
import sys, json
import numpy as np

n, L, SEED = 4, 60, 7
r = np.random.default_rng(SEED)
I = np.eye(n)
P = I - np.ones((n, n)) / n

def sinkhorn(M, it=20):
    M = np.exp(M)
    for _ in range(it):
        M = M / M.sum(axis=1, keepdims=True)
        M = M / M.sum(axis=0, keepdims=True)
    return M

G = [r.normal(size=(n, n)) for _ in range(L)]
G2 = [r.normal(size=(n, n)) for _ in range(L)]
w = np.array([0.7, 0.5, 0.4, 0.3]); w /= np.linalg.norm(w)
v = np.array([1, -1, 1, -1]) / 2
free = [I + 0.12 * np.outer(w, w) + 0.04 * g for g in G]
rowcol = [I + P @ (0.13 * np.outer(v, v) + 0.04 * g) @ P for g in G]
ds = [sinkhorn(3.6 * I + 0.5 * g) for g in G2]

def report(name, Ms):
    C = I.copy(); out = []
    for l, M in enumerate(Ms, 1):
        C = M @ C          # 第 l 个子层的混合矩阵乘在左边：x_l = H_l … H_1 x_0
        if l in (1, 10, 20, 30, 40, 50, 60):
            out.append(f'{l}: 行和最大 {np.abs(C.sum(1)).max():.3g}，谱范数 {np.linalg.norm(C, 2):.3g}')
    single = [np.abs(M.sum(1)).max() for M in Ms]
    print(f'{name}: 单层行和最大值 {min(single):.3f}–{max(single):.3f}；最小元素 {min(M.min() for M in Ms):+.3f}')
    print('   ' + '；'.join(out))

for nm, Ms in (('不加约束', free), ('只要求行列和为 1', rowcol), ('双随机', ds)):
    report(nm, Ms)
# 保留 10 位小数：只舍到 5 位时，rowcol 每个矩阵的行和会差 1e-5 量级，这点误差落在被放大的方向上，
# 60 层连乘后行和读数会变成 1.02，和“行和一直是 1”的说法矛盾。展示时的舍入交给交互图。
json.dump({'n': n, 'L': L, 'seed': SEED,
           'free': [np.round(M, 10).tolist() for M in free],
           'rowcol': [np.round(M, 10).tolist() for M in rowcol],
           'ds': [np.round(M, 10).tolist() for M in ds]}, open(sys.argv[1], 'w'))
