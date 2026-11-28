# Gated DeltaNet：写入新 key 对旧 key 下读出的值影响多少；d 维状态能存多少对。
# 更新规则用 GDN 论文式 (8)（Yang 等 2024，arXiv:2412.06464 §3.1）：
#   S_t = S_{t-1}( α_t (I − β_t k_t k_tᵀ) ) + β_t v_t k_tᵀ ,  S ∈ R^{d_v × d_k},  读出 o = S q
# 展开：S_t = α_t S_{t-1} + β_t (v_t − α_t S_{t-1} k_t) k_tᵀ
# 即「先整块衰减，再只沿当前 key 写入 (真实 v − 用这个 key 读出的预测)」。
# 用法：python3 -I delta_interference.py
import numpy as np

rng = np.random.default_rng(7)

def read(S, q):
    return S @ q                    # d_v

def write(S, k, v, alpha, beta):
    return alpha * S + beta * np.outer(v - alpha * (S @ k), k)

print('== 1. 写入一个新 key，旧 key 下读出的值变了多少（d=8，单位 key）')
d = 8
k_old = rng.normal(size=d); k_old /= np.linalg.norm(k_old)
v_old = rng.normal(size=d)
v_new = rng.normal(size=d)
S0 = np.outer(v_old, k_old)        # 只有 (k_old, v_old) 一对
print(f'  读 k_old 得 v_old，误差 {np.linalg.norm(read(S0, k_old) - v_old):.2e}')
for c in [0.0, 0.5, 0.9, 1.0]:
    perp = rng.normal(size=d); perp -= (perp @ k_old) * k_old; perp /= np.linalg.norm(perp)
    k_new = c * k_old + np.sqrt(max(0.0, 1 - c * c)) * perp
    k_new /= np.linalg.norm(k_new)
    alpha, beta = 1.0, 1.0
    pred = read(S0, k_new)
    S1 = write(S0, k_new, v_new, alpha, beta)
    got = read(S1, k_old)
    formula = beta * (k_new @ k_old) * (v_new - alpha * pred)
    print(f'  cos(k_new,k_old)={c:.1f}: ‖读出−v_old‖ = {np.linalg.norm(got - v_old):.4f}，'
          f'解析式 ‖β·c·(v_new−α·预测)‖ = {np.linalg.norm(formula):.4f}，'
          f'新 key 下读出误差 = {np.linalg.norm(read(S1, k_new) - v_new):.2e}')
print('  新增的改动量正好是 v_new 和「旧状态在这个 key 上的预测」之差（delta）。')

print('\n== 2. 整列覆盖是 k=e_j、β=1 时的特例（d=4，第 3 列）')
S = rng.normal(size=(4, 4)) * 0.5
k = np.zeros(4); k[2] = 1.0
v = np.array([1.0, -0.5, 0.25, 0.75])
alpha = 0.8
S1 = write(S, k, v, alpha, 1.0)
print('  其余三列 = α × 原来的列：', np.allclose(np.delete(S1, 2, axis=1), alpha * np.delete(S, 2, axis=1)))
print('  第 3 列 = α·原值 + (v − α·原值) = v：', np.allclose(S1[:, 2], v))
S2 = write(S, k, v, alpha, 0.6)
print('  β=0.6 时第 3 列 = (1−β)α·原值 + β·v：', np.allclose(S2[:, 2], (1 - 0.6) * alpha * S[:, 2] + 0.6 * v))
# k 不正好是单位向量时，会碰到多列
k2 = np.array([0.9, 0.1, 0.3, 0.0]); k2 /= np.linalg.norm(k2)
S3 = write(S, k2, v, alpha, 1.0)
print('  k 不是单位向量时，改动摊到所有列（差值矩阵非零列数）：',
      int((np.abs(S3 - alpha * S) > 1e-12).any(axis=0).sum()))

print('\n== 3. d=128：delta 规则能精确存多少对（单位 key、α=1、β=1）')
for n in [16, 64, 128, 129, 160, 256]:
    d = 128
    K = rng.normal(size=(n, d)); K /= np.linalg.norm(K, axis=1, keepdims=True)
    V = rng.normal(size=(n, d))
    S = np.zeros((d, d))
    for j in range(n):
        S = write(S, K[j], V[j], 1.0, 1.0)
    rel = np.array([np.linalg.norm(read(S, K[j]) - V[j]) / np.linalg.norm(V[j]) for j in range(n)])
    print(f'  存 {n:3d} 对：读出相对误差 平均 {rel.mean():.2e}，最差 {rel.max():.2e}')

print('\n== 4. 同样条件，直接叠加（S ← αS + v kᵀ）存 128 对')
d = 128; n = 128
K = rng.normal(size=(n, d)); K /= np.linalg.norm(K, axis=1, keepdims=True)
V = rng.normal(size=(n, d))
S = np.zeros((d, d))
for j in range(n):
    S = S + np.outer(V[j], K[j])
rel = np.array([np.linalg.norm(read(S, K[j]) - V[j]) / np.linalg.norm(V[j]) for j in range(n)])
print(f'  平均相对误差 {rel.mean():.2f}，最差 {rel.max():.2f}（128 对的信息全叠在一起，读出来是混合）')

print('\n== 5. delta 规则的记忆容量：超过 d 对以后开始互相干扰 (d=128)')
for n in [128, 160, 192, 256]:
    errs = []
    for _ in range(3):
        K = rng.normal(size=(n, 128)); K /= np.linalg.norm(K, axis=1, keepdims=True)
        V = rng.normal(size=(n, 128))
        S = np.zeros((128, 128))
        for j in range(n):
            S = write(S, K[j], V[j], 1.0, 1.0)
        errs.append(np.mean([np.linalg.norm(read(S, K[j]) - V[j]) / np.linalg.norm(V[j]) for j in range(n)]))
    print(f'  {n:3d} 对：平均相对误差 {np.mean(errs):.3f}')

print('\n== 6. 同样条件，两种写法的读出误差并排（d=128，单位随机 key，单遍）')
def run(n, rule):
    K = rng.normal(size=(n, 128)); K /= np.linalg.norm(K, axis=1, keepdims=True)
    V = rng.normal(size=(n, 128))
    S = np.zeros((128, 128))
    for j in range(n):
        if rule == 'delta':
            S = write(S, K[j], V[j], 1.0, 1.0)
        else:
            S = S + np.outer(V[j], K[j])
    return np.mean([np.linalg.norm(read(S, K[j]) - V[j]) / np.linalg.norm(V[j]) for j in range(n)])
print('   对数    delta 规则   直接叠加')
for n in [8, 16, 32, 64, 128]:
    print(f'  {n:4d}   {run(n,"delta"):.3f}       {run(n,"add"):.3f}')

print('\n== 7. 正交 key 时 delta 规则精确（d=32，前 32 个标准基）')
S = np.zeros((32, 32))
for j in range(32):
    k = np.zeros(32); k[j] = 1.0
    v = rng.normal(size=32)
    S = write(S, k, v, 1.0, 1.0)
    assert np.allclose(S @ k, v)
print('  32 个正交 key 全部精确读出（误差 < 1e-12）')
