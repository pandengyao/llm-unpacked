# Gated DeltaNet 页两个交互图用的数。
# 更新规则按 GDN 论文式 (10)（Yang、Kautz、Hatamizadeh 2024，arXiv:2412.06464 §3.1），S ∈ R^{d_v × d_k}，读出 o = S q：
#   S_t = S_{t-1}(α_t (I − β_t k_t k_tᵀ)) + β_t v_t k_tᵀ  =  α_t S_{t-1} + β_t (v_t − α_t S_{t-1} k_t) k_tᵀ
# 线性注意力（论文 §2.1）：S_t = S_{t-1} + v_t k_tᵀ。
#
# 1. DeltaWrite：d = 4 的小例子，四步写入，打印每一步用各个 key 读回来的相对误差。交互图在浏览器里用同样的数现算，这里核对。
# 2. DeltaCapacity：d = 128，随机单位 key、随机 value，依次写入 n 对（α = β = 1），
#    写完后用每个 key 读一次，相对误差 ‖S k_i − v_i‖ / ‖v_i‖，16 个随机种子取平均，按写入先后分成至多 32 段。
#    结果写进 src/components/widgets/DeltaCapacity.json。
# 用法：python3 -I scripts/gated-deltanet/delta_widgets.py
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]


def write(S, k, v, rule, alpha=1.0, beta=1.0):
    if rule == 'sum':
        return alpha * S + np.outer(v, k)
    return alpha * S + beta * np.outer(v - alpha * (S @ k), k)


def rel(S, k, v):
    return float(np.linalg.norm(S @ k - v) / np.linalg.norm(v))


print('== 1. DeltaWrite（d = 4）')
kA = np.array([1, 0, 0, 0.]); kB = np.array([0, 1, 0, 0.]); kC = np.array([.6, 0, .8, 0])
vA = np.array([.9, .3, -.5, .2]); vB = np.array([-.4, .8, .3, -.6]); vC = np.array([.6, -.5, .1, .6]); vA2 = np.array([.2, .6, -.6, .5])
seq = [('A', kA, vA), ('B', kB, vB), ('C', kC, vC), ('A', kA, vA2)]
print(f'  cos(k_A, k_C) = {kA @ kC:.2f}，cos(k_A, k_B) = {kA @ kB:.2f}')
for rule in ['sum', 'delta']:
    S = np.zeros((4, 4)); truth = {}
    for step, (name, k, v) in enumerate(seq):
        S = write(S, k, v, rule)
        truth[name] = (k, v)
        errs = '，'.join(f'{n} {rel(S, kk, vv) * 100:.0f}%' for n, (kk, vv) in truth.items())
        print(f'  {rule:5s} 第 {step + 1} 步（写 {name}）：{errs}')
# 解析式：只写一对新的 (k', v') 以后，旧 key k 读出的变化
S = np.outer(vA, kA)
for rule in ['sum', 'delta']:
    S1 = write(S, kC, vC, rule)
    got = S1 @ kA - S @ kA
    want = (kC @ kA) * (vC if rule == 'sum' else vC - S @ kC)
    print(f'  {rule}: 旧 key 读出的变化 = cos ×（{"v_new" if rule == "sum" else "v_new − 旧状态对新 key 的预测"}）：{np.allclose(got, want)}')

print('\n== 2. DeltaCapacity（d = 128，随机单位 key）')
d = 128
NS = [16, 64, 128, 256, 512]
SEEDS = 16
out = {'d': d, 'seeds': SEEDS, 'n': NS, 'sum': [], 'delta': []}
for n in NS:
    acc = {'sum': np.zeros(n), 'delta': np.zeros(n)}
    for s in range(SEEDS):
        r = np.random.default_rng(1000 + s)
        K = r.normal(size=(n, d)); K /= np.linalg.norm(K, axis=1, keepdims=True)
        V = r.normal(size=(n, d))
        for rule in acc:
            S = np.zeros((d, d))
            for j in range(n):
                S = write(S, K[j], V[j], rule)
            R = (S @ K.T).T
            acc[rule] += np.linalg.norm(R - V, axis=1) / np.linalg.norm(V, axis=1)
    for rule in acc:
        e = acc[rule] / SEEDS
        bins = min(32, n)
        seg = [float(x.mean()) for x in np.array_split(e, bins)]
        out[rule].append([round(x, 3) for x in seg])
        print(f'  n = {n:3d} {rule:5s}：平均 {e.mean():.2f}，最早写入的 {seg[0]:.2f}，最后写入的 {e[-1]:.2f}，最后 1/8 平均 {e[-n // 8:].mean():.2f}')

dst = ROOT / 'src/components/widgets/DeltaCapacity.json'
dst.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')) + '\n')
print(f'\n已写入 {dst.relative_to(ROOT)}')
