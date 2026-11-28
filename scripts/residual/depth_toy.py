# 残差页交互图的数据：随机初始化、还没训练的深网络，信号穿过 L 层后变成什么样（示意）。
# 两种堆法，宽度 d = 48，权重按 He 初始化（方差 2/d），不加偏置：
#   普通堆叠：h ← RMSNorm(W · ReLU(h))        每层把向量整个换掉；每层都归一化，所以数值既不消失也不爆炸
#   残差：    h ← h + s · W2 · ReLU(W1 · RMSNorm(h))   每层只往主干上加一个改动量（Pre-Norm），s = 0.15 让改动量起步较小
# 两个输入 A、B 的余弦是 0（互相垂直）。量三个数：
#   输出和自己的输入还像不像：cos(out_A, in_A)
#   两个不同输入的输出还分不分得开：cos(out_A, out_B)（越接近 1 越分不开）
#   输出的均方根
# 每个层数用同一套权重的前 L 层，拖动层数时是同一个网络在加深。结果取 32 套随机权重的中位数，另存第一套的输出向量给图上画。
# 用法：python3 -I depth_toy.py <输出 json>
import sys, json
import numpy as np

d, S, SEEDS = 48, 0.15, 32
stops = [1, 2, 4, 8, 16, 32, 64, 128]
LMAX = stops[-1]
rng0 = np.random.default_rng(2016)
a = rng0.normal(size=d); b = rng0.normal(size=d)
b -= a * (a @ b) / (a @ a)                     # 让 A、B 正交
rmsn = lambda v: v / np.sqrt(np.mean(v * v))
a, b = rmsn(a), rmsn(b)
relu = lambda v: np.maximum(v, 0)
cos = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))

def run(seed):
    r = np.random.default_rng(seed)
    Wp = [r.normal(scale=np.sqrt(2 / d), size=(d, d)) for _ in range(LMAX)]
    W1 = [r.normal(scale=np.sqrt(2 / d), size=(d, d)) for _ in range(LMAX)]
    W2 = [r.normal(scale=np.sqrt(1 / d), size=(d, d)) for _ in range(LMAX)]
    out = {'plain': {}, 'res': {}}
    hp = [a.copy(), b.copy()]; hr = [a.copy(), b.copy()]
    for l in range(1, LMAX + 1):
        hp = [rmsn(Wp[l - 1] @ relu(h)) for h in hp]
        hr = [h + S * (W2[l - 1] @ relu(W1[l - 1] @ rmsn(h))) for h in hr]
        if l in stops:
            for k, hh in (('plain', hp), ('res', hr)):
                out[k][l] = {'self': cos(hh[0], a), 'pair': cos(hh[0], hh[1]), 'rms': float(np.sqrt(np.mean(hh[0] ** 2))),
                             'A': [round(float(x), 3) for x in hh[0]], 'B': [round(float(x), 3) for x in hh[1]]}
    return out

runs = [run(s) for s in range(SEEDS)]
res = {'d': d, 's': S, 'stops': stops, 'A': [round(float(x), 3) for x in a], 'B': [round(float(x), 3) for x in b], 'modes': {}}
print('L     普通：cos(出,入)  cos(A,B)  rms   |  残差：cos(出,入)  cos(A,B)  rms')
for k in ('plain', 'res'):
    res['modes'][k] = []
    for L in stops:
        med = {q: float(np.median([rr[k][L][q] for rr in runs])) for q in ('self', 'pair', 'rms')}
        ex = runs[0][k][L]
        res['modes'][k].append({'L': L, **{q: round(v, 3) for q, v in med.items()},
                                'ex_self': round(ex['self'], 3), 'ex_pair': round(ex['pair'], 3), 'outA': ex['A'], 'outB': ex['B']})
for i, L in enumerate(stops):
    p, q = res['modes']['plain'][i], res['modes']['res'][i]
    print(f"{L:3d}   {p['self']:+.3f}          {p['pair']:+.3f}   {p['rms']:.2f}  |  {q['self']:+.3f}          {q['pair']:+.3f}   {q['rms']:.2f}")
json.dump(res, open(sys.argv[1], 'w'), ensure_ascii=False)
