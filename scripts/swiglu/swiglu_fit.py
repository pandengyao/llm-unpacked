# 玩具实验：参数一样多，ReLU FFN 和 SwiGLU FFN 各自拟合两种二维函数，误差差多少。
# 交互图 src/components/widgets/SwigluFit.svelte 读这个脚本输出的 swiglu-fit.json。
#
# 设定（全部是示意，不是语言模型）：
# - 输入 x = (x1, x2)，取 [-2, 2]² 上 41 × 41 的网格点训练。两种目标：
#     mul：x1 · x2（两个输入相乘）；
#     max：max(x1, x2)（分段线性，用两三个 ReLU 单元就能精确写出）。
# - 两种 FFN 都带偏置（实现上是给输入补一个恒为 1 的第三维）。真实模型的 FFN 通常不带偏置，但它的输入有几千维，
#   二维玩具里不加偏置，ReLU 沿过原点的射线只能是线性的，比较就不公平了。
#   ReLU FFN：y = Σ_j a_j · max(0, w_j·x + b_j) + c，每个中间单元 4 个参数。
#   SwiGLU FFN：y = Σ_j a_j · Swish(w_j·x + b_j) · (v_j·x + e_j) + c，Swish(z) = z·σ(z)（也叫 SiLU），
#   和 Shazeer 2020（arXiv 2002.05202）式 5、6 的形式相同，每个中间单元 7 个参数。
# - 参数预算按总参数对齐：ReLU 取 2、4、8、16、32 个单元（9、17、33、65、129 个参数）；
#   SwiGLU 取不超过同一预算的最多单元（1、2、4、9、18 个）。论文的“缩到 2/3”是同一个原则在 d 维输入、d 维输出时的结果。
# - 训练：全批量 Adam，学习率 0.02，8000 步，最后 2000 步学习率降到 0.002；每种设置 8 个随机初始化，取测试误差最小的一个。
# - 误差：在 101 × 101 的测试网格上算均方根误差，再除以目标本身的均方根，写成百分比。
#
# 一个数学事实（不靠训练）：两个 SwiGLU 单元就能精确表示 x1·x2，因为 Swish(z) − Swish(−z) = z·σ(z) + z·σ(−z) = z：
#   取 w1 = (1, 0), v1 = (0, 1), a1 = 1；w2 = (−1, 0), v2 = (0, 1), a2 = −1，偏置都取 0，
#   y = Swish(x1)·x2 − Swish(−x1)·x2 = x1·x2。
# 任何 ReLU 网络都是分段线性的，只能用越来越多的平面去拼曲面 x1·x2，误差随单元数减小，但不会是 0。
# 反过来，max(x1, x2) = x2 + max(0, x1 − x2)，是 ReLU 的“本行”；SwiGLU 要靠把 Swish 拉陡去近似折角。
#
# 用法：python3 -I swiglu_fit.py [输出 json 路径]

import json
import sys

import numpy as np

G_TRAIN, G_TEST, G_SHOW = 41, 101, 25
STEPS, LR, SEEDS = 8000, 0.02, 8
RELU_UNITS = [2, 4, 8, 16, 32]
TARGETS = {
    'mul': lambda X: X[:, 0] * X[:, 1],
    'max': lambda X: np.maximum(X[:, 0], X[:, 1]),
}


def grid(n):
    s = np.linspace(-2, 2, n)
    a, b = np.meshgrid(s, s, indexing='xy')  # 行是 x2，列是 x1
    return np.stack([a.ravel(), b.ravel(), np.ones(n * n)], 1)  # 第三维恒为 1，等于偏置


Xtr, Xte, Xsh = grid(G_TRAIN), grid(G_TEST), grid(G_SHOW)


def sig(z):
    return 1 / (1 + np.exp(-z))


def relu_fwd(p, X):
    z = X @ p['W'].T
    return np.maximum(z, 0) @ p['a'] + p['c'], z


def swiglu_fwd(p, X):
    g, u = X @ p['W'].T, X @ p['V'].T
    s = g * sig(g)
    return (s * u) @ p['a'] + p['c'], (g, u, s)


def relu_grad(p, X, T):
    y, z = relu_fwd(p, X)
    dy = 2 * (y - T) / len(T)
    dz = np.outer(dy, p['a']) * (z > 0)
    return {'W': dz.T @ X, 'a': np.maximum(z, 0).T @ dy, 'c': np.array(dy.sum())}


def swiglu_grad(p, X, T):
    y, (g, u, s) = swiglu_fwd(p, X)
    dy = 2 * (y - T) / len(T)
    dh = np.outer(dy, p['a'])
    sg = sig(g)
    dg = dh * u * (sg + g * sg * (1 - sg))
    du = dh * s
    return {'W': dg.T @ X, 'V': du.T @ X, 'a': (s * u).T @ dy, 'c': np.array(dy.sum())}


def train(kind, h, seed, Ttr, Tte, t_rms):
    rng = np.random.default_rng(seed)
    W = np.concatenate([rng.normal(0, 1, (h, 2)), rng.uniform(-2, 2, (h, 1))], 1)
    if kind == 'relu':
        p = {'W': W, 'a': rng.normal(0, 1 / np.sqrt(h), h), 'c': np.array(0.0)}
        grad, fwd = relu_grad, relu_fwd
    else:
        V = np.concatenate([rng.normal(0, 1, (h, 2)), rng.normal(0, 0.5, (h, 1))], 1)
        p = {'W': W, 'V': V, 'a': rng.normal(0, 1 / np.sqrt(h), h), 'c': np.array(0.0)}
        grad, fwd = swiglu_grad, swiglu_fwd
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, STEPS + 1):
        lr = LR if t <= STEPS - 2000 else LR / 10
        gr = grad(p, Xtr, Ttr)
        for k in p:
            m[k] = b1 * m[k] + (1 - b1) * gr[k]
            v2[k] = b2 * v2[k] + (1 - b2) * gr[k] ** 2
            p[k] = p[k] - lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v2[k] / (1 - b2 ** t)) + eps)
    err = np.sqrt(np.mean((fwd(p, Xte)[0] - Tte) ** 2)) / t_rms
    return err, p, fwd


def best(kind, h, f):
    Ttr, Tte = f(Xtr), f(Xte)
    t_rms = np.sqrt(np.mean(Tte ** 2))
    runs = [train(kind, h, s, Ttr, Tte, t_rms) for s in range(SEEDS)]
    err, p, fwd = min(runs, key=lambda r: r[0])
    return err, fwd(p, Xsh)[0]


r3 = lambda a: [round(float(v), 3) for v in a]

if __name__ == '__main__':
    out = {'grid': G_SHOW, 'range': 2, 'targets': {}}
    for name, f in TARGETS.items():
        rows = []
        print(f'目标 {name}')
        for hr in RELU_UNITS:
            budget = 4 * hr + 1
            hs = (budget - 1) // 7
            er, yr = best('relu', hr, f)
            es, ys = best('swiglu', hs, f)
            print(f'  预算 {budget:3d} 个参数 | ReLU {hr:2d} 个单元，误差 {er*100:6.2f}% | SwiGLU {hs:2d} 个单元（{7*hs+1} 个参数），误差 {es*100:6.2f}%')
            rows.append({'params': budget,
                         'relu': {'units': hr, 'params': budget, 'err': round(float(er), 5), 'y': r3(yr)},
                         'swiglu': {'units': hs, 'params': 7 * hs + 1, 'err': round(float(es), 5), 'y': r3(ys)}})
        out['targets'][name] = {'y': r3(f(Xsh)), 'budgets': rows}
    # 核对上面的数学事实：两个 SwiGLU 单元精确表示 x1·x2
    p = {'W': np.array([[1.0, 0, 0], [-1, 0, 0]]), 'V': np.array([[0, 1.0, 0], [0, 1, 0]]), 'a': np.array([1.0, -1]), 'c': np.array(0.0)}
    print('两个 SwiGLU 单元的构造，最大误差：', float(np.max(np.abs(swiglu_fwd(p, Xte)[0] - TARGETS['mul'](Xte)))))
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'w') as fh:
            json.dump(out, fh, ensure_ascii=False, separators=(',', ':'))
        print('写入', sys.argv[1])
