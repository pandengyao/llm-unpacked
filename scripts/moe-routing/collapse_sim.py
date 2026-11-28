# 示意模拟：MoE 路由为什么会塌缩，DeepSeek-V3 式的偏置怎么把负载拉平。
# 不是真实模型的训练，只保留一个机制：被选中越多的专家，得到的训练越多、打分越高（“富者越富”）。
# 交互图 src/components/widgets/MoeRoutingBias.svelte 用同一套随机数和同一组参数，数字应完全一致。
#
# 设定（全部是示意）：
# - 8 个专家，每个 token 选 2 个（top-2）。
# - 每个 token 的打分 s[t,i] = x[t]·e[i] + q[i]：x 是 8 维标准正态，e[i] 是专家的“中心”，q[i] 是专家的“学得多好”。
# - 每一步 256 个 token。q[i] 慢慢追向 A ×（本步负载 ÷ 平均负载 − 1）：分到的 token 多于平均，q 就涨，反之就跌（ETA = 0.1 是追的速度）。
# - 偏置：只用来挑专家，挑选看 s + b；加权仍用 s（DeepSeek-V3 论文 arXiv 2412.19437 §2.1.2 式 16 之后那段）。
#   每步结束：负载高于平均的专家 b -= GAMMA，低于平均的 b += GAMMA。
# 用法：python3 -I collapse_sim.py

import math

E, K, D, T, STEPS, ETA, A = 8, 2, 8, 256, 300, 0.1, 1.0
GAMMAS = [0, 0.005, 0.01, 0.02, 0.05, 0.1]


def rng(seed):
    s = seed

    def nxt():
        nonlocal s
        s = (s * 1664525 + 1013904223) % 4294967296
        return s / 4294967296
    return nxt


def gauss(r):
    u = max(r(), 1e-12)
    v = r()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def run(gamma, seed=2024):
    r = rng(seed)
    e = [[gauss(r) * 0.3 for _ in range(D)] for _ in range(E)]
    q = [0.0] * E
    b = [0.0] * E
    last = [0] * E
    for step in range(STEPS):
        load = [0] * E
        for _ in range(T):
            x = [gauss(r) for _ in range(D)]
            s = [sum(x[j] * e[i][j] for j in range(D)) + q[i] for i in range(E)]
            sel = sorted(range(E), key=lambda i: -(s[i] + b[i]))[:K]
            for i in sel:
                load[i] += 1
        frac = [l / (T * K) for l in load]
        for i in range(E):
            q[i] = (1 - ETA) * q[i] + ETA * A * (frac[i] * E - 1)
        avg = T * K / E
        for i in range(E):
            if load[i] > avg:
                b[i] -= gamma
            elif load[i] < avg:
                b[i] += gamma
        last = load
    share = [l / (T * K) for l in last]
    return share, q, b


if __name__ == '__main__':
    for g in GAMMAS:
        share, q, b = run(g)
        mx = max(share) * E
        idle = sum(1 for s in share if s < 0.02)
        print(f'gamma={g:<6} 最后一步各专家负载 ' + ' '.join(f'{s*100:4.1f}%' for s in share)
              + f' | 最忙/平均 {mx:.2f} | 闲着的专家 {idle}')
