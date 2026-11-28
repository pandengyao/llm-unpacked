"""投机解码页交互图的数值（示意分布）。

一个位置上，大模型（目标模型）的分布 p 和草稿模型的分布 q 是手写的示意数据（已经按同样的温度调整过）。
三种处理草稿 token 的办法，输出 token 的分布各是什么：
  A. 草稿直接用：输出 ~ q
  B. 草稿和大模型各自独立抽一个，相同才收，不同就用大模型抽的：输出 ~ p，但收下草稿的概率只有 Σ p·q
  C. 投机采样（Leviathan 等 2022 §2.3；Chen 等 2023 “modified rejection sampling”）：
     以 min(1, p/q) 收下草稿，拒绝时从 norm(max(0, p − q)) 重新抽：输出 ~ p，收下的概率 α = Σ min(p, q)
另外用蒙特卡洛抽样验证，并算出 Leviathan 式 (1) 和定理 3.8 给出的每轮 token 数和加速比。

运行：python3 -I scripts/speculative-decoding/accept_demo.py
"""
import random

words = ['好', '热', '冷', '不错', '糟']
p = [0.45, 0.25, 0.15, 0.10, 0.05]
q = [0.70, 0.10, 0.05, 0.10, 0.05]


def fmt(v):
    return '[' + ', '.join(f'{x:.3f}' for x in v) + ']'


alpha = sum(min(a, b) for a, b in zip(p, q))
res = [max(0.0, a - b) for a, b in zip(p, q)]
z = sum(res)
res = [r / z for r in res]
outC = [min(a, b) + (1 - alpha) * r for a, b, r in zip(p, q, res)]
pq = sum(a * b for a, b in zip(p, q))
print('p =', fmt(p))
print('q =', fmt(q))
print(f'A 草稿直接用：输出 = q，收下率 100%，总变差距离 = {sum(abs(a - b) for a, b in zip(p, q)) / 2:.3f}')
print(f'B 各抽一个相同才收：输出 = p，收下率 Σpq = {pq:.4f}')
print(f'C 投机采样：收下率 α = Σmin(p,q) = {alpha:.4f}')
print('  其中直接收下的部分 min(p,q) =', fmt([min(a, b) for a, b in zip(p, q)]))
print('  重新抽的分布 norm(max(0,p-q)) =', fmt(res))
print('  输出分布 =', fmt(outC), ' 与 p 的最大差 =', max(abs(a - b) for a, b in zip(outC, p)))

rng = random.Random(0)
N = 200000
cnt = [0] * 5
acc = 0
for _ in range(N):
    x = rng.choices(range(5), q)[0]
    if rng.random() < min(1.0, p[x] / q[x]):
        cnt[x] += 1
        acc += 1
    else:
        cnt[rng.choices(range(5), res)[0]] += 1
print(f'  蒙特卡洛 {N} 次：输出频率 {fmt([c / N for c in cnt])}，收下率 {acc / N:.4f}')

print('\n每轮大模型前向得到的 token 数 E = (1 − α^(γ+1)) / (1 − α)（Leviathan 式 1，假设各位置收下率独立同分布）')
print('加速比 = (1 − α^(γ+1)) / ((1 − α)(γc + 1))（定理 3.8；c = 草稿一次 / 大模型一次的时间）')
# 和 SpecGamma.svelte 一致：c 固定取 0.05 作示意，α 取论文表 3 的三个实测值，γ = 1..12。
# 实际的 c 依草稿模型而变：论文附录 A.3 表 4 按 profiler 估的 c，T5-small 0.02、T5-base 0.04、T5-large 0.11。
G = 12
for c in (0.05,):
    for a in (0.53, 0.75, 0.88):
        row = []
        es = []
        for g in range(1, G + 1):
            e = (1 - a ** (g + 1)) / (1 - a)
            es.append(e)
            row.append(e / (g * c + 1))
        best = max(range(G), key=lambda i: row[i])
        print(f'  c = {c}, α = {a}: 加速比 γ=1..{G} = ' + ' '.join(f'{x:.2f}' for x in row) + f'；最好 γ = {best + 1}，{row[best]:.2f} 倍')
        print(f'      每轮 token 数 E γ=1..{G} = ' + ' '.join(f'{x:.2f}' for x in es))
