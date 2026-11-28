"""GPTQ 页交互图的两列小例子（自建示意数据，调研报告 docs/research/quantization-2026-11-27.md 第 5.2 节）。

W = [0.4, 0.4]；输入通道 1 在两条样本上是 [1, 0]，通道 2 是 [1, 1]；格点固定为整数（步长 1），不加阻尼。
按 GPTQ 的更新式：量化第 1 列后，给第 2 列加 -e1 * Hinv[0][1] / Hinv[0][0]，H = 2 X X^T。

用法：python3 -I scripts/gptq/two_columns.py
"""
from math import sqrt

W = [0.4, 0.4]
X = [[1.0, 0.0], [1.0, 1.0]]          # X[j][t]


def output(w):
    return [sum(w[j] * X[j][t] for j in range(2)) for t in range(2)]


def error(w):
    return sqrt(sum((a - b) ** 2 for a, b in zip(output(w), output(W))))


H = [[2 * sum(a * b for a, b in zip(u, v)) for v in X] for u in X]
det = H[0][0] * H[1][1] - H[0][1] * H[1][0]
Hinv = [[H[1][1] / det, -H[0][1] / det], [-H[1][0] / det, H[0][0] / det]]
q1 = round(W[0])
e1 = W[0] - q1
delta = -e1 * Hinv[0][1] / Hinv[0][0]
print('H =', H, ' H^-1 =', Hinv)
print(f'第 1 列量化成 {q1}，误差 e1 = {e1:.2f}，补给第 2 列 {delta:+.2f}')
for label, w in [
    ('原来', W),
    ('第 1 列量化，不补偿', [q1, W[1]]),
    ('第 1 列量化，补偿第 2 列', [q1, W[1] + delta]),
    ('各自取整（RTN）', [round(a) for a in W]),
    ('GPTQ 走完', [q1, round(W[1] + delta)]),
]:
    print(f'{label:<16} w = [{w[0]:.2f}, {w[1]:.2f}]  输出 = {[round(v, 2) for v in output(w)]}  误差 {error(w):.6f}')
# 直接验证：第 1 个固定为 0 时，第 2 个取多少误差最小
best = min((t / 1000 for t in range(0, 1001)), key=lambda t: error([0, t]))
print(f'第 1 个固定为 0 时，第 2 个的最优值（网格搜索）= {best:.3f}')

# 换个顺序：先量化第 2 列（它的 H 对角元 4 比第 1 列的 2 大，act-order 会先量化它），补偿给第 1 列
q2 = round(W[1])
e2 = W[1] - q2
delta1 = -e2 * Hinv[1][0] / Hinv[1][1]
w_rev = [round(W[0] + delta1), q2]
print(f'先量化第 2 列：取 {q2}，误差 {e2:.2f}，补给第 1 列 {delta1:+.2f} → 第 1 列变成 {W[0] + delta1:.2f}，再取整为 {w_rev[0]}')
print(f'先第 2 列走完 w = {w_rev}  输出 = {[round(v, 2) for v in output(w_rev)]}  误差 {error(w_rev):.6f}')
best = min(((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)), key=lambda p: error(list(p)))
print(f'穷举 9 个格点组合，误差最小的是 {list(best)}，误差 {error(list(best)):.6f}')
