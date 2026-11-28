"""AWQ 机制的八权重算例。

自建示意数据：一条输出权重、八条校准输入（第一个输入通道幅度恒为 16，其余为 ±1 的正交符号模式）。
不是任何论文的模型实测；目的是让"缩放—量化—反向缩放"的机制可以逐位核对。

运行：python3 -I scripts/awq/eight_weights.py
"""
from math import sqrt


def norm(v):
    return sqrt(sum(a * a for a in v))


def output(w, x):
    return [sum(w[j] * x[j][t] for j in range(len(w))) for t in range(len(x[0]))]


def error(a, b):
    return norm([u - v for u, v in zip(a, b)])


def fmt(v, n=6):
    return "[" + ", ".join(f"{a:.{n}f}" for a in v) + "]"


def quantize(v, bits=3):
    # 本文用的对称窄范围约定：K = 2^(b-1) - 1，格点 -K..K，零点为 0。
    K = 2 ** (bits - 1) - 1
    delta = max(abs(a) for a in v) / K
    assert delta > 0
    q = [max(-K, min(K, round(a / delta))) for a in v]
    return delta, q, [delta * a for a in q]


w = [0.12, -0.35, 0.90, -1.00, 0.25, 0.55, -0.70, 0.40]
h = [[1]]
while len(h) < 8:
    h = [r + r for r in h] + [r + [-a for a in r] for r in h]
x = [[(16 if j == 0 else 1) * a for a in h[j]] for j in range(8)]
sx = [sum(abs(a) for a in row) / len(row) for row in x]
reference = output(w, x)

print("W =", fmt(w))
print("s_X =", fmt(sx))
print("参考输出 Y =", fmt(reference))
print()
print("alpha  s0      delta   weight_L2  output_L2")
records = []
for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
    s = [a ** alpha for a in sx]
    ws = [a * b for a, b in zip(w, s)]
    xs = [[a / s[j] for a in row] for j, row in enumerate(x)]
    assert error(output(ws, xs), reference) < 1e-12          # 等价变换，输出不变
    delta, q, wq = quantize(ws)
    effective = [a / b for a, b in zip(wq, s)]
    predicted = output(wq, xs)
    loss = error(reference, predicted)
    records.append((loss, alpha, s, q, effective))
    print(f"{alpha:5.2f}  {s[0]:6.3f}  {delta:.6f}  {error(w, effective):9.6f}  {loss:.6f}")

print()
for label, rec in [("RTN  alpha=0", records[0]), ("AWQ式 alpha=0.75", records[3])]:
    loss, alpha, s, q, effective = rec
    print(label, "整数编码 =", q)
    print("     缩放后权重 WS =", fmt([a * b for a, b in zip(w, s)], 4))
    print("     除回缩放后的有效权重 =", fmt(effective))

# 逐通道对总平方误差的贡献：sum_t (eff_j - w_j)^2 * x_jt^2
print()
print("逐通道贡献（平方误差，按通道相加等于 output_L2^2）")
for label, rec in [("alpha=0   ", records[0]), ("alpha=0.75", records[3]), ("alpha=1   ", records[4])]:
    loss, alpha, s, q, effective = rec
    contrib = [((effective[j] - w[j]) ** 2) * sum(a * a for a in x[j]) for j in range(8)]
    print(label, " 总计 =", f"{sum(contrib):.6f}", " 开方 =", f"{sqrt(sum(contrib)):.6f}")
    print("           ", " ".join(f"{c:.5f}" for c in contrib))
