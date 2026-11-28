"""QAT 页交互图的数据：两权重小例子上的“伪量化前向 + STE 反向”。

自建示意数据，和 GPTQ 页用的是同一组：W = [0.4, 0.4]，两条校准输入 X 的列是 [1,1] 和 [0,1]，
参考输出 Y = W X = [0.8, 0.4]。格点步长 1，编码 {-1, 0, 1}（对称窄范围 2 位）。

损失是这一层输出和原输出的平方误差 ||q(w) X - Y||^2（为了和 GPTQ 页对照；真正的 QAT 用整个模型的
训练损失）。前向用 q(w) = round(w)；反向：
- 真实导数：round 的导数几乎处处是 0，所以梯度是 0，权重一步也不动；
- STE：把 dq/dw 当成 1，梯度 = 2 (q(w) X - Y) X^T。
学习率按余弦从 lr0 降到 0，共 STEPS 步。

用法：python3 -I scripts/qat/ste_toy.py
"""
import json
import math

X = [[1.0, 0.0], [1.0, 1.0]]      # X[j][t]：第 j 个输入通道在第 t 条样本上的值
Y = [0.8, 0.4]
W0 = [0.4, 0.4]
STEPS = 40


def q(w):
    return [max(-1, min(1, round(a))) for a in w]


def out(w):
    return [sum(w[j] * X[j][t] for j in range(2)) for t in range(2)]


def err(w):
    o = out(w)
    return math.sqrt(sum((o[t] - Y[t]) ** 2 for t in range(2)))


def ste_grad(w):
    r = [a - b for a, b in zip(out(q(w)), Y)]
    return [2 * sum(r[t] * X[j][t] for t in range(2)) for j in range(2)]


def run(lr0):
    w = list(W0)
    path = [{'w': [round(a, 4) for a in w], 'q': q(w), 'err': round(err(q(w)), 4)}]
    for t in range(STEPS):
        lr = lr0 * 0.5 * (1 + math.cos(math.pi * t / STEPS))
        g = ste_grad(w)
        w = [a - lr * b for a, b in zip(w, g)]
        path.append({'w': [round(a, 4) for a in w], 'q': q(w), 'err': round(err(q(w)), 4)})
    return path


print('所有格点的输出误差（穷举）：')
for a in (-1, 0, 1):
    for b in (-1, 0, 1):
        print(f'  [{a:2d}, {b:2d}]  {err([a, b]):.4f}')
print('RTN（各自取最近格点）：', q(W0), f'{err(q(W0)):.4f}')
print()
paths = {}
for lr0 in (0.1, 0.15, 0.2):
    p = run(lr0)
    paths[str(lr0)] = p
    hops = sum(1 for a, b in zip(p, p[1:]) if a['q'] != b['q'])
    print(f'lr0={lr0}: 最后停在 {p[-1]["q"]}，误差 {p[-1]["err"]:.4f}；格点换了 {hops} 次；'
          f'最后的浮点权重 {p[-1]["w"]}')
print()
print('交互图数据（每一步的浮点权重 w、前向用的 q(w)、误差）：')
print(json.dumps(paths, separators=(',', ':')))
