# 采样页交互图（SamplingKnobs.svelte）用的示意分布：10 个候选词 + 1000 个长尾词。
# 算出图注和读数里写死的几个数（温度 1 时“小说”和长尾的概率，几种设置下留下几个词）。
# 用法：python3 -I demo_dist.py
import math
logits = [3.0, 2.6, 2.0, 1.6, 1.2, 0.9, 0.7, 0.5, 0.3, 0.1]
TAIL, TL = 1000, -4.0

def dist(T):
    e = [math.exp(l / T) for l in logits]
    te = math.exp(TL / T)
    z = sum(e) + TAIL * te
    return [x / z for x in e], te / z

for T in (0.3, 0.6, 1.0, 1.3, 2.0):
    p, t = dist(T)
    print(f'T={T}: 小说 {p[0]*100:.1f}%  长尾合计 {TAIL*t*100:.1f}%')
p, t = dist(1.0)
for P in (0.5, 0.8, 0.9, 0.95):
    c, n = 0, 0
    for x in p:
        if c >= P: break
        c += x; n += 1
    extra = 0 if c >= P else math.ceil((P - c) / t)
    print(f'top-p {P}: 留下 {n} 个候选词 + {extra} 个长尾词')
for m in (0.05, 0.1, 0.2):
    th = m * p[0]
    print(f'min-p {m}: 门槛 {th*100:.2f}%，留下 {sum(x >= th for x in p) + (TAIL if t >= th else 0)} 个')
