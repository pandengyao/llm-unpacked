# 静态批处理 vs 连续批处理：同一串请求、同样 B 个槽位，数总步数和空闲格子。
# 假设（示意）：请求全部在 0 时刻排好队；每步每个请求生成 1 个词；一步的耗时不随批里有几个请求变化（解码受显存带宽限制时近似成立）；
# 预填充不单独计步（下一页“分块预填充”才讲它怎么插进来）。
# 用法：python3 schedule_sim.py
def static(lens, B):
    t, rows, fin = 0, [[] for _ in range(B)], {}
    for i in range(0, len(lens), B):
        batch = list(enumerate(lens))[i:i + B]
        span = max(L for _, L in batch)
        for s in range(B):
            if s < len(batch):
                r, L = batch[s]; rows[s] += [r] * L + [None] * (span - L); fin[r] = t + L
            else:
                rows[s] += [None] * span
        t += span
    return t, rows, fin

def continuous(lens, B):
    t, rows, fin = 0, [[] for _ in range(B)], {}
    queue = list(enumerate(lens)); left = [0] * B; who = [None] * B
    while queue or any(l > 0 for l in left):
        for s in range(B):
            if left[s] == 0 and queue:
                who[s], left[s] = queue.pop(0)
        for s in range(B):
            if left[s] > 0:
                rows[s].append(who[s]); left[s] -= 1
                if left[s] == 0: fin[who[s]] = t + 1
            else:
                rows[s].append(None)
        t += 1
    return t, rows, fin

SETS = {'长短悬殊': [9, 2, 5, 3, 2, 7, 3, 4], '长度一样': [4] * 8, '一条特别长': [12, 2, 2, 2, 2, 2, 2, 2],
        # 反例（正文引用，不在交互图里）：总工作量同为 35，长度更悬殊，连续批处理反而只少 1 步
        '更悬殊、总量相同': [28, 1, 1, 1, 1, 1, 1, 1]}
B = 4
for name, lens in SETS.items():
    print(name, lens)
    for label, f in (('静态', static), ('连续', continuous)):
        T, rows, fin = f(lens, B)
        used = sum(lens)
        print(f'  {label}: 总步数 {T}, 空闲格子 {B * T - used}/{B * T} = {100 * (B * T - used) / (B * T):.0f}%, 平均完成步数 {sum(fin.values()) / len(fin):.2f}')
