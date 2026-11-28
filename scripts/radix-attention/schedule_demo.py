"""RadixAttention 页“排队顺序”交互图的数值（示意场景）。

8 条请求同时在队列里：4 条问文档 A，4 条问文档 B，到达顺序交替（A1 B1 A2 B2 ...）。
每条请求 = 文档（3000 个 token）+ 自己的问题（50 个 token）。
显存里留给缓存的空间按 4000 个 token 算（示意），只放得下一份文档。
缓存按 SGLang 论文 §3：基数树 + LRU，先淘汰最久没用的叶子；一次只跑一条（便于看清）。
两种顺序：
  fcfs   ：先来先服务
  prefix ：每次从队列里挑命中前缀最长的（SGLang 的 longest-shared-prefix-first，论文定理 3.1）

运行：python3 -I scripts/radix-attention/schedule_demo.py
"""

DOC, Q, CAP = 3000, 50, 4000
queue = [('A', 1), ('B', 1), ('A', 2), ('B', 2), ('A', 3), ('B', 3), ('A', 4), ('B', 4)]


def run(order):
    # 缓存里的节点：doc 节点 'A' / 'B'，问题节点 ('A', i) 挂在 doc 下面
    cache = {}            # 节点 -> 最近一次使用的时间
    used = 0
    t = 0
    waiting = list(queue)
    out = []
    while waiting:
        t += 1
        if order == 'prefix':
            waiting.sort(key=lambda r: -(DOC if r[0] in cache else 0))   # 稳定排序，同样命中时保持到达顺序
        doc, i = waiting.pop(0)
        hit = DOC if doc in cache else 0
        need = (DOC - hit) + Q
        cache[doc] = t
        # 腾地方：先淘汰最久没用的叶子（问题节点，或没有孩子的文档节点）；正在用的 doc 不能删
        while used + need > CAP:
            leaves = [n for n in cache if n != doc and (isinstance(n, tuple) or not any(isinstance(m, tuple) and m[0] == n for m in cache))]
            victim = min(leaves, key=lambda n: cache[n])
            used -= Q if isinstance(victim, tuple) else DOC
            del cache[victim]
        used += need
        cache[(doc, i)] = t
        out.append((f'{doc}{i}', hit, need))
    return out


for order in ('fcfs', 'prefix'):
    rows = run(order)
    total = len(rows) * (DOC + Q)
    pre = sum(r[2] for r in rows)
    hit = sum(r[1] for r in rows)
    print(f'== {order} ==')
    print('  执行顺序：' + ' '.join(r[0] for r in rows))
    print('  每条命中：' + ' '.join(str(r[1]) for r in rows))
    print(f'  预填充 {pre} 个 token（不复用要算 {total}），命中率 {hit / total * 100:.1f}%')
