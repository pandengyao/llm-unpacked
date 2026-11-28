"""PagedAttention 页交互图的数值（示意场景）。

一张卡上留给 KV cache 的空间按 8192 个 token 的槽位算；16 条请求按到达顺序排队，
每条请求生成完时的总长度（提示 + 输出）在下面写死（示意数据，不是实测）。
两种分配办法：
  reserve：每条请求一来就按最长长度 2048 预留一整块连续空间（vLLM 论文 §3.1 描述的旧做法）
  paged  ：按块分配，块大小 B 个 token，最后一块可能没装满（vLLM 论文 §4.2）
都按先来先服务：排在前面的放不下，后面的也不进（不插队）。

运行：python3 -I scripts/paged-attention/waste.py
"""
import math

CAP = 8192
MAXLEN = 2048
LENS = [412, 1180, 95, 640, 268, 1530, 77, 903, 350, 1210, 188, 560, 720, 140, 455, 990]


def admit(cost):
    used = 0
    n = 0
    for L in LENS:
        c = cost(L)
        if used + c > CAP:
            break
        used += c
        n += 1
    return n, used


def report(name, cost):
    n, alloc = admit(cost)
    tokens = sum(LENS[:n])
    print(f"{name:<22} 放下 {n:>2} 条，已分配 {alloc:>5} 个槽位，真正存了 token 的 {tokens:>5} 个，"
          f"占已分配的 {tokens / alloc * 100:5.1f}%，占全部空间的 {tokens / CAP * 100:5.1f}%")


report("按最长 2048 预留", lambda L: MAXLEN)
for B in (16, 64, 256):
    report(f"分页，块大小 {B}", lambda L, B=B: math.ceil(L / B) * B)

print("\n对照：vLLM 论文图 2（§6.2 的实验）里，旧系统真正存了 token 的比例是 20.4%–38.2%，vLLM 是 96.3%。")
