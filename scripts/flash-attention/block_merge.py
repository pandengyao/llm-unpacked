"""FlashAttention 页交互图的数值：把一行分数切成 1/2/4/8 块，逐块合并在线 softmax。

沿用 docs/research/flash-attention-2026-11.md 第 6 节的设定：一行 8 个分数（已经乘过 1/√d），
V 的维度取 2，输出 O 是平面上的一个点。这里把块数从 2 扩展到 1/2/4/8，
并算出 FA1 定理 2 意义下“显存读写多少个元素”（忽略常数项，见 script 末尾的说明）。

运行：python3 -I scripts/flash-attention/block_merge.py
"""
import math

s = [2.0, 1.0, 3.0, 0.5, 4.0, 1.5, 2.5, 5.0]
V = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0],
     [0.0, 2.0], [1.0, 3.0], [2.0, 0.0], [3.0, 2.0]]
D = 2
N = len(s)


def fmt(v):
    return "[" + ", ".join(f"{x:.6f}" for x in v) + "]"


# 参考答案：一次性 softmax
m_ref = max(s)
e_ref = [math.exp(x - m_ref) for x in s]
l_ref = sum(e_ref)
p_ref = [x / l_ref for x in e_ref]
O_ref = [sum(p_ref[i] * V[i][k] for i in range(N)) for k in range(D)]
print("== 参考答案：一次性 softmax ==")
print(f"m = {m_ref}, l = {l_ref:.6f}, O = {fmt(O_ref)}\n")


def run(blocks):
    """FA2 写法：维护未归一化的 Õ，每来一块把它整体乘 e^{m_old-m_new}，最后除以 ℓ。"""
    m, l, Ot = -math.inf, 0.0, [0.0] * D
    out = []
    for idx in blocks:
        sb = [s[i] for i in idx]
        m_new = max(m, max(sb))
        alpha = math.exp(m - m_new) if m != -math.inf else 0.0
        p = [math.exp(x - m_new) for x in sb]
        pv = [sum(p[j] * V[i][k] for j, i in enumerate(idx)) for k in range(D)]
        l = alpha * l + sum(p)
        Ot = [alpha * Ot[k] + pv[k] for k in range(D)]
        m = m_new
        out.append({
            'm': m, 'alpha': alpha, 'p': p, 'l': l,
            'Ot': list(Ot), 'O': [x / l for x in Ot],
        })
    return out


for k in (1, 2, 4, 8):
    size = N // k
    blocks = [range(i * size, (i + 1) * size) for i in range(k)]
    rows = run(blocks)
    print(f"== {k} 块（每块 {size} 个分数）==")
    for i, r in enumerate(rows, 1):
        a = "" if i == 1 else f"alpha = e^(m_old-m_new) = {r['alpha']:.6f}, "
        print(f"  块 {i}: {a}m = {r['m']:g}, P~ = {fmt(r['p'])}, l = {r['l']:.6f}")
        print(f"          O~ = {fmt(r['Ot'])} -> O = {fmt(r['O'])}")
    last = rows[-1]
    print(f"  与参考答案的差 = {max(abs(last['O'][i] - O_ref[i]) for i in range(D)):.2e}\n")

# ---- 显存读写量（FA1 定理 2 的直观版）----
# 标准实现（FA1 附录 Algorithm 0）：写 S、读 S、写 P、读 P，共 4N² 个数；Q、K、V、O 各读写一遍 4Nd。
# 分块：Q 读一遍 Nd，K、V 每个 Q 块读一遍（2Nd × 块数），O 写一遍 Nd，中间的量都留在片上。
# 所以分块是 (2·块数 + 2)·Nd。块数 = N/Br，N 固定时，块越多 K、V 读的遍数越多。
print("== 显存读写量（一个头，N = 16384，d = 128，BF16 每数 2 字节）==")
N2, d, BYTES = 16384, 128, 2
std = (4 * N2 * N2 + 4 * N2 * d) * BYTES
print(f"标准：4N² + 4Nd = {4*N2*N2 + 4*N2*d:,} 个数 = {std/2**30:.2f} GiB")
for k in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    fa = (2 * k + 2) * N2 * d * BYTES
    print(f"  {k:>4} 块（块大小 {N2//k:>5}，片上放 {N2//k}×{N2//k} 个分数）："
          f"{fa/2**20:8.1f} MiB，是标准的 1/{std/fa:.1f}")
print("\n注：这是按 FA1 定理 2 的形式、只保留主导项得到的估算，忽略了统计量写回、"
      "重缩放和缓存命中；块大小的上限由片上存储决定（A100 每个 SM 192 KB）。")
