"""FlashAttention 页 FlashIo 交互图的数值：一个头、一次前向，按主导项数显存读写了多少个数。

口径（BF16，每个数 2 字节；不算 m、ℓ 统计量、掩码，也不算 L2 缓存命中）：
  标准实现（FA1 附录 Algorithm 0）：S 写、读，P 写、读，共 4N²；Q、K、V 读，O 写，共 4Nd。
  分块实现（FA2 的循环顺序）：每次取 Br 行 q 留在片上，把全部 K、V 扫一遍。
      Q 读一遍、O 写一遍：2Nd；K、V 被每个 q 块各读一遍：2Nd · ceil(N / Br)。
  这和 FA1 定理 2 的形式一致：分块的读写是 Θ(N²d²/M)，仍随 N² 增长；
  片上能放的块越大（M 越大），K、V 要重读的遍数越少。

运行：python3 -I scripts/flash-attention/io_count.py
"""
import math

N, d, BYTES = 16384, 128, 2
std = (4 * N * N + 4 * N * d) * BYTES
print(f'N = {N}, d = {d}, BF16')
print(f'标准实现：{std / 2**30:.2f} GiB（其中 S、P 的 4N² 占 {4 * N * N / (4 * N * N + 4 * N * d) * 100:.1f}%）')
for Br in (16, 32, 64, 128, 256):
    passes = math.ceil(N / Br)
    qo = 2 * N * d * BYTES
    kv = 2 * N * d * passes * BYTES
    blk = qo + kv
    print(f'Br = {Br:>3}: K、V 读 {passes:>4} 遍，分块共 {blk / 2**30:5.2f} GiB'
          f'（Q、O {qo / 2**20:.0f} MiB + K、V {kv / 2**30:.2f} GiB），是标准的 {blk / std:.2f} 倍')

# N 变了比值几乎不变（Br = 128）
print()
for n in (1024, 4096, 16384, 65536):
    s = 4 * n * n + 4 * n * d
    b = 2 * n * d + 2 * n * d * math.ceil(n / 128)
    print(f'N = {n:>6}, Br = 128: 分块 / 标准 = {b / s:.3f}')

# GPT-2 medium 那组设置（d = 64）下同样的计数，用来和 FA1 图 2 的实测对照
d2, n = 64, 1024
s = 4 * n * n + 4 * n * d2
b = 2 * n * d2 + 2 * n * d2 * math.ceil(n / 128)
print(f'\nd = 64, N = 1024, Br = 128：标准 / 分块 = {s / b:.2f}'
      f'（FA1 图 2 实测，前向 + 反向，40.3 / 4.4 = {40.3 / 4.4:.1f}）')
