#!/usr/bin/env python3
# SWA：L 层、每层窗口 W 个 token（含自己）时，最后一层的一个词最多能看到多少个输入 token。
# 递推：第 1 层位置 i 看到 i−W+1 … i；第 k 层看到的是上一层那些位置各自可见范围的并集，
# 每个位置往前多一个窗口，所以并集是 i − k(W−1) … i，共 k(W−1)+1 个。
# Mistral 7B 论文（arXiv 2310.06825，§2 Sliding Window Attention）写的是“k 层最多 W × k”，
# 是同一个量在 W 较大时的近似（W=4096、k=32 时两者差 0.02%）。
# 参数取自各模型 config.json；仓库里没有的（Mistral 7B）取自论文表 1。

def reach(L, W):
    return L * (W - 1) + 1

print('== 每层窗口 W、共 L 层时的可见范围（含自己）==')
for name, L, W in [('Mistral 7B（论文表 1）', 32, 4096), ('gpt-oss-120b 的窗口层', 18, 128),
                   ('Gemma 4 31B 的窗口层', 50, 1024), ('MiMo-V2.6-Pro 的窗口层', 60, 128),
                   ('Step-5-Preview 的窗口层', 69, 512)]:
    r = reach(L, W)
    print(f'{name}: L={L}, W={W} → {r:,} 个 token（论文的 L×W = {L*W:,}，差 {abs(r-L*W)/max(r,L*W)*100:.2f}%）')

print()
print('== 缓存：存满窗口就不再增长 ==')
# Mistral 7B：32 层，8 组 KV（GQA），每头 128 维，BF16
L, KV, DH = 32, 8, 128
per_tok = L * KV * DH * 2          # 每个 token 全部层存多少个数
GiB = 2 ** 30
for W in (4096,):
    for T in (32768, 131072):
        full = per_tok * T * 2
        swa = per_tok * min(T, W) * 2
        print(f'Mistral 7B, W={W}, T={T:,}: 全部前文 {full/GiB:.2f} GiB，SWA {swa/GiB:.2f} GiB，省 {full/swa:.0f} 倍')
print('（论文原文：32k 上下文时缓存省 8 倍）')

print()
print('== 对比：同样 128K 上下文，几种做法每个 token 要读多少 KV 字节 ==')
# gpt-oss-120b：36 层，18 窗口（W=128）+ 18 全局，8 组 KV，每头 64 维
Lw, Lg, KV, DH = 18, 18, 8, 64
num = (Lw * KV * DH * 2 * min(128, 131072) + Lg * KV * DH * 2 * 131072)
print(f'gpt-oss-120b：窗口 18 层 + 全局 18 层 = {num*2/GiB:.2f} GiB（窗口部分 {Lw*KV*DH*2*128*2/GiB*1024:.1f} MiB）')
allfull = 36 * KV * DH * 2 * 131072 * 2
print(f'  如果 36 层都看全部前文：{allfull/GiB:.2f} GiB，是混排的 {allfull/(num*2):.1f} 倍')  # num 是元素个数，乘 2 字节才和 allfull 同单位
print(f'  gpt-oss 的窗口层接力：18 层 × 127 + 1 = {reach(18, 128):,} 个 token，不到 128K 的 {reach(18,128)/131072*100:.1f}%')
print(f'  Gemma 4：50 个窗口层（W=1024）接力 {reach(50, 1024):,} 个 token，不足 128K，约为它的 {reach(50,1024)/131072*100:.0f}%')
