#!/usr/bin/env python3
# DSA 省在哪：生成一步、一层，索引器打分 + 主注意力 vs 不挑选的主注意力（乘加次数），以及缓存。
# 维度取自 deepseek-ai/DeepSeek-V3.2 的 config.json：index_n_heads 64，index_head_dim 128，index_topk 2048，
# 其余同 V3（128 头，kv_lora_rank 512，qk_rope_head_dim 64）。
# 主注意力按吸收后的 MLA 算（V3.2 论文 §2.1：DSA 基于 MLA 的 MQA 模式）：每个被看的 token 128 头 ×（576 打分 + 512 取回）。
# 索引器：每个被打分的 token 64 头 × 128 维（论文 §2.1 式 1），再乘 64 个头权重。
# 只数乘加次数，不管精度：索引器用 FP8（论文 §2.1），实际每次乘加比主注意力的 BF16 便宜，这里没折算。
HI, DI, K = 64, 128, 2048
H, DC, DR = 128, 512, 64
main_per = H * ((DC + DR) + DC)       # 139,264
idx_per = HI * DI + HI                # 8,256
fixed = H * 128 * DC + H * DC * 128   # 吸收的固定部分，两种做法都有
print(f'每个前文 token：主注意力 {main_per:,} 次乘加，索引器打分 {idx_per:,} 次（{idx_per/main_per*100:.1f}%）')
for t in (2048, 8192, 32768, 131072, 163840):
    dense = fixed + t * main_per
    dsa = fixed + min(t, K) * main_per + t * idx_per
    print(f't={t:>7,}: 不挑 {dense/1e9:7.2f} G，DSA {dsa/1e9:6.2f} G（索引器 {t*idx_per/1e9:5.2f} G），DSA 是不挑的 {dsa/dense*100:5.1f}%')
# 交叉点：t 多大时 DSA 开始比不挑便宜
t = K
while fixed + min(t, K) * main_per + t * idx_per >= fixed + t * main_per: t += 1
print(f'超过 {t:,} 个 token 才开始省（之前多出的只是索引器）')
# 缓存（kv.ts 口径，61 层，BF16）
GiB = 2 ** 30
for T in (131072,):
    v3, v32 = 61 * 576 * T * 2 / GiB, 61 * 704 * T * 2 / GiB
    print(f'128K 缓存：V3 {v3:.2f} GiB，V3.2 {v32:.2f} GiB（多 {(v32/v3-1)*100:.0f}%）')
