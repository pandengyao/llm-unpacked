#!/usr/bin/env python3
# MLA 的几个数：每 token 缓存、和 MHA 对照的倍数、矩阵吸收前后生成一步的乘加次数。
# 维度取自 deepseek-ai/DeepSeek-V3 的 config.json：61 层，128 头，kv_lora_rank 512，
# qk_nope_head_dim 128，qk_rope_head_dim 64，v_head_dim 128。
# 吸收的算法照官方 inference/model.py（MLA.forward 的非 naive 分支）：
#   q_nope（128 维）先乘 wkv_b 里 K 的那一块（128×512），得到 512 维，再和缓存的 c 打分；
#   q_pe（64 维）和缓存的 64 维位置 key 打分；按权重把 c 加起来，再乘 wkv_b 里 V 的那一块（512→128），最后过 wo。
# 只数“一层、生成一步、和前文有关”的乘加，加上吸收多出来的固定部分；q 的投影、wo 几种做法都一样，不计。
# MHA 对照按 kv.ts 的口径：128 头，K、V 各 128 维（DeepSeek-V2 论文表 1，不算 RoPE 的 64 维）。
L, H, DC, DN, DR, DV = 61, 128, 512, 128, 64, 128
GiB = 2 ** 30

mla_layer = DC + DR                 # 576
mha_layer = 2 * H * DN              # 32,768
print(f'每层每 token：MLA {mla_layer}，MHA {mha_layer:,}，比 1/{mha_layer/mla_layer:.1f}')
print(f'等效 GQA 组数：{mla_layer/(2*DN):.2f}（DeepSeek-V2 表 1 说 2.25）')
for T in (4096, 32768, 131072, 163840):
    a, b = L * mla_layer * T * 2 / GiB, L * mha_layer * T * 2 / GiB
    print(f'T={T:>7,}  MLA {a:6.2f} GiB   MHA {b:7.1f} GiB')

# 一层生成一步的乘加
mha = lambda t: t * H * (DN + DN)                         # 打分 t×128×128 + 取 v t×128×128
naive = lambda t: t * DC * H * (DN + DV) + t * H * (DN + DR) + t * H * DV  # 展开 t 个 c，再按 MHA 算
absorb_fixed = H * DN * DC + H * DC * DV                  # q_nope→512，输出 512→128
absorb = lambda t: absorb_fixed + t * H * (DC + DR) + t * H * DC
print(f'\n每步乘加（一层）：MHA t×{mha(1):,}；只存 c、每步展开 t×{naive(1):,}；吸收 {absorb_fixed:,} + t×{absorb(1)-absorb_fixed:,}')
for t in (1, 2, 1024, 32768, 131072):
    print(f't={t:>7,}  MHA {mha(t):>16,}  展开 {naive(t):>18,}  吸收 {absorb(t):>16,}  展开/吸收 {naive(t)/absorb(t):6.1f}  吸收/MHA {absorb(t)/mha(t):5.2f}')
# 每步要从显存读的缓存（一层，BF16）
for t in (131072,):
    print(f'\n一层一步读缓存：MHA {mha_layer*t*2/2**20:.0f} MiB，MLA {mla_layer*t*2/2**20:.0f} MiB；'
          f'每读 1 字节缓存的乘加：MHA {mha(t)/(mha_layer*t*2):.1f}，MLA 吸收 {absorb(t)/(mla_layer*t*2):.0f}')

# 预填充：n 个 query 一起算、前文 t 个 token（因果遮罩粗算成一半）。展开一次给所有 query 共用，还是每个 query 都吸收着算？
for n in (10000,):
    t = n
    pairs = n * t / 2
    expand = t * DC * H * (DN + DV) + pairs * H * (DN + DR + DV)
    absorb_p = n * absorb_fixed + pairs * H * (DC + DR + DC)
    print(f'\n预填充 {n:,} 个 token：先展开 {expand/1e12:.1f} 万亿次乘加，逐个吸收 {absorb_p/1e12:.1f} 万亿次，展开省 {absorb_p/expand:.1f} 倍')
