#!/usr/bin/env python3
# CSA 省在哪：一层、生成一步（一个 query），和前文有关的乘加次数，以及这一层的 KV cache（BF16）。
# 三种做法：
#   DSA   —— DeepSeek-V3.2：每个 token 都存、索引器给每个 token 打分，挑 2048 个做注意力（scripts/dsa/dsa_cost.py 同一口径）。
#   只压缩 —— 用 V4-Pro 的维度，每 4 个 token 压成 1 条，不挑，全部压缩条目 + 128 个窗口都参与注意力。
#   CSA   —— DeepSeek-V4-Pro：每 4 个 token 压成 1 条，索引器给每条打分，挑 1024 条，再加最近 128 个 token 的窗口。
# 维度出处：
#   V3.2 config.json：128 头，kv_lora_rank 512，qk_rope_head_dim 64，index_n_heads 64，index_head_dim 128，index_topk 2048。
#   V4-Pro config.json：num_attention_heads 128，head_dim 512（K、V 是同一条），index_n_heads 64，index_head_dim 128，
#   index_topk 1024，sliding_window 128，compress_ratios 里 4 = CSA。V4 技术报告（arXiv 2606.19348）§2.3.1、§4.2.1。
# 口径：
#   主注意力每个参与的条目：头数 ×（打分维度 + 取回维度）。V3.2 吸收后是 128 ×（576 + 512）；V4 是 128 ×（512 + 512）。
#   索引器每个被打分的条目：64 头 × 128 维 + 64 个头权重（V3.2 论文式 1；V4 报告式 16）。
#   V3.2 另有吸收的固定部分 128 × 128 × 512 × 2（和长度无关，dsa.mdx 的表也算了它）。
#   q 的投影、输出投影、压缩器每步新算的那一条都和前文长度无关，不算。只数乘加，不折算精度：
#   V3.2 的索引器用 FP8，V4 的索引器用 FP4（报告 §2.3.4、§5.2.1），实际比按次数算的更便宜。
#   缓存：V3.2 每 token 576 + 128；CSA 每条 512 + 128，另加窗口 128 × 512；全部按 2 字节。
#   忽略不足一组的尾巴（报告 §3.5.1：它们暂存在状态缓存里，每层是固定大小）。

IDX = 64 * 128 + 64                      # 8,256
V32_MAIN = 128 * (576 + 512)             # 139,264
V32_FIXED = 128 * 128 * 512 * 2          # 16,777,216
V4_MAIN = 128 * (512 + 512)              # 131,072
W = 128
GiB, MiB = 2 ** 30, 2 ** 20


def dsa(T, k=2048):
    idx = T * IDX
    att = min(k, T) * V32_MAIN + V32_FIXED
    return dict(scored=T, attend=min(k, T), idx=idx, att=att, cache=T * (576 + 128) * 2)


def comp_only(T, m=4):
    n = T // m
    return dict(scored=0, attend=n + min(T, W), idx=0, att=(n + min(T, W)) * V4_MAIN, cache=(n * 512 + min(T, W) * 512) * 2)


def csa(T, k=1024, m=4):
    n = T // m
    return dict(scored=n, attend=min(k, n) + min(T, W), idx=n * IDX, att=(min(k, n) + min(T, W)) * V4_MAIN,
                cache=(n * (512 + 128) + min(T, W) * 512) * 2)


def fmt_b(b):
    return f'{b / GiB:.2f} GiB' if b >= GiB else f'{b / MiB:.1f} MiB'


if __name__ == '__main__':
    for T in (8192, 32768, 131072, 524288, 1048576):
        print(f'== 前文 {T:,} 个 token（一层、生成一步）')
        rows = [('DSA（V3.2）', dsa(T)), ('只压缩（m=4，不挑）', comp_only(T)), ('CSA（V4-Pro）', csa(T))]
        for name, r in rows:
            tot = r['idx'] + r['att']
            print(f"  {name:<14} 打分 {r['scored']:>9,} 条  参与 {r['attend']:>7,} 条  乘加 {tot / 1e9:7.3f} G"
                  f"（索引器 {r['idx'] / tot * 100:4.1f}%）  缓存 {fmt_b(r['cache'])}")
        d, c = dsa(T), csa(T)
        print(f"  CSA / DSA：计算 {(c['idx'] + c['att']) / (d['idx'] + d['att']) * 100:.1f}%，缓存 {c['cache'] / d['cache'] * 100:.1f}%")

    print('\n== 1M 时把 CSA 的 top-k 从 1024 改成别的（V4-Pro，一层、生成一步）')
    for T in (8192, 1048576):
        base = csa(T)
        b = base['idx'] + base['att']
        for k in (512, 1024, 2048, 4096):
            r = csa(T, k)
            t = r['idx'] + r['att']
            print(f'  T={T:>9,} k={k:>5}: {t / 1e9:6.3f} G，是 k=1024 的 {t / b * 100:5.1f}%')

    print('\n== V4-Pro 一条 1M 序列的 KV cache（BF16，61 层，和 src/data/kv.ts 同一口径，不含压缩器缓冲）')
    T = 1048576
    csa_c = 30 * (T // 4) * 640 * 2
    hca_c = 31 * (T // 128) * 512 * 2
    win_c = 61 * W * 512 * 2
    v32 = 61 * T * 704 * 2
    print(f'  CSA 30 层 {fmt_b(csa_c)}，HCA 31 层 {fmt_b(hca_c)}，窗口 61 层 {fmt_b(win_c)}，合计 {fmt_b(csa_c + hca_c + win_c)}')
    print(f'  V3.2 同长度 {fmt_b(v32)}；V4-Pro / V3.2 = {(csa_c + hca_c + win_c) / v32 * 100:.1f}%（报告图 1 的 10% 按它自己的存储精度算）')
