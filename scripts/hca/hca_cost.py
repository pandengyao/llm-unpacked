#!/usr/bin/env python3
# HCA：压缩比 m' 取不同值时，一层、生成一步要和多少条算注意力，每条合成多少个 token，计算和缓存各是多少。
# 维度取自 deepseek-ai/DeepSeek-V4-Pro 的 config.json：num_attention_heads 128，head_dim 512（K、V 是同一条），
# sliding_window 128，compress_ratios 里 128 = HCA；V4 技术报告（arXiv 2606.19348）§2.3.2、§2.3.3、§4.2.1。
# 口径和 scripts/csa/csa_cost.py 相同：只数和前文有关的乘加，主注意力每条 128 ×（512 + 512）；缓存按 BF16。
# HCA 不挑选：全部压缩条目 + 最近 128 个 token 的窗口都参与注意力。忽略不足一组的尾巴。
import os
import sys

sys.dont_write_bytecode = True

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'csa'))
from csa_cost import csa, IDX, V4_MAIN, W, fmt_b  # noqa: E402


def hca(T, m=128):
    n = T // m
    return dict(attend=n + min(T, W), att=(n + min(T, W)) * V4_MAIN, cache=(n + min(T, W)) * 512 * 2)


if __name__ == '__main__':
    T = 1048576
    full = T * V4_MAIN
    print(f'== 前文 {T:,} 个 token，不挑、全部都看，只改压缩比 m\'（一层、生成一步）')
    for m in (1, 4, 16, 128, 1024, 8192):
        r = hca(T, m) if m > 1 else dict(attend=T, att=full, cache=T * 512 * 2)
        print(f"  m'={m:>5}: 参与 {r['attend']:>9,} 条（每条合成 {m:>5} 个 token）  乘加 {r['att'] / 1e9:8.3f} G"
              f"（全看的 {r['att'] / full * 100:6.2f}%）  缓存 {fmt_b(r['cache'])}")

    print('\n== 同一个查询词：CSA 层和 HCA 层（V4-Pro，一层、生成一步）')
    for T in (4096, 131072, 1048576):
        c, h = csa(T), hca(T)
        ct = c['idx'] + c['att']
        cover_c = min(1024, T // 4) * 8          # 挑中的条目最多覆盖多少原文 token（按不相邻算的上限）
        print(f"  T={T:>9,}: CSA 参与 {c['attend']:>5,} 条、乘加 {ct / 1e9:.3f} G、远处最多覆盖 {min(cover_c, T):,} 个 token（{min(cover_c, T) / T * 100:.2f}%）；"
              f"HCA 参与 {h['attend']:>5,} 条、乘加 {h['att'] / 1e9:.3f} G、覆盖全部；HCA / CSA = {h['att'] / ct * 100:.0f}%")

    print('\n== 如果 HCA 也像 CSA 那样用索引器挑 1024 条（假设，V4 没这么做）')
    T = 1048576
    n = T // 128
    pick = n * IDX + (1024 + W) * V4_MAIN
    print(f'  1M：全看 {hca(T)["att"] / 1e9:.3f} G，挑 1024 条 {pick / 1e9:.3f} G（{pick / hca(T)["att"] * 100:.0f}%）')

    print('\n== V4-Pro 61 层如果全换成一种（1M，一步的乘加合计；缓存 BF16）')
    c, h = csa(T), hca(T)
    ct, ht = c['idx'] + c['att'], h['att']
    for name, nc, nh in (('实际：30 CSA + 31 HCA', 30, 31), ('全部 CSA', 61, 0), ('全部 HCA', 0, 61)):
        print(f"  {name:<18} 乘加 {(nc * ct + nh * ht) / 1e9:6.1f} G  缓存 {fmt_b(nc * c['cache'] + nh * h['cache'])}")

    print('\n== 短提示词：HCA 层看到几条压缩条目')
    for T in (100, 127, 128, 4096):
        print(f'  T={T:>5}: 压缩条目 {T // 128} 条，窗口 {min(T, W)} 个 token')
