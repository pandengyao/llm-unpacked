#!/usr/bin/env python3
# CSA、HCA 一层里：前文原始 token 数 → 存下的压缩条目数 → 索引器要打分的条目数 → 实际参与注意力的条目数。
# 数字依据 DeepSeek-V4 技术报告（arXiv 2606.19348）：§2.3.1（CSA，m = 4，相邻 2m = 8 个 token 合成一条，前后重叠一半）、
# §2.3.2（HCA，m' = 128，不重叠，不挑选）、§2.3.3（每层另有最近 n_win = 128 个 token 的滑动窗口）、
# §4.2.1（V4-Pro：CSA top-k 1024，前两层 HCA；V4-Flash：top-k 512，前两层只有滑动窗口）。
# 这里按“生成到第 T 个 token 时”算，忽略不足一组的尾巴（报告 §3.5.1 说它们暂存在状态缓存里）。
W = 128
def csa(T, k, m=4):
    stored = T // m
    return dict(stored=stored, scored=stored, attend=min(k, stored) + min(T, W), cover=min(k, stored) * 2 * m)
def hca(T, m=128):
    stored = T // m
    return dict(stored=stored, scored=0, attend=stored + min(T, W), cover=T)
def dsa(T, k=2048):
    return dict(stored=T, scored=T, attend=min(k, T), cover=min(k, T))
for T in (8192, 131072, 1048576):
    print(f'== T = {T:,}')
    for name, r in [('不压缩全看', dict(stored=T, scored=0, attend=T, cover=T)), ('DSA（V3.2，k=2048）', dsa(T)),
                    ('CSA（V4-Pro，k=1024）', csa(T, 1024)), ('CSA（V4-Flash，k=512）', csa(T, 512)), ('HCA', hca(T))]:
        print(f"  {name:<20} 存 {r['stored']:>9,}  打分 {r['scored']:>9,}  参与注意力 {r['attend']:>9,}（{r['attend']/T*100:6.2f}%）  最多覆盖原文 {r['cover']:>9,} 个 token")
T = 1048576
print(f'\n1M 时 CSA 存 {T//4:,} 条，Pro 挑 1024 条 = {1024/(T//4)*100:.2f}%，Flash 挑 512 条 = {512/(T//4)*100:.2f}%')
print(f'1M 时 HCA 存 {T//128:,} 条，全部参与')
# V4-Pro 的层：config 的 compress_ratios 前 61 项
cr = [128, 128] + [4 if i % 2 == 0 else 128 for i in range(59)]
print(f'V4-Pro：CSA {cr.count(4)} 层，HCA {cr.count(128)} 层，前 6 层 {cr[:6]}')
