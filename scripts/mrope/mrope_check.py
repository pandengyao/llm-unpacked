#!/usr/bin/env python3
"""M-RoPE 页的数字（只用 numpy）。
1. 位置编号：照 transformers 5.17 的 Qwen2VLModel.get_rope_index / get_vision_position_ids 的规则：
   文字三个轴同一个编号；图像块 t 不变、h = 起点 + 行、w = 起点 + 列；图像之后的文字从 起点 + max(行数, 列数) 接着编
   （编号是 2×2 合并之后的网格）。和一维 RoPE 按行展开的编号对比。
2. 每个轴分到哪些频率：
   Qwen2-VL-7B：head_dim 128（64 对），rope_theta 1e6，mrope_section [16, 24, 24]，按段切（前 16 对给 t，再 24 对给 h，最后 24 对给 w）。
   Qwen3-VL / Qwen3.5 以后：rope 部分 64 维（32 对，head_dim 256 × partial_rotary_factor 0.25），rope_theta 1e7，
   mrope_section [11, 11, 10]，交错排（第 1、4、7……对给 h，第 2、5、8……对给 w，其余给 t），见 modeling_qwen3_5.py 的 recomposition_frequencies。"""
import numpy as np


def ids_1d(n_text0, H, W, n_text1):
    return list(range(n_text0 + H * W + n_text1))


def ids_m(n_text0, H, W, n_text1):
    out = [(i, i, i) for i in range(n_text0)]
    s = n_text0
    out += [(s, s + r, s + c) for r in range(H) for c in range(W)]
    s += max(H, W)
    out += [(s + i,) * 3 for i in range(n_text1)]
    return out


H, W = 8, 8  # 224×224，patch 14 → 16×16，2×2 合并 → 8×8（Qwen2-VL 论文 §2.1：加上首尾两个特殊 token 共 66 个）
a, m = ids_1d(1, H, W, 1), ids_m(1, H, W, 1)
print("1. 一张 224×224 的图（8×8 = 64 个图像 token），前后各 1 个文字 token：")
print("   一维 RoPE：图后第一个文字编号 %d；M-RoPE：%s" % (a[-1], m[-1]))
r0, r1 = 1 + 0 * W + 3, 1 + 1 * W + 3  # 第 0 行第 3 列，和它正下方的块
print("   正下方相邻的两个块：一维编号差 %d；M-RoPE 三个轴的差 %s" % (a[r1] - a[r0], tuple(int(x) for x in np.subtract(m[r1], m[r0]))))
r2 = 1 + 0 * W + 7; r3 = 1 + 1 * W + 0  # 第 0 行最后一列，和第 1 行第 0 列
print("   一行末尾和下一行开头（图上隔了整整一行宽）：一维编号差 %d；M-RoPE 差 %s" % (a[r3] - a[r2], tuple(int(x) for x in np.subtract(m[r3], m[r2]))))


def axes(sec, interleaved):
    n = sum(sec)
    lab = np.empty(n, dtype="<U1")
    if not interleaved:
        lab[: sec[0]] = "t"; lab[sec[0]: sec[0] + sec[1]] = "h"; lab[sec[0] + sec[1]:] = "w"
    else:
        lab[:] = "t"
        lab[1: sec[1] * 3: 3] = "h"
        lab[2: sec[2] * 3: 3] = "w"
    return lab


print("2. 每个轴分到的对数和波长范围（波长 = 转一圈要隔多少个编号）：")
for name, base, sec, inter in [("Qwen2-VL-7B，按段切", 1e6, [16, 24, 24], False), ("Qwen3.8-27B，交错", 1e7, [11, 11, 10], True)]:
    n = sum(sec)
    lam = 2 * np.pi * base ** (np.arange(n) / n)
    lab = axes(sec, inter)
    print("   %s（%d 对，rope_theta %g）：" % (name, n, base))
    for ax in "thw":
        l = lam[lab == ax]
        print("     %s：%2d 对，波长 %.1f 到 %.0f" % (ax, len(l), l.min(), l.max()))
    print("     排列：", "".join(lab))
