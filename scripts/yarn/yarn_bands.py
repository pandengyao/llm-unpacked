#!/usr/bin/env python3
"""YaRN 页的数字：DeepSeek-V3 的 RoPE 部分（qk_rope_head_dim 64，rope_theta 10,000，训练长度 4096）
在四种做法下每对维度的转速，以及长度扩展训练用了多少 token。

公式（YaRN，Peng 等 2023，arXiv:2309.00071，§3.1–3.3、附录 A.2）：
  θ_i = b^(−2i/d)，r_i = L·θ_i / 2π（训练长度内转了几圈）
  PI：h_i = θ_i / s
  NTK-aware：b' = b · s^(d/(d−2))，h_i = b'^(−2i/d)
  YaRN（NTK-by-parts），论文 §3.2 式 11：γ = clip((r − α)/(β − α), 0, 1)，h_i = (1 − γ)·θ_i/s + γ·θ_i；α = 1，β = 32
  YaRN，DeepSeek-V3 参考实现（modeling_deepseek.py，交互图用这一版）：由圈数反求维度下标
    j(rot) = d·ln(L/(2π·rot)) / (2 ln b)，low = floor(j(β))，high = ceil(j(α))，
    ramp_i = clip((i − low)/(high − low), 0, 1)，h_i = ramp_i·θ_i/s + (1 − ramp_i)·θ_i
  注意力温度：√(1/t) = 0.1·ln s + 1，logits 乘 1/t
“没见过的角度”：r_i < 1（训练里没转满一圈）且在目标长度 s·L 处转过的角度 s·L·h_i 超过训练时的最大角度 L·θ_i。"""
import numpy as np

b, d, L = 1e4, 64, 4096
i = np.arange(d // 2)
th = b ** (-2 * i / d)
r = L * th / (2 * np.pi)
print("DeepSeek-V3 RoPE 部分：32 对维度，训练长度 4096 内转满一圈以上的 %d 对，没转满的 %d 对" % ((r >= 1).sum(), (r < 1).sum()))
print("  转了 32 圈以上（YaRN 不动）的 %d 对；1 到 32 圈之间（平滑过渡）的 %d 对" % ((r > 32).sum(), ((r >= 1) & (r <= 32)).sum()))

import math
jdim = lambda rot: d * math.log(L / (rot * 2 * math.pi)) / (2 * math.log(b))
low, high = max(math.floor(jdim(32)), 0), min(math.ceil(jdim(1)), d - 1)
ramp = np.clip((i - low) / (high - low), 0, 1)
print("DeepSeek 实现的过渡段：维度下标 %d 到 %d（第 %d 对及以前保持原速，第 %d 对及以后放慢 s 倍）" % (low, high, low, high))


def h(method, s):
    if method == "none": return th
    if method == "pi": return th / s
    if method == "ntk": return (b * s ** (d / (d - 2))) ** (-2 * i / d)
    if method == "yarn_paper":
        g = np.clip((r - 1) / (32 - 1), 0, 1)
        return (1 - g) * th / s + g * th
    return ramp * th / s + (1 - ramp) * th  # yarn：DeepSeek-V3 实现

for s in [32, 40]:
    print("s = %d（4096 → %d）" % (s, s * L))
    print("  第 16 对的转速相对原来：DeepSeek 实现 %.4f，论文式 %.4f" % (h("yarn", s)[16] / th[16], h("yarn_paper", s)[16] / th[16]))
    for m in ["none", "pi", "ntk", "yarn", "yarn_paper"]:
        hh = h(m, s)
        ood = ((r < 1) & (s * L * hh > L * th * (1 + 1e-9))).sum()
        over = (s * hh / th)[r < 1].max()  # 没转满一圈的那几对，目标长度里转过的角度最多是训练时最大角度的几倍
        print("  %-10s 没见过的角度 %2d 对（最多到训练时最大角度的 %.2f 倍）；最快一对相邻两词的角度差 %.3f 弧度（原来 1.000）" % (m, ood, over, hh[0]))
    print("  YaRN 温度：√(1/t) = %.3f，logits 乘 %.3f" % (0.1 * np.log(s) + 1, (0.1 * np.log(s) + 1) ** 2))

# DeepSeek-V3 技术报告 §4.3：两阶段各 1000 步；32K 序列、批 1920；128K 序列、批 480
t1 = 1000 * 1920 * 32 * 1024
t2 = 1000 * 480 * 128 * 1024
print("长度扩展训练：第一阶段 %.1fB token，第二阶段 %.1fB token，合计 %.1fB，是 14.8T 的 %.2f%%" % (t1 / 1e9, t2 / 1e9, (t1 + t2) / 1e9, (t1 + t2) / 14.8e12 * 100))
