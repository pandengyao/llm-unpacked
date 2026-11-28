"""HiCache 页交互图的数值：同一段已经算过的前缀，从别的存储层搬回显存，和重新预填充一遍，哪个快。

只比两件事的时间（每个 token 摊下来）：
  搬回来：这个 token 的 KV cache 字节数 ÷ 链路带宽
  重算  ：这个 token 预填充要做的浮点运算 ÷ GPU 实际达到的算力
都是理想化的估算：不算排队、不算启动延迟、不算搬运和计算的重叠，也不算多卡切分。

模型配置取自 Hugging Face 上的 config.json（2026-11-27 读取）：
  Qwen3-0.6B：28 层，16 个 query 头，8 个 KV 头，head_dim 128，非 embedding 参数约 0.44B（模型卡）
  Qwen3-32B ：64 层，64 个 query 头，8 个 KV 头，head_dim 128，非 embedding 参数约 31.2B（模型卡）
  DeepSeek-V3：61 层，MLA，每层每 token 存 512 + 64 = 576 个数；激活参数 37B（技术报告）
  每个 token 的线性层运算按 2 × 参数量（或激活参数量）算；预填充前缀时不用算输出头，所以不计 embedding 和输出头。
  DeepSeek-V3 放不进一张卡，这里只比每个 token 的字节数和运算量之比，按“假想一张 H100”摊算。
  注意力的运算：前缀长 L 时，第 t 个 token 要和前面 t 个 token 打分、取值，
    QKᵀ 和 PV 各 2·头数·每头维度·t 次运算，平均 t = L/2。
    DeepSeek-V3 的 MLA 按 128 头、q·k 192 维、v 128 维算（config 的 qk_nope + qk_rope、v_head_dim）。
硬件（示意）：
  H100 SXM 的 BF16 稠密矩阵乘峰值 989 TFLOPs/s（FA3 论文 §3.1 引的数），假设预填充达到峰值的 50%。
  链路带宽用标称值：PCIe 5.0 x16 单向约 64 GB/s；一块 NVMe SSD 约 7 GB/s；一张 400 Gb/s 网卡 50 GB/s。

运行：python3 -I scripts/hicache/break_even.py
"""

PEAK, MFU = 989e12, 0.5
models = {
    'Qwen3-0.6B': dict(layers=28, kv_per_layer=2 * 8 * 128, params=0.44e9, heads=16, dqk=128, dv=128),
    'Qwen3-32B': dict(layers=64, kv_per_layer=2 * 8 * 128, params=31.2e9, heads=64, dqk=128, dv=128),
    'DeepSeek-V3': dict(layers=61, kv_per_layer=576, params=37e9, heads=128, dqk=192, dv=128),
}
links = {'CPU 内存（PCIe 5.0 x16）': 64e9, '远端存储（400 Gb/s 网卡）': 50e9, '本地 NVMe SSD': 7e9}
L = 8192

for name, m in models.items():
    kv_bytes = m['layers'] * m['kv_per_layer'] * 2          # BF16
    lin = 2 * m['params']
    attn = 2 * m['layers'] * m['heads'] * (m['dqk'] + m['dv']) * (L / 2)
    flops = lin + attn
    t_re = flops / (PEAK * MFU)
    be = kv_bytes / t_re
    print(f'== {name}: 每 token KV {kv_bytes / 1024:.1f} KiB，预填充 {flops / 1e9:.2f} GFLOP'
          f'（线性层 {lin / 1e9:.2f} + 注意力 {attn / 1e9:.2f}，前缀 {L}）')
    print(f'   重算每 token {t_re * 1e6:.2f} µs；搬运要快过重算，带宽至少 {be / 1e9:.1f} GB/s')
    for lk, bw in links.items():
        t_ld = kv_bytes / bw
        print(f'   {lk:<20} 每 token {t_ld * 1e6:6.2f} µs，是重算的 {t_ld / t_re:5.2f} 倍')
