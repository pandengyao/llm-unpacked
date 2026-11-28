# MQA 页交互图（MqaBatch.svelte）的数字：同时生成 b 条序列时，每一步要从显存读多少、每个 token 摊到多少、一张卡最多每秒出多少 token。
# 模型形状：Llama-2-7B（NousResearch/Llama-2-7b-hf 镜像的 config.json：32 层，hidden 4096，32 个头 × 128 维，num_key_value_heads 32，
#   max_position_embeddings 4096；model.safetensors.index.json 的 total_size 13,476,839,424 字节，FP16）。
# MQA 版：同样形状，K、V 只留 1 组。权重按不变算：Shazeer 2019 做对照时把省下的参数加进了 FFN，保持总参数相同（§4.1）。
# 硬件：H100 SXM，显存带宽 3.35 TB/s，BF16 稠密 989 TFLOPS，显存 80 GB（NVIDIA 公布值）。
# 每一步：读一遍权重 + 读一遍所有序列的 KV cache；计算量 = b × (2 × 参数量 + 注意力 4·n·L·h·d_h)。
# 时间按 max(读的字节 / 带宽, 计算量 / 算力) 估算（roofline），不算激活、通信和内核开销，是上限估算，不是实测。
# 用法：python3 scripts/mqa/mqa_batch.py
L, H, D, HID, N = 32, 32, 128, 4096, 4096
W = 13_476_839_424
P = W / 2
BW, PEAK, MEM = 3.35e12, 989e12, 80e9

def kv(groups, n=N):
    return 2 * L * groups * D * n * 2          # K、V 两份，2 字节

def step(b, groups):
    by = W + b * kv(groups)
    fl = b * (2 * P + 4 * N * L * H * D)
    t = max(by / BW, fl / PEAK)
    return by, fl, t

print(f'每条序列的 KV cache（{N} 个 token）：MHA {kv(H)/2**30:.3f} GiB，MQA {kv(1)/2**20:.1f} MiB')
for g, name in ((H, 'MHA'), (1, 'MQA')):
    cap = int((MEM - W) // kv(g))
    print(f'{name}: 80 GB 里放得下 {cap} 条（权重 {W/1e9:.2f} GB）')
print('b     | MHA: 每步读 GB / 每 token 摊 GB / tok/s / 算力占比 | MQA: 每步读 GB / 每 token 摊 GB / tok/s / 算力占比')
for b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
    row = f'{b:<5} |'
    for g in (H, 1):
        by, fl, t = step(b, g)
        row += f' {by/1e9:8.1f} {by/b/1e9:7.3f} {b/t:9.0f} {fl/PEAK/t:5.0%} |'
    print(row)
# 摊薄的下限：b 很大时，每个 token 摊到的读取趋近于一条序列的 KV cache
print(f'下限：MHA 每 token {kv(H)/1e9:.2f} GB，MQA {kv(1)/1e9:.3f} GB；比值 {H}')
print(f'计算/读取之比的上限（b→∞）：MHA {(2*P+4*N*L*H*D)/kv(H):.1f}，MQA {(2*P+4*N*L*H*D)/kv(1):.0f} FLOP/字节；H100 的拐点约 {PEAK/BW:.0f}')

# 换一个情境：上下文从 4096 缩到 256，同样 B 条序列，MQA 比 MHA 快多少（页面“换一个情境想想”用）。
# B 取 16：4096 上下文时 MHA 也放得进 80 GB（上限 30 条），两种做法都是能实际跑的配置。
B = 16
for n in (4096, 256):
    def kvn(g): return 2 * L * g * D * n * 2
    r = []
    for g in (H, 1):
        by = W + B * kvn(g); fl = B * (2 * P + 4 * n * L * H * D)
        r.append(B / max(by / BW, fl / PEAK))
    print(f'上下文 {n}，{B} 条：MHA 缓存 {B*kvn(H)/1e9:.1f} GB，MHA {r[0]:.0f} token/s，MQA {r[1]:.0f} token/s，MQA 是 MHA 的 {r[1]/r[0]:.2f} 倍')
# 512 条 MQA：读和算各要多久（判断限制项是哪个）
by, fl, t = step(512, 1)
print(f'MQA 512 条：读 {by/BW*1e3:.2f} ms，算 {fl/PEAK*1e3:.2f} ms，限制项是{"读取" if by/BW >= fl/PEAK else "计算"}')
