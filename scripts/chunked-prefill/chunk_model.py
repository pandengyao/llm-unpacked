# 示意模型：一个长预填充 + D 个正在解码的请求，块大小 c 对“别人最长一次等待”和“长 prompt 首 token 等待”的影响。
# 模型（示意，不是实测）：一步的耗时 = t0 * max(1, n / N_STAR)，n 是这一步塞进去的 token 数（D 个解码词 + 一个预填充块）。
#   t0      = 纯解码一步的耗时（受读权重的带宽限制，token 少时几乎不随 token 数变）
#   N_STAR  = 算力吃满的 token 数；Sarathi-Serve 图 4、图 6：预填充约在 512 token 吃满 A100；LLaMA2-70B 线性层约 500–600 token 才转成算力受限（§3.1 脚注）
# 没有计入分块带来的额外开销（后面的块要重新读前面块的 KV；Sarathi §5.4.1：Yi-34B 上块为 512 时预填充最多慢约 25%，2048 时几乎没有）。
# 用法：python3 chunk_model.py
D, P, N_STAR = 16, 8192, 512
for c in (128, 256, 512, 1024, 2048, 4096, 8192):
    steps = -(-P // c)
    step_t = max(1.0, (D + c) / N_STAR)
    ttft = steps * step_t
    print(f'c={c:5d}: {steps:3d} 步, 每步 {step_t:5.2f} t0 (别人最长等待), 预填充共 {ttft:6.2f} t0, 期间每个解码请求出 {steps} 个词')
