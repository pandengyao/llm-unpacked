# 示意模型：总共 N 张卡，a 张做预填充、N-a 张做解码，每张卡的能力取自 DistServe 图 1 的实测。
# 数字来源：Zhong 等 2024，arXiv 2401.09670，§1 与图 1：13B 模型，输入 512、输出 64，A100 80GB，SLO 达标率 90%。
#   单卡合并部署（预填充和解码在同一张卡上，vLLM）：1.6 rps
#   单卡只做预填充：5.6 rps；单卡只做解码：10 rps
# 假设（示意）：每个阶段的达标吞吐随卡数线性增加（副本）；两个阶段用 NVLink 之类够快的链路传 KV。
# KV 大小：图 1 只写了“13B 参数”，这里按 OPT-13B 的形状算（vLLM 论文 §3）：每个 token 的 KV 是 2 × 5120 × 40 × 2 字节 = 819,200 字节。
# 对照：DistServe §3.3 的例子，OPT-66B 一个 512 token 请求的 KV 约 1.13 GB，10 rps 时要 90 Gbps。
# 用法：python3 pd_model.py
N = 8
PRE, DEC, COLO = 5.6, 10.0, 1.6
KV_PER_TOKEN = 2 * 5120 * 40 * 2
KV_REQ = KV_PER_TOKEN * 512
print(f'KV per token {KV_PER_TOKEN} B; per 512-token request {KV_REQ / 1e9:.3f} GB')
print(f'合并部署 {N} 张卡: {N * COLO:.1f} rps')
for a in range(1, N):
    d = N - a
    cap_p, cap_d = a * PRE, d * DEC
    g = min(cap_p, cap_d)
    gbps = g * KV_REQ * 8 / 1e9
    print(f'预填充 {a} + 解码 {d}: 预填充侧 {cap_p:5.1f}, 解码侧 {cap_d:5.1f} -> {g:5.1f} rps ({g / N:.2f}/卡, 是合并的 {g / (N * COLO):.2f} 倍); 要传 KV {gbps:.0f} Gbps')
