# 专家并行的几个数：每个 token 要去几张别的卡；每张卡放多少专家权重；一步里各卡收到的 token 有多不均。
# 用 DeepSeek-V3 的 config.json：hidden_size 7168，moe_intermediate_size 2048，n_routed_experts 256，num_experts_per_tok 8，
#   first_k_dense_replace 3（前 3 层是稠密 FFN），num_hidden_layers 61，所以 58 个 MoE 层；权重是 FP8（quantization_config.fmt = e4m3）。
# 假设（示意）：路由器在 256 个专家里均匀随机选 8 个（真实路由不均匀；V3 还有 n_group 8 / topk_group 4 的限组，这里不算）；
#   专家按编号连续切到 G 张卡上；token 原来所在的卡（“家”）是 G 张卡里随机一张；
#   一个 token 发到同一张卡上的几个专家只发一次（按卡去重）；
#   发出去用 FP8（每个数 1 字节，不计缩放因子；V3 技术报告 §3.3.3 训练时的做法，DeepEP 支持 FP8 dispatch），收回来用 BF16（2 字节）；
#   共享专家和冗余专家不计入（V3 解码时共享专家当作必选的路由专家单独占卡，每个 token 在 8 个路由专家之外再多去 1 张，§3.4.2）。
# 用法：python3 ep_traffic.py
import random
from math import comb

E, K, H, FF, MOE_LAYERS = 256, 8, 7168, 2048, 58
EXPERT_PARAMS = 3 * H * FF                       # gate、up、down 三个矩阵
SEND, BACK = H * 1, H * 2                        # 字节：FP8 发出，BF16 收回
print(f'每个专家 {EXPERT_PARAMS / 1e6:.2f}M 参数；58 层 × 256 个专家 = {MOE_LAYERS * E * EXPERT_PARAMS / 1e9:.1f}B（V3 总参数 671B）')
print(f'每张目标卡来回 {SEND} + {BACK} = {SEND + BACK} 字节 = {(SEND + BACK) / 1024:.0f} KiB')
print()
print(f'{"G":>4} {"每卡专家":>8} {"去别的卡":>10} {"每层来回(KiB)":>14} {"每卡专家权重(GB,FP8)":>20}')
for G in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    m = E // G
    p = 1 - comb(E - m, K) / comb(E, K)          # 某张指定的卡上至少有一个被选中专家的概率
    remote = (G - 1) * p                          # 期望要去几张别的卡（家那张不算）
    traffic = remote * (SEND + BACK) / 1024
    w_gb = m * MOE_LAYERS * EXPERT_PARAMS / 1e9   # FP8 一字节一个参数
    print(f'{G:>4} {m:>8} {remote:>10.2f} {traffic:>14.1f} {w_gb:>20.1f}')

print()
# 一步里各卡收到的 token 数：256 张卡每卡 1 个专家（V3 解码的放法），路由均匀随机。
# 只说明“平均均匀不等于每一步均匀”；专家计算受显存带宽限制时（V3 解码，§3.4.2），耗时并不和 token 数成正比。
print('均匀随机路由、256 张卡每卡 1 个专家时，一步里各卡收到的 token 数：最忙那张 / 平均（200 次的平均）')
random.seed(0)
for N in (64, 256, 1024, 4096, 16384):
    ratios = []
    for _ in range(200):
        load = [0] * E
        for _ in range(N):
            for e in random.sample(range(E), K): load[e] += 1
        ratios.append(max(load) / (N * K / E))
    print(f'  一步 {N:>6} 个 token（所有卡合计）: 平均每卡 {N * K / E:6.1f} 个, 最忙/平均 = {sum(ratios) / len(ratios):.2f}')

