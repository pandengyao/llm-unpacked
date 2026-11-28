# MoE 的参数放在哪、每个 token 用到多少。只按 config 的数字手算线性层，不用框架；用来核对论文的 671B / 37B 和 47B / 13B，
# 并给交互图 src/components/widgets/MoeSparse.svelte 提供同一套数字（交互图里用同样的公式在浏览器里算）。
#
# 数字来源：
# - DeepSeek-V3：config.json（hidden_size 7168，num_hidden_layers 61，first_k_dense_replace 3，intermediate_size 18432，
#   moe_intermediate_size 2048，n_routed_experts 256，n_shared_experts 1，num_experts_per_tok 8，num_attention_heads 128，
#   q_lora_rank 1536，kv_lora_rank 512，qk_nope_head_dim 128，qk_rope_head_dim 64，v_head_dim 128，vocab_size 129280，
#   tie_word_embeddings false）；论文 arXiv 2412.19437 §4.2 写 671B 总参数、每个 token 激活 37B（不含 MTP 模块）；
#   Hugging Face 仓库的 README_WEIGHTS.md 写激活 36.6B（含 0.9B 输出头）。
# 激活参数的口径：输出头要对整个词表打分，整张算进去；输入表每个 token 只查一行（7168 个数），不把整张表算作激活参数。
# - Mixtral 8x7B：config.json（hidden_size 4096，intermediate_size 14336，32 层，32 个 q 头、8 组 KV，8 个专家选 2，vocab 32000，
#   tie_word_embeddings false）；论文 arXiv 2401.04088 §1、§2 写 47B 稀疏参数、13B 激活。
# 不算 RMSNorm 的权重（每层几万个，可以忽略）。
# 用法：python3 -I moe_params.py

def swiglu(d, dff):
    """一个 SwiGLU FFN 的参数：门、上投影各 d×d_ff，下投影 d_ff×d，都不带 bias。"""
    return 3 * d * dff


B = 1e9
print('DeepSeek-V3')
d, L, dense = 7168, 61, 3
dff_dense, dff_exp = 18432, 2048
routed, shared, k = 256, 1, 8
H, q_rank, kv_rank, nope, rope, vdim, vocab = 128, 1536, 512, 128, 64, 128, 129280
moe_layers = L - dense
per_expert = swiglu(d, dff_exp)
# MLA：q 先压到 1536 再展开成 128 头 ×（128 + 64）；kv 压到 512，另有 64 维单独的 rope key；再展开成 128 头 ×（128 k + 128 v）；输出投影
attn_layer = d * q_rank + q_rank * H * (nope + rope) + d * (kv_rank + rope) + kv_rank * H * (nope + vdim) + H * vdim * d
attn = attn_layer * L
dense_ffn = swiglu(d, dff_dense) * dense
router = moe_layers * routed * d          # 每个 MoE 层一个 7168 × 256 的打分矩阵
head = vocab * d                           # 输出头：每个 token 都要对整个词表打分
emb = vocab * d * 2                        # 输入表 + 输出头，不共用（算总参数用）
always = attn + dense_ffn + router + head  # 每个 token 都要用到的部分（输入表只查一行，不计）
experts_all = moe_layers * (routed + shared) * per_expert
experts_used = moe_layers * (k + shared) * per_expert
print(f'  一个专家（7168 → 2048 → 7168）: {per_expert/1e6:.2f}M 参数')
print(f'  注意力（MLA）每层 {attn_layer/1e6:.1f}M，61 层 {attn/B:.2f}B；前 3 层稠密 FFN {dense_ffn/B:.2f}B；路由器 {router/B:.3f}B；输入表、输出头各 {head/B:.3f}B')
print(f'  每个 token 都用到的部分（含输出头，不含输入表）: {always/B:.2f}B')
print(f'  58 个 MoE 层的专家合计: {experts_all/B:.1f}B；每个 token 用到 {experts_used/B:.2f}B（{k} 个路由 + {shared} 个共享）')
total = always + (emb - head) + experts_all
print(f'  合计（加上输入表）: {total/B:.1f}B（论文 671B）')
print(f'  每个 token 激活: {(always + experts_used)/B:.1f}B（论文 37B；权重说明 36.6B，含 0.9B 输出头）')
print(f'  专家占总参数 {experts_all/total*100:.1f}%')
for n in (8, 16, 32, 64, 128, 256, 512):
    tot = always + (emb - head) - router + moe_layers * n * d + moe_layers * (n + shared) * per_expert
    act = always - router + moe_layers * n * d + experts_used
    print(f'  路由专家 {n:3d} 个、每个 token 选 8 个：总参数 {tot/B:7.1f}B，每个 token 用 {act/B:5.2f}B，其中路由器 {moe_layers*n*d/1e6:6.1f}M')
print(f'  路由器每个 token 的乘加：每层 {routed*d/1e6:.2f}M，58 层 {router/1e6:.0f}M；一个专家 {per_expert/1e6:.1f}M')
print()

print('Mixtral 8x7B')
d, dff, L, vocab = 4096, 14336, 32, 32000
nq, nkv, hd, n_exp, k = 32, 8, 128, 8, 2
per_expert = swiglu(d, dff)
attn = L * (d * nq * hd + 2 * d * nkv * hd + nq * hd * d)
router = L * n_exp * d
emb = vocab * d * 2
print(f'  一个专家: {per_expert/1e6:.0f}M 参数；注意力 {attn/B:.2f}B；输入表 + 输出头 {emb/B:.2f}B')
print(f'  合计: {(attn + router + emb + L*n_exp*per_expert)/B:.1f}B（论文 47B）')
print(f'  每个 token 激活（不含输入表）: {(attn + router + emb / 2 + L*k*per_expert)/B:.1f}B（论文 13B）')
