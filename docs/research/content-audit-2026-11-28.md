# 2026-11-28 内容与学习路径审查

本轮在既有 [2026-11-27 内容审查](content-audit-2026-11-27.md) 上复核。范围包括首页和三个总览、20 个模型快照、47 篇知识页、现有实验及新增模型对比和学习路径。正文做全量结构与链接检查，模型字段与层排布做全量源数据核对，公式、论文图表和实验数据按学习路径的关键结论做逐项复算与抽审。

## 复核清单

| 检查项 | 复核方式与结果 |
|---|---|
| 概念边界 | 沿五条路径查看先修依赖，以及同一术语在公式、模型和系统中的含义。修正共享 QK 描述中过强的必要条件，区分 KV 载荷、页分配、前缀复用和数据搬运。 |
| 公式和变量 | 全量检查 KaTeX 输出与原路由。重点复算点积缩放、RoPE 相对位置、FlashAttention 在线归一化、每层 KV、FFN 与路由乘加和 PD 带宽。补上 FlashAttention 公式中省略的缩放、掩码以及变量定义。 |
| 模型字段 | 取回 20 个模型的官方配置和模型卡。核对层数、隐藏维度、注意力头和可直接映射的专家字段、上下文上限，使用现有生成脚本重现 20 份层排布。词表和 K/V 维度随固定版本公布。 |
| 参数与容量 | 20 个模型提供带来源和范围的权重与 FFN 估算。DeepSeek-V3.2 和 GLM-5.3 按固定版本的配置和张量索引复算语言主干。窗口、索引和固定状态的估算范围可在分项口径中展开。 |
| 论文、图表与性能 | 已解析的 90 个 arXiv 编号均返回论文页。重点核对 FlashAttention 图 2 的硬件与输入条件、Orca 调度出处，以及 DistServe 图 1 的指标口径。其他性能结果保留各自的正文条件。 |
| 教学示意与实现 | 15 篇关键页面的来源栏把论文、官方实现、本站复算及教学示意分开标注。Attention 投影、在线 softmax、分页和 PD 实验均有对应的出处或假设说明。 |
| 代码与交互 | 确认原有 61 个实验和 120 个猜题仍可构建，核对 FlashAttention、MoE、RoPE、分页和 PD 的复算脚本。浏览器回归覆盖 61 个实验。 |
| 路由与页面 | 保留原有 71 个路由，新增 1 个对比页、6 个学习路径页面和 1 个问答图鉴。内部链接和片段目标无缺失。 |

## 已修正

- FlashAttention 的等价公式补齐缩放因子与可选掩码。I/O 实验图例说明标准实现的 Q/K/V 读取与分块算法的 Q 读取分别属于哪一部分。论文图 2 的 41.7 ms 与 7.3 ms 补齐硬件、序列、头数、维度和 batch。 [原论文](https://arxiv.org/abs/2205.14135)
- Attention 对共享 QK 的讨论收窄到点积、自匹配和非对称关系这些条件。区分数学结构约束与模型可以选择的设计。 [Transformer](https://arxiv.org/abs/1706.03762) · [Reformer](https://arxiv.org/abs/2001.04451)
- Gemma 4 31B 的模型对比使用 GeGLU。DeepSeek-V3 的 671B 静态权重估算明确排除 14B MTP。Inkling 循环层说明采用共用权重与重复执行的原始表述。 [Gemma 4 配置](https://huggingface.co/google/gemma-4-31B/blob/5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89/config.json) · [DeepSeek-V3 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/README.md) · [Inkling 模型卡](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/README.md)
- Orca 调度链接使用 USENIX 正式论文页。PD 实验说明把 Gbps 定义为给定请求速率所需的 KV 带宽。 [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [DistServe](https://arxiv.org/abs/2401.09670)
- 模型详情把超出配置的 128K 示例标成公式外推。比较页面超过配置上限时提示该限制。损坏的分享链接会补齐缺失模型并保留合法的选择。

## 可复核的计算示例

| 条件 | 预期结果 |
|---|---|
| Qwen3-0.6B 的 GQA；8,192 token、1 条序列、BF16 | `28 × 8 × (128 + 128) × 8192 × 2 = 939,524,096` 字节，页面 896 MiB。 |
| DeepSeek-V3 的 MLA；同样条件 | `61 × (512 + 64) × 8192 × 2 = 575,668,224` 字节，页面 549 MiB。 |
| Qwen3.8-27B；32K、1 条序列、8 位 KV | `16 × 4 × 512 × 32768 + 48 × 48 × 128 × 128 × 4 + 48 × 10240 × 4 × 2` 字节，页面 1.14 GiB。后两项是固定状态，改变 KV 载荷精度时保留。 |
| DeepSeek-V3 主模型；16 位权重 | `671 × 10⁹ × 16 / 8` 字节，页面 1.22 TiB。 |
| Qwen3-0.6B 的 FFN | `28 × 3 × 1024 × 3072` MAC / token，页面 0.26 GMAC。 |
| DeepSeek-V3 的 FFN 与路由 | `3 × 3 × 7168 × 18432 + 58 × (3 × 7168 × 2048 × 9 + 7168 × 256)` MAC / token，页面 24.28 GMAC。 |
| FlashAttention 算例；16K、128 维、BF16 | 单头前向标准为 2.02 GiB。每块 Q 取 16、64、128 行时为 8.01、2.01、1.01 GiB，和 `scripts/flash-attention/io_count.py` 一致。 |
| PD 示意；8 张 A100、5 张预填充与 3 张解码 | `min(5 × 5.6, 3 × 10) = 28` rps，`28 × 512 × 819200 × 8` bit/s，约 94 Gbps。数字是按给定实验条件推算。 |

## 发布前复核

- DeepSeek-V3.2 复算为 671,877,929,216 个语言主干参数，每 token 激活 37,477,128,448；GLM-5.3 分别为 743,377,000,704 和 40,298,928,384。两项含输出头，活跃口径中的输入嵌入只查表，MTP、量化缩放和路由校正缓冲另计。 [复算脚本](../../scripts/moe/dsa_params.py)
- ERNIE 5.5 Flash Preview 是 37 个 HCA 层和 6 个 MLA + DSA 层。后者合并近处窗口与索引候选，再读同一份 MLA 缓存。HCA 压缩器的滚动 FP32 状态另算。 [百度推理实现](https://github.com/baidu/vLLM-ERNIE/blob/ba322a5634f91d3e6f96ae711df72ddaf3c38b6e/src/vllm_ernie/models/ernie5_5/nvidia/attention.py) · [vLLM 压缩器](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/models/deepseek_v4/compressor.py)
- MiniMax-M3.1-Flash 的四个索引查询头共用每 token 一条 128 维 key。按一条 128K 序列和 BF16 算，主 KV 为 15 GiB，索引为 1.875 GiB。Step-5-Preview 的官方参考实现每八个 token 预留一条 256 维 FP8 摘要，另存两块 BF16 待压缩状态。 [MiniMax 推理实现](https://github.com/sgl-project/sglang/blob/888fd08012199b28e89bdee100497439c473fbf9/python/sglang/srt/models/minimax_m3.py) · [Step-5 参考实现](https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/inference/kernel.py#L1858)
- GLM-5.3、Hy4 和 Mistral Large 4 的公开实现只为负责计算位置的层创建索引器；Mistral 共用主 KV 的层跳过自己的缓存写入。 [GLM](https://github.com/huggingface/transformers/blob/518453161921c2e908a64913949dbaaafba64e3e/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py) · [Hy4](https://github.com/huggingface/transformers/blob/518453161921c2e908a64913949dbaaafba64e3e/src/transformers/models/hy_v4/modeling_hy_v4.py) · [Mistral](https://github.com/huggingface/transformers/blob/518453161921c2e908a64913949dbaaafba64e3e/src/transformers/models/mistral_large4/modeling_mistral_large4.py)
- FFN 与路由按各线性投影的输入宽度、输出宽度和执行次数计算。覆盖 Inkling 的循环、Kimi 和 ERNIE 的低维专家、Nemotron 的双矩阵 FFN、ERNIE 的两组路由打分及 Qwen3.8-Flash-Next 的共享专家门控。DeepSeek-V4.1-Flash 采用官方参考实现的完整主干。
- 47 篇知识页统一保留勘误入口，清理一律标作初稿的页脚。

## 估算与验证范围

- 缓存和权重采用逻辑载荷，显示使用的位宽、层数和序列条件。物理页取整、并行复制、量化辅助数据和工作区取决于部署。峰值显存、吞吐、准确率和跨机带宽需在指定版本、硬件、拓扑与工作负载上测量。
- 浏览器检查用桌面 Chrome 及移动端模拟。实体手机、读屏器和读者学习成效尚无实测记录。

## 逐页清单

公式按构建产物的 KaTeX 实例计数。实验只计实际交互图，猜题另计。引文列统计每页可点击的不同 arXiv 原文链接。来源栏是本轮新增的条件说明；各篇原有出处均保留。

| 知识页 ID | 公式 | 实验 | 围栏代码例 | arXiv 原文 | 新增来源栏 |
|---|---:|---:|---:|---:|---|
| `attention-scaling` | 48 | 1 | 1 | 1 | 有 |
| `attention-sink` | 15 | 2 | 0 | 3 |  |
| `attention` | 42 | 2 | 0 | 3 | 有 |
| `awq` | 50 | 1 | 0 | 1 |  |
| `chunked-prefill` | 4 | 1 | 0 | 3 | 有 |
| `continuous-batching` | 0 | 1 | 0 | 2 | 有 |
| `csa` | 20 | 2 | 0 | 1 |  |
| `dsa` | 21 | 1 | 0 | 2 |  |
| `embedding` | 9 | 1 | 0 | 0 |  |
| `expert-parallel` | 0 | 1 | 0 | 2 | 有 |
| `flash-attention` | 96 | 2 | 1 | 7 | 有 |
| `gated-deltanet` | 46 | 2 | 0 | 2 |  |
| `gptq` | 45 | 1 | 0 | 1 |  |
| `gqa` | 17 | 2 | 0 | 1 | 有 |
| `hca` | 7 | 1 | 0 | 1 |  |
| `hicache` | 0 | 1 | 0 | 1 | 有 |
| `hyper-connections` | 42 | 1 | 0 | 2 |  |
| `kda` | 24 | 1 | 0 | 1 |  |
| `kv-cache` | 51 | 2 | 0 | 1 | 有 |
| `lm-head` | 30 | 2 | 0 | 4 |  |
| `mamba` | 79 | 1 | 0 | 2 |  |
| `mha` | 40 | 2 | 0 | 2 |  |
| `mla` | 54 | 1 | 0 | 1 | 有 |
| `moe-routing` | 36 | 1 | 0 | 4 |  |
| `moe` | 16 | 1 | 0 | 6 | 有 |
| `mqa` | 24 | 1 | 0 | 3 |  |
| `mrope` | 11 | 1 | 0 | 4 |  |
| `mtp` | 30 | 1 | 0 | 2 |  |
| `ngram-embedding` | 16 | 1 | 0 | 1 |  |
| `nope` | 22 | 1 | 0 | 2 |  |
| `paged-attention` | 5 | 2 | 0 | 1 | 有 |
| `pd-disaggregation` | 0 | 1 | 0 | 5 | 有 |
| `qat` | 18 | 1 | 0 | 4 |  |
| `qk-norm` | 63 | 1 | 0 | 6 |  |
| `quantization` | 20 | 1 | 0 | 6 |  |
| `radix-attention` | 11 | 2 | 0 | 1 | 有 |
| `residual` | 19 | 2 | 0 | 3 |  |
| `rmsnorm` | 36 | 1 | 0 | 4 |  |
| `rope` | 43 | 1 | 0 | 4 |  |
| `sampling` | 18 | 2 | 0 | 3 |  |
| `smoothquant` | 36 | 1 | 0 | 1 |  |
| `speculative-decoding` | 32 | 2 | 0 | 3 | 有 |
| `swa` | 33 | 1 | 0 | 2 |  |
| `swiglu` | 50 | 1 | 0 | 2 |  |
| `tokenizer` | 0 | 1 | 0 | 2 |  |
| `vit` | 13 | 1 | 0 | 3 |  |
| `yarn` | 45 | 1 | 0 | 3 |  |
