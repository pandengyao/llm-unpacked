# 各家最新开源主力模型（2026-11-26 调研）

我按你给的 15 个组织查了 Hugging Face API，下载了 24 份 config.json 和 15 份 README。Mistral Large 4、Nemotron 3 Ultra、MiniMax-M3.1-Flash、MiMo-V2.6-Pro 这四个最值得加，结构上都有站里还没有的东西。没有改仓库文件。meta-llama 的 config 要登录才能看（返回 401），没拿到。

- 下表的 `downloads` 是 API 返回的值，Hugging Face 的口径是近 30 天，不是累计。
- "已收录"指 `src/data/models.ts` 里已有这一条。"同构"指和已收录的某一条结构一样，只是规模或版本不同。

## 一、各组织最新的主力模型

| 组织 | 最新主力仓库 | 创建日期 | downloads | likes | 和 models.ts 的关系 |
|---|---|---|---|---|---|
| deepseek-ai | DeepSeek-V4.1-Flash-1017 | 2026-10-17 | 550,396 | 6,704 | 和已收录的 V4.1-Flash 同构：两份 config.json 逐字节相同，README 说它只是一次小更新 |
| Qwen | Qwen3.8-2.4T-A95B | 2026-08-08 | 30,264 | 1,414 | 未收录；和 Qwen3.8-27B 同构，FFN 换成 MoE |
| moonshotai | Kimi-K3 | 2026-06-13 | 674,720 | 12,026 | 和已收录的 Kimi-K3.1-Pro 同构，config 只有类名不同。K3.1-Pro 更新（2026-11-02，已收录） |
| zai-org | GLM-5.3（大模型） | 2026-08-25 | 1,081,011 | 2,542 | 未收录；结构和已收录的 GLM-5.3-Flash 完全不同 |
| MiniMaxAI | MiniMax-M3.1-Flash | 2026-10-17 | 149,243 | 621 | 未收录；和 MiniMax-M3（2026-06-02，dl 334,245，likes 1,608）同构 |
| google | diffusiongemma-26B-A4B-it（最新的语言模型） | 2026-06-09 | 485,861 | 1,351 | 未收录；主干和 gemma-4-26B-A4B 同构 |
| google | gemma-4-12B | 2026-05-23 | 47,034 | 893 | 和已收录的 Gemma 4 31B 同构 |
| openai | gpt-oss-120b / 20b | 2025-08-04 | 2,275,800 / 5,357,474 | 5,567 / 5,352 | 120b 已收录，之后没有新的语言模型 |
| meta-llama | Llama-4-Maverick-17B-128E-Instruct | 2025-04-01 | 16,671 | 531 | 未收录；一年半没更新，config 要登录 |
| mistralai | Mistral-Large-4-1T-A52B | 2026-09-30 | 22,906 | 1,684 | 未收录 |
| nvidia | NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 | 2026-06-03 | 748,562 | 391 | 未收录 |
| nvidia | NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16（更新、更小） | 2026-10-12 | 77,863 | 145 | 未收录；和 Ultra 同构 |
| tencent | Hy4 | 2026-10-29 | 2,898 | 335 | 未收录 |
| tencent | Hy4-flash | 2026-11-17 | 10,479 | 713 | 未收录；和 Hy4 不同构 |
| baidu | ERNIE-5.5-Flash-Preview | 2026-11-23 | 1,193 | 309 | 未收录 |
| stepfun-ai | Step-5-Preview | 2026-09-20 | 10,267 | 149 | 未收录 |
| XiaomiMiMo | MiMo-V2.6-Pro-RL（没有不带后缀的 V2.6-Pro） | 2026-09-21 | 31,901 | 834 | 未收录 |
| thinkingmachines | Inkling-2-Mini | 2026-11-17 | 96,527 | 6,063 | 已收录 |
| thinkingmachines | Inkling-2-Small | 2026-11-04 | 78,274 | 1,503 | 和 Inkling 2 Mini 同构，但没有循环层 |

下面这些按要求跳过了：
- 量化版：FP8、NVFP4、GGUF、QAT、MXFP8。
- 后训练或衍生版：MOPD、DSpark、DFlash。
- 研究版：TML-d24-varloop-research，和 Inkling 2 Mini 一样，只是循环层可变。
- 非语言模型：图像、视频、语音、OCR、Embedding。

## 二、各候选的 config.json 结构

### 注意力

| 模型 | 层数 | hidden | 每层注意力怎么排 | 头数 / KV 头 / 头维度 | MLA |
|---|---|---|---|---|---|
| Mistral-Large-4 | 72 `num_hidden_layers` | 6144 `hidden_size` | 72 层都是 `indexed_attention`（MLA 上的 DSA，`index_topk` 2048，`index_head_dim` 128）。`indexer_types` 里 44 层自己算索引（full），28 层共用（shared）。`kv_source_layers` 让部分层借别层的 KV：第 35 层的 KV 给 10 层用 | 64 `num_attention_heads` / 64 `num_key_value_heads` / `qk_head_dim` 128、`v_head_dim` 128 | `kv_lora_rank` 512，`qk_rope_head_dim` 64 |
| Nemotron-3-Ultra | 108 个块 `layers_block_type`：48 个 mamba、48 个 moe、12 个 attention | 8192 `hidden_size` | Mamba-2 和少数 GQA 层混合。Mamba 部分：`mamba_num_heads` 256、`mamba_head_dim` 64、`ssm_state_size` 128 | 64 / 2 / 128 `head_dim` | 无 |
| Nemotron-3.5-Super-VL | 88 个块：40 个 mamba、40 个 moe、8 个 attention | 4096 | 和 Ultra 一样 | 32 / 2 / 128 | 无 |
| MiniMax-M3.1-Flash | 60 | 6144 | 60 层都是按块稀疏的 GQA：`sparse_block_size` 128，挑 `sparse_topk_blocks` 16 块，`sparse_local_block` 1，索引头 `sparse_num_index_heads` 4 × 128 维 | 64 / 4 / 128 | 无 |
| MiniMax-M3 | 60 | 6144 | 和 M3.1-Flash 一样，只是前 3 层不稀疏（`sparse_attention_freq` 前 3 项是 0） | 64 / 4 / 128 | 无 |
| MiMo-V2.6-Pro | 70 | 6144 | `hybrid_layer_pattern`：60 层滑动窗口（`sliding_window` 128）、10 层全局，每 7 层 1 层全局。窗口层有 sink（`add_swa_attention_sink_bias` true），全局层没有 | 128 / 8 / 192（`head_dim`，`v_head_dim` 128） | 无 |
| Step-5-Preview | 92（`layer_types` 有 95 项，最后 3 项属于 MTP） | 4096 | 69 层滑动窗口（`sliding_window` 512）、23 层全局，3:1。全局层上加压缩稀疏：`compression_method` csa_block_compress，`compressed_indexer_compress_ratio` 4，`topk` 512。每个头有输出门（`use_head_wise_attn_gate`） | 64 / 4（`num_attention_groups`）/ 192 | 无 |
| GLM-5.3 | 78 | 6144 | 每层都是 MLA + DSA（`index_topk` 2048）。`indexer_types`：21 层自己算索引，57 层共用。没有线性注意力层 | 64 / 64 / `qk_head_dim` 256、`v_head_dim` 256 | 512 / 64 |
| Hy4 | 78 | 6144 | 78 层都是 `deepseek_sparse_attention`（`index_topk` 2048），索引器也是 21 层自己算、57 层共用。MLA 输出乘门（`gated_mla`），有可学习 sink（`learnable_sink`），有 QK 归一化（`qk_norm`） | 64 / 8 / `qk_head_dim` 256 | 512 / 64 |
| Hy4-flash | 42 | 3072 | 12 层 DSA、30 层滑动窗口（`sliding_window` 512） | 32 / 32 / 256 | 512 / 64 |
| ERNIE-5.5-Flash-Preview | 43 | 4096 | `compress_ratios`：37 层是 128（每 128 个 token 压成 1 条，和 DeepSeek V4 的 HCA 一样），每 7 层有 1 层是 -2（共 6 层）。我推测 -2 是 `hybrid_mla_attention` 写的 mqa_dsa 层，config 里没有直接写明。每层都有 `sliding_window` 128，`experimental_attention_variant` 写的是 dsv4_hybrid | 64 / 1 / 512（相当于 MQA） | `kv_lora_rank` 512，`qk_rope_head_dim` 64 |
| Qwen3.8-2.4T-A95B | 92 | 8192 | `layer_types`：69 层线性注意力、23 层全注意力（`full_attention_interval` 4），全注意力层输出乘门 | 64 / 4 / 256；线性层 16 个 key 头、128 个 value 头，每头 128 维 | 无 |
| Gemma-4-12B | 48 | 3840 | 40 层滑动窗口（1024）、8 层全局，5:1。全局层 `num_global_key_value_heads` 1、`global_head_dim` 512，K 和 V 共用（`attention_k_eq_v`） | 16 / 8 / 256 | 无 |
| diffusiongemma-26B-A4B | 30 | 2816 | 25 层滑动窗口（1024）、5 层全局。按块扩散生成，一次生成 `canvas_length` 256 个 token | 16 / 8（全局层 2）/ 256 | 无 |
| Inkling-2-Small | 48 | 4608 | `local_layer_ids` 40 层滑动窗口（1024）、8 层全局，用相对位置（`d_rel` 16，`rel_extent` 1024） | 48 / 8 / 128 | 无 |

### FFN、位置编码和其他

| 模型 | MoE：专家 / 每 token 用 / 共享 / 开头稠密层 | 位置编码 | 最大上下文 | 残差流 / MTP / 视觉 | README 写的总参数 / 激活参数 |
|---|---|---|---|---|---|
| Mistral-Large-4 | 128 `n_routed_experts` / 4 `num_experts_per_tok` / 1 `n_shared_experts` / 1 `first_k_dense_replace` | `rope_theta` 10,000；YaRN `factor` 2048，从 `original_max_position_embeddings` 512 拉长。每 4 层 1 层不加位置编码（`no_rope_layers`：18 层不加、54 层加） | 1,048,576 | 普通残差 / 无 / pixtral，30 层 | 约 1T / 52B（不算输入表和输出头是 49B） |
| Nemotron-3-Ultra | 512 / 22 / 1 / 无。路由专家在降维后的空间里算（LatentMoE，`moe_latent_size` 2048）；激活是 relu2 | config 有 `rope_theta` 10,000、`partial_rotary_factor` 1.0。注意力层实际用不用 RoPE 没核实 | 262,144 | 普通残差 / `num_nextn_predict_layers` 1 / 无 | 550B / 55B |
| Nemotron-3.5-Super-VL | 512 / 22 / 1，`moe_latent_size` 1024 | 同上 | 1,048,576 | 普通残差 / 1 / RADIO ViT-H，32 层 | 120B / 12B（取自名字） |
| MiniMax-M3.1-Flash | 128 `num_local_experts` / 4 / 1 / 3（`moe_layer_freq` 前 3 项是 0） | `rope_theta` 10,000,000，`rotary_dim` 64（`partial_rotary_factor` 0.5） | 1,048,576 | 普通残差 / M3 有 `num_mtp_modules` 7，M3.1-Flash 的 config 里没有这一项 / CLIP 式，32 层 | 约 428B / 23B（M3 的 README 也是这个数） |
| MiMo-V2.6-Pro | 384 / 8 / 无 / 1 | 全局层 `rope_theta` 10,000,000，`partial_rotary_factor` 0.334；窗口层 `swa_rope_theta` 10,000 | 1,048,576 | 普通残差 / 无 / ViT 28 层，另有音频编码器 `audio_config` | 1.02T / 42B |
| Step-5-Preview | 352 `moe_num_experts` / 8 / 有共享专家（`share_expert_dim` 1536）/ 3（`moe_layer_list` 从第 3 层开始） | 窗口层 `rope_theta` 10,000、整头旋转；全局层 10,000,000、转 1/3 | 1,048,576 | 普通残差 / `num_nextn_predict_layers` 3 / Perception Encoder，47 层 | 600B / 27B |
| GLM-5.3 | 256 / 8 / 1 / 3 | `rope_theta` 8,000,000，`qk_rope_head_dim` 64 | 1,048,576 | 普通残差 / 1 / 无 | README 没写参数量；说和 GLM-5.2 是同一个基座 |
| Hy4 | 256 / 8 / 1 / 1 | `rope_theta` 10,000,000，按 `mrope_section` [12, 10, 10] 分给时间、高、宽 | 1,048,576 | `hc_mult` 4（另有 `enable_ihc`）/ 无，换成 DFly2 草稿模型（`dfly_num_hidden_layers` 5）/ ViT 40 层 | 770B / 49B（另有视觉 1.23B） |
| Hy4-flash | 512 / 16 / 1 / 1；Engram 查找表放在第 `engram_layer_ids` [2, 12, 22, 32] 层 | DSA 层 `rope_theta` 10,000,000，窗口层 10,000 | 1,048,576 | `hc_mult` 4 / DFly2 / 有视觉 | 220B（其中 Engram 64B）/ 12B |
| ERNIE-5.5-Flash-Preview | 512 / 10 / 1 / 1；LatentMoE（`moe_latent_size` 2048），激活 SiTU | 压缩层 `compress_rope_theta` 160,000；`rope_theta` 8,000,000；YaRN 从 64K 拉长 16 倍 | 1,048,576 | `hc_mult` 4，用 Sinkhorn 约束（`hc_sinkhorn_iters` 20），即 mHC / DSpark 草稿（`dspark_target_layer_ids` [40, 41, 42]）/ 无 | 280B / 14B |
| Qwen3.8-2.4T-A95B | 512 / 10 / 有共享专家 | `rope_theta` 10,000,000，`partial_rotary_factor` 0.25 | 262,144 | 普通残差 / `mtp_num_hidden_layers` 1 / 无 | 2.4T / 95B |
| Gemma-4-12B | 稠密 | 窗口层 10,000；全局层 1,000,000，转 1/4 | 262,144 | 普通残差 / 无 / 有视觉和音频 | README 写 11.95B |
| diffusiongemma-26B-A4B | 128 / 8 | 同 Gemma 4 | 262,144 | 普通残差 / 无 / 有视觉 | 25.2B / 3.8B（取自 gemma-4-26B-A4B 的 README） |
| Inkling-2-Small | 384 / 8 / 0 | 相对位置，不用 RoPE | — | `n_layers_per_attn_res_block` 6 / `mtp_config` 5 层 / ViT 23 层 | 594B / 17B |

## 三、推荐加入的模型

| 优先级 | 模型（仓库） | 理由 |
|---|---|---|
| 1 | Mistral Large 4（mistralai/Mistral-Large-4-1T-A52B） | 欧洲最大的开源实验室，读者熟悉。MLA + DSA 之外，层与层之间共用 KV，每 4 层 1 层不加位置编码，这两点站里都还没有 |
| 2 | Nemotron 3 Ultra（nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16） | 站里第一个用 Mamba-2 状态空间层的模型，108 个块里只有 12 个注意力层；还有 LatentMoE，512 个专家选 22 个。可以把 3.5-Super-VL 当作同构的小一号，写进说明里 |
| 3 | MiniMax-M3.1-Flash（MiniMaxAI/MiniMax-M3.1-Flash） | MiniMax 现在的主力模型。在普通 GQA 上按 128 个 token 一块挑 16 块来算，和 DSA 按 token 挑不一样，正好对照 |
| 4 | MiMo-V2.6-Pro（XiaomiMiMo/MiMo-V2.6-Pro-RL） | 小米 1T 级的主力模型。窗口只有 128，窗口层和全局层 6:1，sink 只加在窗口层，和 gpt-oss（1:1）、Gemma 4（5:1）放在一起能看出比例怎么取舍 |
| 5 | GLM-5.3（zai-org/GLM-5.3） | 智谱的主力模型，下载 108 万。结构和已收录的 GLM-5.3-Flash 完全不同：没有线性注意力，78 层都是 MLA + DSA，57 层共用别层的索引结果 |
| 6 | Step-5-Preview（stepfun-ai/Step-5-Preview） | 3:1 的窗口加全局，只在全局层上做压缩稀疏，每个头有输出门。没有用 MLA，走的是另一条路 |
| 7 | Hy4（tencent/Hy4） | 腾讯的主力模型，770B / 49B。用了 DSA、门控 MLA、sink、4 路残差流、mRoPE，组件都是站里已有的，组合方式不同。它的 78 层、6144 维、21/57 的索引分配和 GLM-5.3 一模一样，可以在页面上点出来 |
| 8 | ERNIE 5.5 Flash Preview（baidu/ERNIE-5.5-Flash-Preview） | 百度的新模型，中文读者熟悉。结构基本照着 DeepSeek V4：每 128 个 token 压成 1 条、128 头共用 1 条 KV、4 路残差流、DSpark 草稿。适合展示 V4 的设计被别家采用；新东西不多，优先级排在后面 |
| 备选 | diffusiongemma-26B-A4B-it（google） | 用扩散的方式一次生成一段 token，不是一个接一个，生成方式是新的；主干就是 Gemma 4，要不要收看网站讲不讲生成方式 |

不建议加的：
- **Kimi-K3、DeepSeek-V4.1-Flash-1017**：和已收录的条目结构一样。
- **Qwen3.8-2.4T-A95B**：Qwen 的旗舰，但只是 Qwen3.8-27B 的 3:1 混合加上 MoE，新东西不多。如果想体现"实验室当前主力"，可以排到第 9。
- **Gemma-4-12B、Inkling-2-Small**：和已收录条目同族。
- **Llama 4**：最新版是 2025-04 的，config 要登录才能看。
- **OpenAI**：gpt-oss 之后没有新的语言模型。

加这些之前，`Model.family` 的取值要补上 mistral、nvidia、minimax、xiaomi、stepfun、tencent、baidu。Nemotron 的 Mamba 层在 `arch` 现有的四类里没有对应，需要决定是归到 'linear' 还是单独加一类。

下载的原始文件在 `/tmp/hfdl.IRg8`（模型列表）、`/tmp/hfcfg.flf1`（config.json）和 `/tmp/hfreadme.*`（README）。