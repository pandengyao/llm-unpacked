# Hugging Face 热门模型、零件增删、同类网站结构：调研

> 2026-11-25，多轮优化第 4 轮的调研环节。数据来自 Hugging Face `/api/models` 和各模型的 config.json、README。技术报告没有逐篇读，没核实的地方在文末列出。

**数据口径**

- **抓取时间**：2026-11-25 晚。
- **API**：Hugging Face `/api/models` 列表接口。我拉了四份：
  - `sort=trendingScore` 加 `filter=text-generation`，200 条；
  - `sort=downloads` 加 `filter=text-generation`，200 条；
  - `sort=likes30d` 加 `filter=text-generation`，200 条；
  - `sort=trendingScore` 不加过滤，1000 条。
- **字段**：`trendingScore`、`downloads`、`likes`、`createdAt`。`downloads` 是近期下载量，不是累计。例如 Qwen3.8-27B 的 `downloads` 是 6,047,011，`downloadsAllTime` 是 24,987,369。
- **参数量**：README 写了就用 README。没写就用 `/api/models/{id}` 的 `safetensors.total`，这个数包含视觉部分和 MTP。
- **config**：有 `text_config` 时取 `text_config`。
- **口径问题**：`filter=text-generation` 会漏掉大部分新旗舰。Inkling 2、Qwen3.8、DeepSeek-V4.1、Kimi K3、GLM-5.3-Flash、Hy4 的 `pipeline_tag` 都是 `image-text-to-text`。所以下面的趋势名次一律取“不加过滤”那份 1000 条的名次，只保留语言模型。

---

## 任务 1：Hugging Face 热门模型

### 1.1 当前最热的 20 个原始模型

已排除量化版、GGUF、合并模型和第三方微调。LingSante-3.1-flash 也排除了：它的 README 写明 “Built on Ling-3.1-flash”，是医疗方向的微调。

| 趋势名次 | 模型 | 发布方 | createdAt | 总参数 / 激活 | downloads | likes | trendingScore |
|---|---|---|---|---|---|---|---|
| 1 | Inkling-2-Mini | Thinking Machines | 2026-11-17 | 26.4B / 3.4B，循环 3 遍后等效 5.4B（README §3） | 96,527 | 5,888 | 1283.5 |
| 12 | Ling-3.2-air | inclusionAI | 2026-11-23 | 127.9B（safetensors）/ 未查到 | 1,467 | 195 | 168 |
| 13 | Hy4-flash | 腾讯 | 2026-11-17 | 220B，含 63.5B Engram / 文本 11.3B（README 表） | 10,479 | 687 | 165 |
| 14 | Qwen3.8-27B | 阿里 | 2026-08-05 | 27B 稠密（README） | 6,047,011 | 21,752 | 140.5 |
| 21 | Kolibri-1.1 | Aleph Alpha | 2026-11-20 | 75.1B（safetensors）/ 未查到 | 837 | 125 | 107 |
| 23 | SenseNova-Loop-9B | 商汤 | 2026-11-17 | 9.66B 稠密（safetensors） | 3,268 | 698 | 102.5 |
| 27 | ERNIE-5.5-Flash-Preview | 百度 | 2026-11-23 | 280B / 14B（Base 的 README） | 1,193 | 274 | 92.5 |
| 32 / 84 | DeepSeek-V4.1-Flash-1017 / V4.1-Flash | DeepSeek | 2026-10-17 / 09-10 | 552B 主干 + 196B Engram / 预填充 8B、解码 16B（README）。两版 config 完全相同 | 550,396 / 1,096,257 | 6,673 / 5,074 | 85 / 39 |
| 33 | Inkling-2-Small | Thinking Machines | 2026-11-04 | 594B / 17B（README） | 78,274 | 1,483 | 84.5 |
| 41 | Raon-1-mini | KRAFTON | 2026-11-24 | 28.8B（safetensors）/ 未查到 | 264 | 74 | 72 |
| 43 | Hy4 | 腾讯 | 2026-10-29 | 770B / 49B（README） | 2,898 | 307 | 70.5 |
| 53 | Aion-1.0-Instruct-2.3B | 微软 | 2026-11-18 | 2.29B 稠密（safetensors） | 6,005 | 300 | 59.5 |
| 68 | Maxwell-V1-Flash | maxwell-model | 2026-10-13 | 36.8B（safetensors）/ 未查到 | 4,344 | 415 | 45.5 |
| 82 | Qwen3.8-Flash-Next | 阿里 | 2026-08-24 | 125B / 6B，另有 51B n-gram 嵌入和 4B MTP（README） | 1,658,768 | 7,504 | 39.5 |
| 85 | Kimi-K3.1-Pro | 月之暗面 | 2026-11-02 | 2.8T / 104B（README） | 83,996 | 2,470 | 39 |
| 98 | GLM-5.3 | 智谱 | 2026-08-25 | 753B（safetensors）/ 未查到 | 1,081,011 | 2,537 | 35 |
| 107 | LFM3-1.7B | Liquid AI | 2026-10-23 | 1.73B 稠密 | 151,534 | 1,978 | 32.5 |
| 109 | Llama-3.1-8B-Instruct | Meta | 2024-07-18 | 8.03B 稠密 | 3,888,767 | 9,106 | 32 |
| 153 | Qwen3.6-35B-A3B | 阿里 | 2026-04-15 | 36.0B（safetensors）/ 名称里写 A3B | 3,207,136 | 3,185 | 26 |
| 155 | GLM-5.3-Flash | 智谱 | 2026-08-25 | 320B / 18B（README） | 6,226,276 | 3,327 | 26 |

名次再往后、和本站有关的模型：

- 173：gemma-4-E4B（dl 4,072,064）
- 197：Kimi-K3（dl 674,720，likes 12,025）
- 256：gemma-4-26B-A4B
- 275：DeepSeek-V4-Pro
- 278：Mistral-Large-4
- 295：gemma-4-31B（dl 5,431,138）
- 304：gpt-oss-120b（dl 2,275,800）

另外，gpt-oss-20b 在 text-generation 下载榜排第 9（dl 5,357,474）。

### 1.2 按“架构上有没有新东西值得讲”分类

括号里是 config 字段。

**A. 线性注意力混合：多数层不存 KV**

- Qwen3.8-27B、Qwen3.6-35B-A3B、SenseNova-Loop-9B：Gated DeltaNet 和全注意力 3:1（`layer_types`，`full_attention_interval` = 4）。
- Qwen3.8-Flash-Next：同样 3:1，但全局层换成了 QSA，一种按微块挑选的稀疏注意力（README）。
- Kimi K3 / K3.1 Pro：69 层 KDA，加 24 层 Gated MLA（K3）或 Gated DSA（K3.1）（README 表，`linear_attn_config.kda_layers`）。
- GLM-5.3-Flash：34 层 KDA 加 11 层 MLA+DSA（`layer_types`）。这是 GLM 系列第一次用混合注意力（README）。
- Ling-3.1-flash、Ling-3.2-air：KDA 混合（`kda_safe_gate` 等字段，`model_type` 为 `bailing_hybrid`）。

**B. 稀疏或压缩：每层还存 KV，但只看一部分**

- DeepSeek-V4.1-Flash：用 CSA2，每层是 Full、Reindex、Reuse 三种模式之一，配 128 窗口的 SWA。KV 和索引跨层共享（`kv_source_layer_ids`、`index_source_layer_ids`）。另外是因果编码器-解码器（CED）结构（README）。
- ERNIE 5.5 Flash：37 层 HCA 加 6 层 MLA-DSA（README）。这里 HCA 单独使用，没有配 CSA。
- GLM-5.3 和 Hy4：每层都是 MLA+DSA，索引跨层复用。GLM-5.3 的 `indexer_types` 是 21 个 full、57 个 shared。
- Mistral Large 4：MLA+DSA，索引复用，还跨层共享 KV（`kv_source_layers`）。
- Hy4-flash：12 层 DSA 加 30 层 SWA。
- Kolibri-1.1：40 层 sliding 加 10 层 `indexed_attention`。

**C. 滑窗和全局交替：全局层仍是标准注意力**

| 模型 | 滑窗 : 全局 | 窗口（token） |
|---|---|---|
| gpt-oss | 1:1 | 128 |
| Gemma 4 | 5:1 | 1024 |
| Inkling 2 | 5:1 | 1024 |
| Aion | 3:1 | 2048 |
| LFM3 | 卷积层、256 窗口的 SWA、全注意力三种混排 | 256 |

**D. 残差和深度**

- **加宽残差流**：
  - `hc_mult` = 4：V4/V4.1、GLM-5.3-Flash、ERNIE 5.5、Hy4/Hy4-flash（腾讯叫 iHC）；
  - `mhc.streams` = 2：SenseNova-Loop；
  - Qwen3.8-Flash-Next 的 Gated Residual（`hc_count` = 4）；
  - Raon（`raon_mhc_streams`）、Maxwell（`mhc_*`）。
- **Attention Residuals**：Kimi K3/K3.1（`attn_res_block_size` = 12）、Inkling 2（`n_layers_per_attn_res_block` = 6）。
- **循环层**：
  - Inkling-2-Mini 把第 6 到 18 层跑 3 遍（`loop_config`）。README 说 24 层权重跑出 48 次层计算。
  - SenseNova-Loop 把第 4 到 28 层跑 2 遍（`loop_settings`）。

**E. MoE 和参数放在哪**

- **LatentMoE**，专家在压缩后的维度里计算：
  - Kimi K3：`routed_expert_hidden_size` = 3584，896 个专家选 16；
  - Hy4-flash：1536；
  - ERNIE：`moe_latent_size` = 2048；
  - Nemotron 3：`moe_latent_size` = 2048。
- **N-gram 嵌入**：V4.1 的 Engram 有 196B，Hy4-flash 的 Engram 有 63.5B，Qwen3.8-Flash-Next 有 51B（都出自 README）。
- **不设共享专家**：Inkling 2（`n_shared_experts` = 0）、gpt-oss、MiMo-V2.6。

**F. 位置编码**

- **只转部分维度的 RoPE**：Qwen3.x 的 `partial_rotary_factor` 是 0.25，Gemma 4 全局层 0.25，MiniMax M3 0.5，Ling 0.5，LFM3 全局层 0.5。
- **NoPE**：
  - Kimi K3（`mla_use_nope`）；
  - GLM-5.3-Flash（`qk_rope_head_dim` = 0）；
  - Mistral Large 4，每 4 层有 1 层不加（`no_rope_layer_interval` = 4）。
- **相对位置偏置**：Inkling 2 的 `text_config` 里没有任何 rope 字段，只有 `d_rel` = 16、`rel_extent` = 1024。
- **mRoPE**：Qwen3.x 的 `mrope_section` 是 [11,11,10]，Hy4 是 [12,10,10]。

**G. 结构标准但很流行，适合做对照**

- Qwen3-0.6B：dl 14,369,571，text-generation 下载榜第 2。
- Llama-3.1-8B-Instruct：dl 3,888,767。
- gpt-oss-20b：dl 5,357,474。
- Gemma 4 31B：dl 5,431,138。

### 1.3 现有 9 个模型的去留

| 现有模型 | 趋势名次（1000 条内） | downloads | 建议 | 理由 |
|---|---|---|---|---|
| Qwen3-0.6B | 341 | 14,369,571 | 保留 | 结构最标准，下载量最大，用来做对照 |
| Qwen3-235B-A22B | 不在前 1000 | 264,487 | 删除 | 结构就是 0.6B 加 MoE，没有新东西。GQA 页问题里的 94 → 5.9 GiB 可以留作零件页的例子，只是“哪些模型用了它”会少一项 |
| Qwen3-Next-80B-A3B | 不在前 1000 | 125,799 | 换成 Qwen3.8-Flash-Next | 骨架几乎一样（都是 48 层，512 个专家选 10 个外加 1 个共享专家），后者加了 QSA、Gated Residual、N-gram 嵌入，正好讲“改了什么” |
| Qwen3.5-397B-A17B | 不在前 1000 | 368,253 | 换成 Qwen3.8-27B | 同属 `qwen3_5` 架构，mRoPE 都是 [11,11,10]，都是 3:1。Qwen3.8-27B 的点赞（21,752）是所有语言模型里最高的 |
| DeepSeek-V3 | 不在前 1000 | 1,085,302；同结构的 R1 是 1,479,121 | 保留 | MLA、MoE、MTP 都从这里讲起，GLM-5、Kimi、Hy4、Mistral Large 4 都沿用 MLA |
| DeepSeek-V3.2 | 608 | 11,349,478，下载榜第 5 | 保留 | DSA 的源头，GLM-5.x、Kimi K3.1、Hy4、Mistral Large 4、ERNIE 都在用。`configUrl` 可以换成 `deepseek-ai/DeepSeek-V3.2`：我逐字段比过，它和 V3.2-Exp 的 config 完全相同 |
| DeepSeek-V4-Pro | V4-Pro 排 275；0813 不在前 1000 | 283,507；0813 是 41,465 | 保留 | 不先讲 V4，V4.1 的 CSA2 和 mHC 讲不清。V4-Pro 和 0813 的 config 只差 DSpark 字段，以及 `compress_ratios` 末尾 0 的个数（1 个和 3 个） |
| Kimi K2 | 不在前 1000 | 232,698 | 删除 | 结构和 V3 相同，只把头数从 128 减到 64。“MLA 的缓存和头数无关”这一点可以挪到 MLA 页 |
| Kimi Linear | 不在前 1000 | 39,342 | 换成 Kimi K3.1 Pro | K3 把 KDA 加不带 RoPE 的 MLA 这套放大到了 2.8T |

**推荐加入的模型**

- **第一档**：
  - Inkling 2 Mini
  - DeepSeek-V4.1-Flash
  - Qwen3.8-27B（替换 3.5）
  - Qwen3.8-Flash-Next（替换 Next）
  - Kimi K3.1 Pro（替换 K2 和 Kimi Linear）
  - GLM-5.3-Flash
  - Hy4-flash
  - gpt-oss-120b（对照）
  - Gemma 4 31B（对照）
- **第二档，可选**：
  - ERNIE 5.5 Flash：HCA 单独使用的例子；
  - Mistral Large 4：跨层共享 KV 的例子；
  - GLM-5.3：DSA 加 IndexShare 的例子；
  - Nemotron 3 Ultra：唯一的 Mamba 混合，趋势不在前 1000，但 dl 有 748,562；
  - MiniMax M3：趋势不在前 1000，MiniMax 在榜上的是视频模型 H3。
- **不加**：
  - Llama：结构和 Qwen3-0.6B 重复，而且 config 需要申请权限才能看；
  - Phi、Seed：没有热门的开放文本模型，Phi-4-mini 的趋势分是 4，Seed 最高是 1。

### 推荐模型的 config 摘要

列名对应的字段：层数是 `num_hidden_layers`，hidden 是 `hidden_size`，头数是 `num_attention_heads`，KV 头是 `num_key_value_heads`，上下文是 `max_position_embeddings`。其他字段名直接写在格子里。

| 模型 | 层数 | hidden | 头 / KV 头 / head_dim | 注意力类型和层排布 | 专家：总数 / 激活 / 共享 | 位置编码 | 上下文 |
|---|---|---|---|---|---|---|---|
| Inkling 2 Mini | 24。`loop_config` 的 `core_start` = 6、`core_end` = 18、`num_passes` = 3 | 2304 | 24 / 8 / 128 | `local_layer_ids` 有 20 层，`sliding_window_size` = 1024；全局层是第 5、11、17、23 层（从 0 数）；`n_layers_per_attn_res_block` = 6；`final_logit_softcapping` = 30 | 128 / 8 / 0（`n_routed_experts` / `num_experts_per_tok` / `n_shared_experts`） | 主干没有 rope 字段，只有 `d_rel` = 16、`rel_extent` = 1024。`mtp_config` 里有 `rope_theta` = 1e6 | 1,048,576（`model_max_length`） |
| DeepSeek-V4.1-Flash | 40，README 说是 20 层编码器加 20 层解码器 | 5120 | 64 / 1 / 512，`qk_rope_head_dim` = 64 | `compress_ratios` 前 40 项：2 个 0、18 个 2（第 2 到 19 层）、20 个 1（第 20 到 39 层）；`sliding_window` = 128；`kv_source_layer_ids` = [2,8,14,20]；`index_topk` = 512；`hc_mult` = 4；`engram_layer_ids` = [1,14] | 384 / 6 / 1，`scoring_func` = sqrtsoftplus | `rope_theta` = 1e4，YaRN `factor` = 16（原长 65,536）；`compress_rope_theta` = 160000 | 1,048,576 |
| Qwen3.8-27B | 64 | 5120 | 24 / 4 / 256 | `layer_types`：48 层 `linear_attention` 加 16 层 `full_attention`；`linear_num_key_heads` = 16，`linear_num_value_heads` = 48 | 稠密，`intermediate_size` = 17408 | `partial_rotary_factor` = 0.25，`mrope_section` = [11,11,10]，`rope_theta` = 1e7 | 262,144；README 说 YaRN 可到 1M |
| Qwen3.8-Flash-Next | 48 | 2560 | 24 / 2 / 256 | 36 层 GDN 加 12 层 QSA；`indexer_n_heads` = 4，`indexer_kv_heads` = 1，`indexer_budget` = 2048，`indexer_compress_ratio` = 4；`hc_count` = 4；`ngram_size` = 3，`ple_layer_ids` = [2] | 512 / 10 / 1（`num_experts` / `num_experts_per_tok`；共享专家看 `shared_expert_intermediate_size` = 640） | 同 Qwen3.8-27B | 262,144 |
| Kimi K3.1 Pro | 93 | 7168 | 96 / 96（MLA）：`kv_lora_rank` = 512，`qk_nope_head_dim` = 128，`qk_rope_head_dim` = 64 | `kda_layers` 69 层，加 `dsa_config.dsa_layers` 24 层（第 4、8、…、92、93 层，从 1 数）；`index_topk` = 2048；`attn_res_block_size` = 12 | 896 / 16 / 2（`num_experts` / `num_experts_per_token` / `num_shared_experts`），`routed_expert_hidden_size` = 3584 | `mla_use_nope` = true | 1,048,576 |
| GLM-5.3-Flash | 45 | 4096 | 64 / 64（MLA）：`kv_lora_rank` = 512，`qk_rope_head_dim` = 0 | 34 层 `linear_attention`（KDA）加 11 层 `deepseek_sparse_attention`（第 3、7、…、43 层）；`index_topk` = 2048，`index_kpool` = 4；`hc_mult` = 4 | 288 / 8 / 1，`first_k_dense_replace` = 3 | `mla_use_nope` = true | 1,048,576 |
| Hy4-flash | 42 | 3072 | DSA 层 32 头，SWA 层 64 头（`swa_num_attention_heads`）；MLA 的 `qk_head_dim` = 256 | 12 层 `deepseek_sparse_attention` 加 30 层 `sliding_attention`，README 写作 “2 × Sparse → 10 × (3 × SWA → Sparse)”；`sliding_window` = 512；`learnable_sink` = true；`gated_mla` = true；`hc_mult` = 4；Engram 在第 2、12、22、32 层 | 512 / 16 / 1，`routed_expert_hidden_size` = 1536 | mRoPE [12,10,10]；SWA 层 `rope_theta` = 1e4，DSA 层 1e7 | 1,048,576 |
| gpt-oss-120b | 36 | 2880 | 64 / 8 / 64 | 18 层 sliding 加 18 层 full，交替排；`sliding_window` = 128；`attention_bias` = true；gpt-oss-20b 的权重索引里每层都有 `self_attn.sinks`（120b 的索引没查） | 128 / 4 / 0（`num_local_experts`） | `rope_theta` = 150000，YaRN `factor` = 32（原长 4,096） | 131,072 |
| Gemma 4 31B | 60 | 5376 | 32 / 16 / 256；全局层 `num_global_key_value_heads` = 4，`global_head_dim` = 512 | 50 层 sliding 加 10 层 full（第 5、11、…、59 层）；`sliding_window` = 1024；`attention_k_eq_v` = true，第 5 层的权重里确实没有 `v_proj` | 稠密，`intermediate_size` = 21504。26B-A4B：128 个专家选 8 个 | 滑窗层 `rope_theta` = 1e4；全局层 `rope_type` = proportional、`partial_rotary_factor` = 0.25 | 262,144 |

**第二档模型的要点**

- **ERNIE 5.5 Flash Base**：43 层；`compress_ratios` 是 37 个 128（HCA）和 7 个 −2。README 说有 6 层 MLA-DSA，多出的 1 项我推测属于 MTP。512 个专家选 10 个，外加 1 个共享专家；`moe_latent_size` = 2048；`hc_mult` = 4；`add_full_attention_sink_bias` = true。
- **Mistral Large 4**：72 层 MLA+DSA；`indexer_types` 是 44 个 full、28 个 shared。`kv_source_layers` 让第 39、43、…、71 层（共 9 层）直接用第 35 层的 KV；`no_rope_layers` 里有 18 层是 0。
- **Nemotron 3 Ultra**：`layers_block_type` 共 108 块：48 块 Mamba、48 块 MoE、12 块注意力；512 个专家选 22 个外加 1 个共享专家。

### 1.4 模型怎么分组

模型扩到 8 个以上发布方后，按家族分会出现很多只有一个模型的组，而且组名说明不了结构。建议左侧目录改成按架构分组，发布方作为条目上的小字标签。

分组在构建时由 `layer-patterns.json` 算出，规则按顺序判断：

1. 有线性层，归入“线性注意力混合”；
2. 否则有稀疏或压缩层，归入“稀疏或压缩”；
3. 否则有 SWA，归入“滑窗加全局”；
4. 都没有，归入“全注意力”。

按推荐清单分出来是这样：

| 组 | 模型 |
|---|---|
| 全注意力 | Qwen3-0.6B、DeepSeek-V3 |
| 滑窗加全局 | gpt-oss-120b、Gemma 4、Inkling 2 Mini |
| 稀疏或压缩 | V3.2、V4-Pro、V4.1-Flash、Hy4-flash |
| 线性注意力混合 | Qwen3.8-27B、Qwen3.8-Flash-Next、Kimi K3.1 Pro、GLM-5.3-Flash |

Inkling 的循环层这类“深度”特征用标签标出来。总览页可以再加按发布方、按时间排序的切换。

---

## 任务 2：零件清单增删

### 建议新增

| 零件 | 用到它的模型（config 字段） | 为什么单独成页 |
|---|---|---|
| **残差流加宽（mHC、iHC、Gated Residual）** | 见 1.2 节 D 的“加宽残差流”：8 个发布方在用 | 现在只用 `residual` 字段加零件注释交代，热门新模型半数以上都有它。“为什么 1 条残差流不够、混合矩阵为什么要加约束”值得单独讲。可以放进“残差与归一化”一行 |
| **门控注意力和 attention sink**（一页讲两者） | 门控：Qwen3.x（README 写的是 Gated Attention）、Kimi K3（Gated MLA）、Hy4（`gated_mla`）、ERNIE（`use_gated_attn`）、Ling（`gated_attention_proj_granularity_type`）。sink：gpt-oss（`self_attn.sinks`）、Hy4-flash（`learnable_sink`）、ERNIE（`add_full_attention_sink_bias`）、MiMo（`add_swa_attention_sink_bias`） | 两者回答同一个问题：softmax 必须分配满 1，没有该看的内容时注意力往哪放。Raschka 画廊首页有 29 处链接指向 gated-attention 页 |
| **循环层** | Inkling-2-Mini（`loop_config`，趋势第 1）、SenseNova-Loop（`loop_settings`）。Raschka 还收录了 GLM-5.4（第 27 到 54 层跑两遍） | “24 层权重做 48 层计算，省了什么、没省什么”。现有零件都覆盖不到这个问题 |
| **N-gram 嵌入（Engram）**（第 4 优先） | V4.1（196B）、Hy4-flash（63.5B）、Qwen3.8-Flash-Next（51B） | 三家都把很大一部分参数放进查表，而不是放进专家。可以放进“输入”一行，Gemma 4 E 系列的 PLE（`hidden_size_per_layer_input`）作为对照 |

### 并进已有零件页，不单列

- **RoPE 页**：加“只转部分维度”一节（Qwen3.x 0.25、Gemma 4 0.25、MiniMax 0.5）和 mRoPE 一节。现在模型数据里用 `ropeOnly` 文字交代这件事。
- **MLA 页**：加 Gated MLA、不带 RoPE 的 MLA（GLM-5.3-Flash 的 `qk_rope_head_dim` = 0）、V4 里 MLA 退化成 MQA 的情况。
- **DSA 页**：
  - 加“索引跨层复用”：GLM、Hy4、Mistral 的 `indexer_types` 都是 full 和 shared 混排；
  - 加“按块挑选”的几种变体：
    - QSA：按微块选；
    - MiniMax MSA：128 个 token 一块，选 16 块；
    - Step-5：每块 8 个 token，选 512 个；
    - Hy4-flash：IndexPool。
- **KV cache 页**：加跨层共享 KV，例子有 Mistral 的 `kv_source_layers`、Gemma E4B 的 `num_kv_shared_layers` = 18、V4.1 的 CED。
- **MoE 页**：加 LatentMoE 一节（Kimi K3、Hy4-flash、ERNIE、Nemotron）。
- **MTP 页和投机解码页**：加 DSpark（V4-Pro-0813、V4.1、Mistral Large 4）和 DFly2（Hy4）。
- **SWA 页**：现在的 relations 只和 CSA 配对，应补上 gpt-oss、Gemma、Inkling、Hy4-flash 这几种滑窗和全局的交替比例。
- **细节**：SwiGLU 截断（`swiglu_limit`：gpt-oss 是 7，V4.1 和 Hy4 是 10）和 logit softcap（Gemma 4、Inkling 2、Mistral L4 都是 30）各放进 SwiGLU 页和采样页的一小节。

### 不加

- **Lightning Attention**：当前热门模型的 config 都没用到。MiniMax M3 是 GQA 加 MSA。
- **MuonClip / Muon**：属于训练，不是结构。ERNIE 的 README 提到用 Muon 训练，可以留给以后的“训练”入口。
- **Mamba-2**：目前只有 Nemotron 一家在用，等加了 Nemotron 再说。
- **相对位置偏置**：只有 Inkling 一家，先放在 Inkling 的模型页里讲。

### 合并和删除

- 33 个零件里没有必须删的。
- **HCA 保持单独一页**：ERNIE 5.5 只用 HCA 不用 CSA，说明 HCA 可以独立存在。
- **YaRN 要留**：V4.1、gpt-oss、ERNIE、Mistral 都在用，Qwen3.8 也推荐用它扩到 1M。
- **KDA 要留**：采用面比预想的宽，有 Kimi K3、GLM-5.3-Flash、Ling 三家。
- **HiCache 可以并进 RadixAttention**（或 KV cache 页）。它是 SGLang 的实现名，独立成页的理由比较弱。

---

## 任务 3：同类网站的页面结构

| 站点 | 怎么组织 | 模型和机制怎么互相链接 | 对比和时间线 |
|---|---|---|---|
| Raschka 的 LLM Architecture Gallery（132 个模型，11 月 23 日更新） | 卡片墙，默认只显示 2026 年起的模型，按时间倒序。可按发布时间、总参数档、架构类型（Dense/MoE/Hybrid/Recurrent）、公司筛选；可按日期、AA 指数、名称、公司、国家、规模排序 | 卡片底部的 Related concepts 链到约 25 个概念页。概念页正文链回具体模型卡，例如 mHC 页链到 `#card-deepseek-v4-1-flash`。模型详情页不链概念页：Kimi K3 那页只链回卡片、内存计算器和 KV 计算说明 | 有两模型对比工具、注意力机制分布统计页（每种机制有几个模型、是哪些）、激活参数比例页、内存计算器、按日期的更新记录、RSS |
| Raschka 的 Big LLM Architecture Comparison（最后更新 2026-04-02） | 一篇长文，按模型分节，从 DeepSeek V3 到 Gemma 4，大致按发布先后。每个机制在第一个用它的模型那节讲，后面只说“前面讲过” | 文内锚点 | 成对的架构对比图，三张时间线图（图 38、41、47），没有文字表格 |
| Lilian Weng 的 The Transformer Family v2 | 按问题分节：位置编码、长上下文、自适应计算、高效注意力。模型只是节里的条目 | arXiv 链接加页内锚点 | 只有一张符号表，没有时间线 |
| HF 博客的 MoE 长文 | 一个概念一篇：基础、研究、实践，Mixtral 和 Switch 作为贯穿全文的例子 | 没有独立的概念页，页尾有自动生成的 “Models mentioned” 卡片 | 历史用文字叙述，没有对比表 |

**和本站比**

本站的双向链接已经齐了：

- 模型页的层统计里每个零件都带链接（`src/pages/models/[id].astro` 第 74 行）；
- 零件页有“哪些模型用了它”（`src/layouts/Topic.astro`）。

这一点比 Raschka 的模型详情页完整。

**缺的子页面**

1. **对比页**：Raschka 有对比工具，本站没有。总览页现在是按家族排的行列表，不能横向比。建议做成“选两个模型”：层条带对齐，配置逐项列出，只高亮不同的地方。没选的时候显示“模型 × 零件”矩阵。这也符合“每次状态变化交代清楚”的理念。
2. **零件谱系时间线**：`parts.ts` 已经有 `evolves_from` 关系，`models.ts` 有 `released`，可以在构建时生成“这个零件谁先用、谁跟进”。以 DSA 为例：V3.2-Exp（2025-09）→ GLM-5（2026-02）→ Mistral Large 4（2026-09）→ Kimi K3.1 Pro（2026-11），日期都取仓库创建时间。时间线可以放在每个零件页，也可以单独做一页“演化”。
3. **KV cache 问题页**：PLAN.md 里已经规划了。Raschka 在每张卡片上都标了每 token 的 KV 大小，本站目前只在 highlight 的文字里零散提到，优先级排在前两项之后。

**多余的**

三个入口都没有重复。`src/pages/dev/figures.astro` 自己的注释写着“临时页……提交前删掉”，现在仓库还没提交，提交前要处理。

---

## 没查到的

- **likes30d**：API 接受这个排序参数，但返回结果里没有这个数值，只能看名次。
- **Llama-3.1-8B-Instruct 的 config**：仓库需要申请访问，curl 返回 “Access to model … is restricted”。
- **激活参数**：GLM-5.3、Ling-3.2-air、Kolibri-1.1、Raon-1-mini、Maxwell 的 README 和 config 里都没找到。
- **技术报告**：一份都没读，只看了 README 和 config。因此以下几点没核实：
  - V4.1 的 `compress_ratios` 里 0、1、2 分别对应 Full、Reindex、Reuse 中的哪一种；
  - Inkling 2 的 `d_rel` 是否就是相对位置偏置，以及它是否用门控 GQA。这两点来自 Raschka 的卡片，config 里没看到门控字段；
  - Nemotron 3 是否不加位置编码：Raschka 写的是 NoPE，config 里却有 `rope_theta` = 10000；
  - ERNIE `compress_ratios` 第 44 项是不是 MTP。
- **GLM-5.4**：Raschka 在 11 月 23 日收录了，但 Hugging Face API 搜 “GLM-5.4” 没有结果。
- **没读全的页面**：Raschka 长文的第 17 到 23 节和画廊页后半部分因抓取截断没读到；模型详情页只看了 Kimi K3 一页。画廊上各概念页链接的出现次数是我从首页 HTML 数的，只能近似反映有多少模型用到它。

---

## 摘要

**最该加的模型**

- Inkling 2 Mini：趋势第 1，用了循环层和相对位置偏置；
- DeepSeek-V4.1-Flash：CED、CSA2、Engram；
- Kimi K3.1 Pro：替换 K2 和 Kimi Linear；
- GLM-5.3-Flash：KDA 加 DSA 再加 mHC，近期下载 622 万；
- Qwen3.8-27B：替换 Qwen3.5，点赞 21,752。

gpt-oss 和 Gemma 4 作为结构标准的对照。

**最该加的零件**

- 残差流加宽（mHC、iHC、Gated Residual），8 个发布方在用；
- 门控注意力和 attention sink 合成一页；
- 循环层。

**最该加的子页面**

- 两模型对比页：层条带对齐，配置差异高亮；
- 零件谱系时间线：谁先用、谁跟进，构建时生成。
## 2026-11-27 补：首页常驻哪几个模型

用户要求：结构图下面常驻的模型放“最热门、大家最感兴趣的，或者最新的”。原来是每种处理前文的方式各挑一个代表（Qwen3-0.6B、DeepSeek-V3、DeepSeek-V4-Pro、gpt-oss-120b、Qwen3.8-27B、Kimi K3.1 Pro），里面有一年多以前的模型。

2026-11-27 从 Hugging Face API 取的数（`/api/models/<repo>` 的 downloads 是近 30 天下载，likes 是累计点赞；趋势榜是 `/api/models?sort=trendingScore`）：

| 模型 | 发布 | 近 30 天下载 | 点赞 | 趋势榜 |
|---|---|--:|--:|---|
| Inkling 2 Mini | 2026-11 | 9.7 万 | 6,361 | 全站第 1（1430） |
| Qwen3.8-27B | 2026-08 | 575 万 | 21,886 | 全站约第 21 |
| ERNIE 5.5 Flash Preview | 2026-11 | 1,193 | 360 | 文本生成第 7 |
| DeepSeek-V4.1-Flash | 2026-09 | 110 万 | 5,119 | 新版 -1017 在榜（72） |
| Kimi K3.1 Pro | 2026-11 | 8.4 万 | 2,541 | 在榜（37） |
| GLM-5.3-Flash | 2026-08 | 623 万 | 3,338 | — |
| gpt-oss-120b | 2025-08 | 224 万 | 5,573 | — |
| DeepSeek-V3.2 | 2025-12 | 1,200 万 | 1,622 | — |
| Qwen3.8-Flash-Next | 2026-08 | 166 万 | 7,586 | — |
| DeepSeek-V3 | 2024-12 | 96 万 | 4,472 | — |
| Qwen3-0.6B-Base | 2025-04 | 45 万 | 231 | — |

选了 7 个（1280 宽下一行放得下）：Inkling 2 Mini、Qwen3.8-27B、ERNIE 5.5 Flash、DeepSeek-V4.1-Flash、Kimi K3.1 Pro、GLM-5.3-Flash、gpt-oss-120b。理由：前两个是现在最热的（趋势榜第一、点赞最多），ERNIE 和 Kimi 是本月刚发布、在榜上的；V4.1-Flash 是 DeepSeek 最新一代里下载最多的；GLM-5.3-Flash 近 30 天下载最多；gpt-oss-120b 是 OpenAI 唯一的开放权重模型，点赞仍很高。四种处理前文的方式也都在里面（窗口：Inkling、gpt-oss；线性：Qwen3.8、Kimi、GLM-Flash；稀疏：ERNIE、V4.1）。DeepSeek-V3.2 下载量最大，但 V4.1 已经取代它，放在“全部模型”里。Qwen3-0.6B 是全站的参考模型，正文里一直用它，不需要常驻。

Hugging Face 上也有不在本站的热门新模型（Hy4-flash、SenseNova-Loop-9B、Inkling-2-Small、Ling-3.2-air 等），要不要加进 20 个模型里，下次调研再定。
