# 12 个模型的 KV cache 算法（2026-11-26 核对）

我已核对完 12 个模型，没有改仓库里的文件。新下载的文件都放在 `/tmp/llmu-kv-dl/`，算数脚本是 `/tmp/llmu-kv-scripts/kv.py`。下面的数字都按 BF16（每个数 2 字节）、一条序列、T = 131072、1 GiB = 2^30 字节计算。

## 先说结论

1. **DeepSeek-V3 的 8.58 GiB 对得上。** 61 层 × 576 × 131072 × 2 字节 = 8.578 GiB。
2. **V4.1-Flash 的“每 token 全局 KV 890 字节”能精确对上**，见第 3 节。
3. **Inkling 2 Mini 循环的三遍各存一份 KV。** 依据有两处：Hugging Face transformers 的 `modeling_inkling2_loop.py` 给每一遍复制一份循环层的 cache；Hugging Face 博客写 “each visit keeps its own KV and short-convolution state”。官方 README 没有写这一点。
4. **Gemma 4 的 K=V 有出入。** README 说全局层 “unified Keys and Values” 是为了省显存，但 HF transformers 和 vLLM 目前都存 K、V 两份：两者共用投影，K 还要过 k_norm 和 RoPE，V 只过 v_norm，所以存下来的 K、V 不一样。
5. **models.ts 文案有两处漏算。** Kimi 写“每层 576 个数”、GLM 写“每层只缓存 512 个数”，都没算 DSA 索引器每 token 还要存的 128 维 key。V3.2 页面算了这一份，口径不一致。
6. **Qwen3-0.6B 支持的最大长度只有 32768**（`max_position_embeddings` = 32768，README 也写 32,768）。滑块默认 128K 时必须提示超出。

## 1. 总表（128K）

| 模型 | 增长部分（每 token 个数） | 增长 GiB | 固定部分 GiB | 合计 GiB | MHA 对照 GiB | 合计是对照的几分之一 |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 57,344 | 14.00 | 0 | **14.00** | 28 | 1/2 |
| DeepSeek-V3 | 35,136 | 8.58 | 0 | **8.58** | 488（另一口径 610） | 1/57（1/71） |
| DeepSeek-V3.2 | 42,944 | 10.48 | 0 | **10.48** | 488（610） | 1/47（1/58） |
| DeepSeek-V4-Pro | 约 4,924（折算） | 1.202 | 0.0074 | **1.21** | 1952 | 1/1614 |
| DeepSeek-V4.1-Flash | 1,600（折算） | 0.391 | 0.0049 | **0.40** | 640 | 1/1618 |
| gpt-oss-120b | 18,432 | 4.50 | 0.0044 | **4.50** | 72 | 1/16 |
| Gemma 4 31B | 20,480（存一份）或 40,960（存两份） | 5.00 / 10.00 | 0.781 | **5.78 / 10.78** | 280 | 1/48 或 1/26 |
| Inkling 2 Mini | 16,384 | 4.00 | 0.158 | **4.16** | 72（按 48 次访问） | 1/17 |
| Qwen3.8-27B | 32,768 | 8.00 | 0.074（状态按 fp32 是 0.144） | **8.07** | 192 | 1/24 |
| Qwen3.8-Flash-Next | 13,824 | 3.375 | 0.056（fp32 是 0.108） | **3.43** | 144 | 1/42 |
| GLM-5.3-Flash | 7,040 | 1.72 | 0.073（fp32 是 0.139） | **1.79**（可能在 1.45 到 2.14 之间） | 360 | 1/201 |
| Kimi K3.1 Pro | 16,896 | 4.125 | 0.221（fp32 是 0.423） | **4.35** | 558（697.5） | 1/128（1/160） |

**滑块用的公式。** T 是长度；W 是窗口，取 config 的 `sliding_window`（Inkling 是 `sliding_window_size`）：

| 模型 | 总个数（T 个 token） |
|---|---|
| Qwen3-0.6B | 28·2048·T |
| V3 | 61·576·T |
| V3.2 | 61·704·T |
| V4-Pro | 30·640·⌊T/4⌋ + 31·512·⌊T/128⌋ + 61·512·min(T,128) |
| V4.1-Flash | 3·640·⌊T/2⌋ + 640·T + 40·512·min(T,128) |
| gpt-oss | 18·1024·T + 18·1024·min(T,128) |
| Gemma 4 | 10·2048·T（存两份时 ×2）+ 50·8192·min(T,1024) |
| Inkling | 8·2048·T + 40·2048·min(T,1024) + 1,277,952 |
| Qwen3.8-27B | 16·2048·T + 48·(786,432 + 40,960) |
| Flash-Next | 12·1152·T + 36·(786,432 + 40,960) + 92,160 |
| GLM | 11·640·T + 34·(1,048,576 + 98,304) |
| Kimi | 24·704·T + 69·(1,572,864 + 147,456) |

## 2. 逐模型明细

层类型的名字和层数与 layer-patterns.json 一致，每一项我都复算过。

| 模型 | 层类型 × 层数 | 每层每 token 存什么（来源字段） | 不随长度增长的部分 |
|---|---|---|---|
| Qwen3-0.6B | gqa × 28 | K 8×128 = 1024，V 1024，共 2048（`num_key_value_heads` 8，`head_dim` 128） | 无 |
| V3 | mla × 61 | c_KV 512（`kv_lora_rank`）+ RoPE 的 k 64（`qk_rope_head_dim`），共 576 | 无 |
| V3.2 | dsa × 61 | 576 + 索引器 key 128（`index_head_dim`），共 704。V3.2 和 V3.2-Exp 的 config 完全相同。官方 `inference/model.py` 把索引器 key 存成 FP8 加一个 fp32 scale（每层每 token 132 字节），按这个算 128K 是 **9.56 GiB** | 无 |
| V4-Pro | csa × 30，hca × 31 | 见第 3 节 | 每层 128 个 token 的窗口，每个 512 维：61×128×512，共 7.6 MiB。压缩器攒半组用的缓冲：代码里是 fp32，共 17.8 MiB |
| V4.1-Flash | swa × 2，csa2-full × 4，csa2-reindex × 4，csa2-reuse × 30 | 见第 3 节 | 40 层各一个 128 窗口：40×128×512，共 5 MiB。压缩器缓冲 24 KiB |
| gpt-oss | gqa × 18，swa × 18 | K 8×64 = 512，V 512，共 1024（`num_key_value_heads` 8，`head_dim` 64） | 滑动窗口层最多存 128 个 token（`sliding_window`）：18×1024×128，共 4.5 MiB。sink 是每层的参数 `self_attn.sinks`（每头一个数），只加在 softmax 的分母里，不占缓存 |
| Gemma 4 | swa × 50，gqa × 10 | 滑动窗口层：K、V 各 16×256 = 4096，共 8192（`num_key_value_heads` 16，`head_dim` 256）。全局层：4 头 × 512 = 2048（`num_global_key_value_heads` 4，`global_head_dim` 512），`attention_k_eq_v` = true，权重里全局层没有 v_proj（第 5 层 k_proj 是 [2048, 5376]）。按 README 存一份是 2048，按 HF/vLLM 实现存两份是 4096 | 窗口最多 1024 个 token：50×8192×1024，共 800 MiB。`num_kv_shared_layers` = 0，层之间不共用 KV |
| Inkling | swa × 20，gqa × 4（物理层）。按访问次数算：全局 8 次，滑动窗口 40 次 | K、V 各 8×128，共 2048（`num_key_value_heads` 8，`head_dim` 128；`swa_*` 字段相同）。全局层 5、23 各访问 1 次，11、17 各访问 3 次（`loop_config` 的 `core_start` 6、`core_end` 18、`num_passes` 3），共 8 次。不考虑循环会错算成 2 GiB | 窗口 1024（`sliding_window_size`）：40×2048×1024，共 160 MiB。短卷积状态：每次访问有 k、v 卷积（各 1024 维）和 attn、mlp 卷积（各 2304 维），每个都存 4 列（`sconv_kernel_size` 4），共 26,624 个数，48 次合计 1,277,952 个（约 2.4 到 4.9 MiB）。相对位置偏置和 sink 都由 query 当场算出，不进缓存 |
| Qwen3.8-27B | gqa × 16，gated-deltanet × 48 | K、V 各 4×256，共 2048（`num_key_value_heads` 4，`head_dim` 256）。输出门（`attn_output_gate`）不进缓存 | 状态：每层 `linear_num_value_heads` 48 × `linear_key_head_dim` 128 × `linear_value_head_dim` 128 = 786,432。状态个数由 **value 头数**决定：代码把 16 个 key 头重复成 48 份，每个 value 头一个 128×128 矩阵。卷积：通道数 2×16×128 + 48×128 = 10240，乘 `linear_conv_kernel_dim` 4，共 40,960。config 的 `mamba_ssm_dtype` 是 float32，状态按 fp32 是 144 MiB，按 BF16 是 72 MiB |
| Flash-Next | qsa × 12，gated-deltanet × 36 | K、V 各 2×256 = 512（权重 k_proj、v_proj 都是 [512, 2560]），加索引器 key 1×128（`indexer_kv_heads` 1，`indexer_head_dim` 128），共 1152 | 线性注意力层和 27B 相同（每层 786,432 + 40,960）。n-gram 层（`ple_layer_ids` [2]）多存卷积状态 9 列 × 10240 = 92,160 个数 |
| GLM | dsa × 11，kda × 34 | MLA 512（`kv_lora_rank`；`qk_rope_head_dim` 0；权重 kv_a_proj_with_mqa 是 [512, 4096]），加索引器 key 128，共 640。`indexer_types` 全是 full，每个 DSA 层都有自己的索引器 | KDA 状态：`linear_attn_config.num_heads` 64 × 128 × 128 = 1,048,576（q、k、v 头数相同，没有 key 头、value 头之分）。卷积：3×64×128×4 = 98,304。代码把状态转成 fp32 存 |
| Kimi | dsa × 24（1 起数的第 92、93 层都是 DSA），kda × 69 | MLA 576（权重 kv_a_proj_with_mqa 是 [576, 7168]；`mla_use_nope` 表示那 64 维不旋转，但仍要存），加索引器 key 128（`dsa_config.index_head_dim`；权重 indexer.wk 是 [128, 7168]），共 704 | KDA 状态 96×128×128 = 1,572,864（`num_heads` 96，`head_dim` 128）。卷积 3×12288×4 = 147,456 |

## 3. 压缩类模型

**V4-Pro**（字段：`compress_ratios` 前 61 项，`head_dim` 512，`index_head_dim` 128，`sliding_window` 128）：

- **CSA 层（压缩比 4）：** 每层存 ⌊T/4⌋ 条压缩条目，每条 512 维。K 和 V 是同一条，RoPE 的 64 维包在这 512 维里面，不另加。索引器另存 ⌊T/4⌋ 条，每条 128 维。
- **HCA 层（压缩比 128）：** 每层存 ⌊T/128⌋ 条，每条 512 维，没有索引器。
- **窗口：** 每层都有，存最近 min(T,128) 个 token，每个 512 维。依据是推理代码 `kv_cache_size = window_size + max_seq_len // ratio`。
- **128K 时：** CSA 是 32768 条 × 640 × 30 层，HCA 是 1024 条 × 512 × 31 层，合计 1.202 GiB。

**V4.1-Flash**（字段：`kv_source_layer_ids` [2,8,14,20]，`index_source_layer_ids` 多出 [24,28,32,36]，`compress_ratios`，`sliding_window` 128）：

- **只有 4 个 Full 层存全局 KV。** 第 2、8、14 层压缩比 2，每层 ⌊T/2⌋ 条 × (512 + 128)。第 20 层压缩比 1，每层 T 条 × (512 + 128)。第 20 层是解码器的第一层，所以解码器的 KV 来自编码器最后的输出，和 README 写的 CED 结构一致。
- **Reindex 层：** 用自己的权重挑选，读别层的索引 key，自己不存 key。
- **Reuse 层并不是什么都不存。** 它们的压缩 KV、索引 key、挑选结果都是借的，但每层仍有自己的 128 窗口（代码里每个 Attention 都注册了 `window_kv_cache`）。
- **890 字节的算法：** 主 KV 用 FP4（README 写 E2M1，每 16 个通道一个 E4M3 scale），每条 512/2 + 512/16 = 288 字节。索引 key 也是 FP4（代码 `fp4_act_quant(k, 32)`，scale 用 E8M0），每条 128/2 + 128/32 = 68 字节。每条合计 356 字节。每 token 是 3 层 × 356/2 + 1 层 × 356 = **890 字节**，和 README 完全一致。
- **对上这个数还说明两件事。** 第一，890 字节不含窗口，和 README 说的 “SWA Bounded Replay” 不把窗口持久化相符。第二，索引 key 确实是 FP4；如果按 FP8 算，每 token 是 1050 字节，对不上。
- 按 FP4 算，128K 的全局部分是 0.109 GiB；按 BF16 是 0.391 GiB。

## 4. 其他特殊情况

- **Qwen3.8-Flash-Next 的 QSA 层：** 每层存 K、V（每 token 1024 个数）和每个 token 原始的索引 key（128 个数）。HF 的 `Qwen4ExpTextQSAIndexer` 每一步重新计算块分数：每 4 个 token（`indexer_compress_ratio`）的 key 取平均、做归一化、加 RoPE，再选 512 块，也就是 2048 个 token（`indexer_budget`）。块分数和挑选结果都不存。
- **各模型的 sink 和门都不占缓存：** gpt-oss 的 sinks、V4 和 V4.1 的 `attn_sink`、Inkling 的 `sink_proj`，以及各模型的输出门。
- **MTP、DSpark 草稿层都没算进去。** 投机解码时它们会多存少量 KV。

## 5. MHA 对照用的维度

对照组按“同样层数、同样 query 头数、每头各存 K 和 V、每层看全部前文”算。

| 模型 | 用的维度 |
|---|---|
| Qwen3-0.6B、gpt-oss、Qwen3.8 两个 | `num_attention_heads` × `head_dim` × 2 |
| Gemma 4 | 滑动窗口层每头 256 维，全局层每头 512 维 |
| Inkling | 按 48 次访问算是 72 GiB；只按 24 个物理层算是 36 GiB |
| V4-Pro、V4.1 | 每头 512 维（`head_dim`）。这 512 维本来是 MQA 里共用的那一条，按它算出的对照（1952 GiB 和 640 GiB）偏大，页面上要加说明 |
| V3、V3.2、Kimi（MLA 类） | 见下 |

**关于 MLA 的对照口径，你给的说法和论文原表不一致。** DeepSeek-V2 论文表 1 的 MHA 公式是 2·n_h·d_h·l，d_h = 128，K 和 V 都用 128 维，不加 RoPE 那 64 维。按这个算，V3 的对照是 488 GiB，1/57 就是这么来的，和站上现有文案一致。你说的口径（K 用 qk_nope + qk_rope = 192 维，V 用 v_head_dim = 128 维）算出来 V3 是 610 GiB、Kimi 是 697.5 GiB。我建议用论文原表的口径，括号里注明另一种口径。GLM 的 `qk_rope_head_dim` 是 0，两种口径结果一样：64 头 × (256 + 256)，合计 360 GiB。

## 6. 最大上下文（滑块超过时要提示）

| 模型 | config 里的值 | README 里的说法 |
|---|---|---|
| Qwen3-0.6B | `max_position_embeddings` 32768，`rope_scaling` 为 null | 32,768。**128K 超出** |
| V3 | 163840（YaRN：factor 40 × 4096） | 128K |
| V3.2 | 163840 | 没写 |
| V4-Pro | 1,048,576（YaRN：16 × 65536） | 1M |
| V4.1-Flash | 1,048,576 | 1M（`context_window`） |
| gpt-oss | 131072（YaRN：32 × 4096） | 128K 正好是上限 |
| Gemma 4 | 262144 | 256K |
| Inkling | text_config 里没有 `max_position_embeddings`，只有 `model_max_length` 1,048,576 | 最多 1M |
| Qwen3.8-27B、Flash-Next | 262144 | 原生 262,144，可扩展到 1,000,000，但 config 里没有对应的 rope_scaling |
| GLM | 1,048,576 | 评测用过 1M |
| Kimi | 1,048,576 | 1048576 |

## 7. 推断和不确定的数字，以及页面上怎么注

1. **精度。** 全部按 BF16 算。V4-Pro、V4.1 的官方推理代码是在 BF16 缓冲里模拟量化；实际部署时 V4-Pro 用 FP8 主 KV 加 FP4 索引，V4.1 用 FP4（890 字节）。建议注：“按每个数 2 字节算；官方部署用 FP8/FP4，实际更小。”V4.1 可以并列显示 890 字节的口径。
2. **Gemma 4 存一份还是两份，有出入。** 建议默认显示存一份（5.78 GiB），并注：“README 说 K、V 合一以省显存；Hugging Face 和 vLLM 目前仍各存一份，实际约 10.8 GiB。”
3. **GLM 的索引器（推断）。** HF 实现每 token 存 key 128 + 门控分数 128 + 有效标记 1，共 257 个数；如果只存每 4 个 token 压成的一条 key，约 32 个数。建议统一按 128（和 V3.2、Kimi 同一口径），并注“索引器缓存的具体格式随实现不同”。总量可能在 1.45 到 2.14 GiB 之间。
4. **Kimi K3.1（推断）。** 仓库里没有模型代码，DSA 层存什么是从 config 和权重形状推出来的，按 V3.2 类推。要标“据 config 和权重推断”。仓库里能找到的 Kimi Linear 参考代码（`kimil.py`）缓存的是展开后的每头 K、V，不是压缩向量，不能拿来当依据。
5. **Flash-Next。** 依据是 transformers 主分支的 `modeling_qwen4_exp.py`，不是模型仓库自带的代码。块分数在 HF 实现里每步重算；别的推理引擎可能会缓存压缩后的块 key（约每 token 32 个数）。
6. **Inkling 每遍各存一份。** 依据是 HF 代码和 HF 博客，官方 README 没写，页面上要注明来源。
7. **实现细节带来的小差异（可以忽略）：**
   - 滑动窗口在 HF 里存 W−1 个 token，本站按 W 算。
   - 卷积状态有的实现存 kernel 列，有的存 kernel−1 列。
   - 线性注意力的状态，Qwen 的 config 写 fp32，GLM 代码也转成 fp32 存，Kimi 没写。建议固定部分按 fp32 显示，并注“状态按 config 的 float32 算”。
8. **models.ts 文案建议修改：**
   - Kimi：“每层 576 个数”改为“576 + 索引器 key 128”。
   - GLM：“只缓存 512 个数”改为“512 + 索引器 key 128”。
   - Qwen3-0.6B：页面上加最大长度 32K 的提示。
## 8. 新增 8 个模型（2026-11-26 补充）

依据是 2026-11-26 下载的 config.json（本地副本，没有核对推理代码）。口径同前：一条序列、K/V 按 BF16、状态按 config 写明的 float32、T = 131072、1 GiB = 2^30 字节；不算 MTP、DSpark、DFly2 草稿层。

| 模型 | 层类型 × 层数 | 每层每 token 存什么（来源字段） | 增长部分（每 token 个数） | 固定部分 | 128K 合计 GiB | MHA 对照 GiB |
|---|---|---|---|---|---|---|
| Mistral Large 4 | dsa × 72 | MLA 512（`kv_lora_rank`）+ 64（`qk_rope_head_dim`）。`kv_source_layers`：63 层自己存，第 40、44……72 层（9 层）借第 36 层的。索引 key 128（`index_head_dim`），只算 `indexer_types` = full 的 44 层 | 63·576 + 44·128 = 41,920 | 无 | **10.23** | 288（72 × 64 × 128 × 2） |
| Nemotron 3 Ultra | mamba × 48，gqa × 12（另有 48 个只有 MoE 的块） | 注意力层 2 组（`num_key_value_heads`）× 128（`head_dim`）× 2 = 512 | 12·512 = 6,144 | Mamba-2 状态 48 × 256（`mamba_num_heads`）× 64（`mamba_head_dim`）× 128（`ssm_state_size`），float32（`mamba_ssm_cache_dtype`）= 384 MiB；卷积 48 × 18,432 × 4（`conv_kernel`）BF16 = 6.75 MiB | **1.88** | 240（60 块 × 64 × 128 × 2） |
| MiniMax-M3.1-Flash | block-sparse × 60 | K、V 4 组 × 128 × 2 = 1024；索引 key 4（`sparse_num_index_heads`）× 128（`sparse_index_dim`）= 512 | 60·1536 = 92,160 | 无 | **22.5**（不算索引 key 是 15.0） | 240 |
| MiMo-V2.6-Pro | swa × 60，gqa × 10 | 8 组 × (K 192 `head_dim` + V 128 `v_head_dim`) = 2560 | 10·2560 = 25,600 | 窗口 60 × 128（`sliding_window`）× 2560 = 37.5 MiB | **6.29** | 700（70 × 128 × 320） |
| GLM-5.3 | dsa × 78 | MLA 576；索引 key 128，只算 21 个 full 层 | 78·576 + 21·128 = 47,616 | 无 | **11.63** | 624（78 × 64 × 512） |
| Step-5-Preview | swa × 69，sparse-gqa × 23 | 4 组（`num_attention_groups`）× 192（`head_dim`）× 2 = 1536 | 23·1536 = 35,328 | 窗口 69 × 512 × 1536 = 103.5 MiB | **8.73** | 552（92 × 64 × 192 × 2） |
| Hy4 | dsa × 78 | 同 GLM-5.3 | 47,616 | 无 | **11.63** | 624 |
| ERNIE 5.5 Flash Preview | hca × 37，dsa × 6（推定） | HCA：每 128 token 1 条 × 512（`head_dim`）；-2 层：512 + 64 + 128 = 704 | 6·704 + 37·512/128 = 4,372（折算） | 窗口 43 × 128 × 512 = 5.4 MiB；压缩器缓冲按 V4 类推 37 × 2 × 128 × 512 float32 = 18.5 MiB | **1.09** | 688（43 × 64 × 512 × 2） |

**滑块公式：**

| 模型 | 总个数（T 个 token） |
|---|---|
| Mistral Large 4 | (63·576 + 44·128)·T |
| Nemotron 3 Ultra | 12·512·T + 48·2,097,152（fp32）+ 48·73,728 |
| MiniMax-M3.1-Flash | 60·1536·T |
| MiMo-V2.6-Pro | 10·2560·T + 60·2560·min(T,128) |
| GLM-5.3、Hy4 | (78·576 + 21·128)·T |
| Step-5-Preview | 23·1536·T + 69·1536·min(T,512) |
| ERNIE 5.5 | 37·512·⌊T/128⌋ + 6·704·T + 43·512·min(T,128) + 37·131,072（fp32） |

**推定、没核实的：**

1. **shared 索引层不存 key（Mistral、GLM-5.3、Hy4）。** 按 `indexer_types` 的名字推定：shared 层用别层挑好的位置，不另算索引。如果每层都存，Mistral 多 28·128，GLM 和 Hy4 多 57·128 个数/token，128K 时各多约 0.88 / 1.78 GiB。
2. **Mistral 借 KV 的 9 层不另存。** 依据是 `kv_source_layers` 指向第 36 层（从 0 数是 35）。
3. **Nemotron 的卷积通道数** 按 Mamba-2 常见实现算：`mamba_num_heads` × `mamba_head_dim` + 2 × `n_groups` × `ssm_state_size` = 18,432。config 没直接写。
4. **MiniMax 的索引 key** 是每 token 存还是每块存，config 没写。按每 token 存是 22.5 GiB，不算是 15.0 GiB。
5. **Step-5 全局层的压缩稀疏** 要不要另存压缩后的 key（`proxy_dim` 256、`region_block_size` 8），config 没写清，这里没算。
6. **Hy4 的 `num_key_value_heads` = 8** 在 MLA 里的含义没核实，按普通 MLA 每层一条 576 维算。
7. **ERNIE 的 -2 层**：按 `hybrid_mla_attention` = mqa_dsa 推定为 MLA + DSA；每层都有 128 窗口、压缩器缓冲都是按 DeepSeek V4 类推。
8. **最大长度**：Nemotron 3 Ultra 是 262,144（`max_position_embeddings`），其余 7 个都是 1,048,576。
