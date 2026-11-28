# 第 9 轮内容核对：简短回答、零件问题、模型数据（2026-11-26）

我只读没改。下载的文件都放在 `/tmp/r9dl`，用 `python3 -I` 解析，没执行下载来的代码。核对期间 `gists.ts`（07:31 版）和 `parts.ts`（量化题已改成“65,536”）在磁盘上被改过，下面核对的是改过的版本。

# 第 9 轮调研报告

## 一、必须改

**1. `parts.ts` attention-sink 的 question**
- **问题**：只留最近 1020 个 token 的说法不对。表 1 的窗口设置是 0+1024，也就是只留最近 1024 个；4+1020 才是“开头 4 个加最近 1020 个”。“从 5.4 涨到”的 5.4 也没有对应的起点：图 1 里全量注意力在这本书上是 5641。
- **出处**：StreamingLLM（2309.17453）表 1，用 PG19 第一本书（65K token）。
  - 0+1024：5158.07
  - 4+1020：5.40
  - 开头 4 个换成换行符再加 1020 个：5.60
- **改法**：“Llama-2-13B 读一本 65K token 的书，只留最近 1024 个 token，困惑度是 5158；把其中 4 个位置换成全书开头的 4 个 token，困惑度回到 5.40。这 4 个 token 里有什么？”换行符那个 5.60 可以留给正文。

**2. `parts.ts` hyper-connections 的 question，和 gists 里同名的简短回答**
- **问题**：只要求“每行每列加起来等于 1”不够，还要求每个数都不小于 0。反例：[[2,−1],[−1,2]] 每行每列都加起来等于 1，但特征值是 3，连乘会爆。
- **出处**：mHC（2512.24880）§4.1，原文是 “non-negative entries where both the rows and columns sum to 1”，并给出谱范数不超过 1、相乘后仍是这种矩阵两条性质。题里的 27B、4 条流、约 3000 倍（图 3b）都对得上。
- **改法**：
  - 题目改成“…mHC 只要求混合矩阵里的数都不小于 0、每行每列加起来等于 1，为什么就够了？”
  - 简短回答第一句改成“每个数都不小于 0、每行每列加起来等于 1 的矩阵（双随机矩阵）放大信号的倍数不超过 1，相乘以后还是这种矩阵…”

**3. `gists.ts` moe**
- **问题**：“不额外加损失”不对。V3 主要靠偏置，但还保留了一个序列级的平衡损失。
- **出处**：
  - 2412.19437 §2.1.2 “Complementary Sequence-Wise Auxiliary Loss”；§4.2 设 α = 0.0001。
  - V4 推理代码的 Gate 里，偏置只加在 topk 之前，不参与加权。
- **改法**：“DeepSeek-V3 主要靠给每个专家的分数加一个偏置、按实际负载动态调整（偏置只影响挑哪几个，不影响加权）；另外只留一个系数很小（0.0001）的序列级平衡损失，防止单条序列里极端不均。”

**4. `gists.ts` rmsnorm，和对应的 question**
- **问题**：
  - “数值不会越叠越大”不对。Pre-norm 里 RMSNorm 只管子层的输入，残差主干本身不归一化，数值可以随层数增大。
  - “梯度指数级变小或变大”只是没有归一化时的情况。ResNet 论文明说：带 BN、梯度大小正常的普通深网络照样训不好（退化问题），这才是残差要解决的。
  - 题里的“从 2 加到 100”没有出处。
- **出处**：1512.03385 §4.1，原文是 “unlikely to be caused by vanishing gradients… healthy norms with BN”。
  - 图 1：CIFAR-10 上，56 层普通网络的训练误差比 20 层高。
  - 表 2：ImageNet 上 plain-18 的 top-1 误差 27.94%，plain-34 是 28.54%。
- **改法**：
  - 题目改成“ResNet 论文里，不加残差的 56 层网络连训练误差都比 20 层高。层数多了，为什么反而训不好？”
  - 简短回答写成三点：不只是梯度消失；残差让每层只学“在输入上改多少”，什么都不学时信号原样传下去，梯度也能沿主干直接传回；RMSNorm 让子层看到的输入尺度固定，主干本身不归一化。

**5. `parts.ts` ngram-embedding 到 embedding 那条关系的 why**
- **问题**：“放在第二层之后”差了一层。实际是放在第一层之后，也就是第二层的输入处。
- **出处**：
  - V4.1-Flash `inference/model.py` 的 forward 在 `layer(h)` 之前加 Engram，engram_layer_ids = [1, 14]（从 0 数）。
  - Engram 论文 2601.07372 §6.2：放在第 2 层最好，原文是 “one round of attention is already sufficient”。
  - Qwen3.8-Flash-Next 的权重名是 `layers.1.ple.*`。
- **改法**：“…放在第一层之后（第二层的输入处），先有一层注意力带来的上下文。”

**6. `models.ts` deepseek-v4-pro 的 attention.parts 少了 'attention-sink'**
- **问题**：partNotes 里写了 sink，但 parts 没列。结果模型页不显示这张卡片，sink 零件页“哪些模型用了它”也漏掉 V4-Pro（V4.1-Flash 是列了的）。这和 sink→swa 关系里“DeepSeek-V4 都给滑动窗口配了 sink”的说法矛盾。
- **出处**：V4 报告 2606.19348 §2.3.3 “Attention Sink”；0813 版 `inference/model.py` 里的 `self.attn_sink`。
- **改法**：parts 改成 `['csa','hca','swa','mqa','attention-sink']`。

**7. `models.ts` V4-Pro 和 V4.1-Flash 的 rope.theta**
- **问题**：两处都写 10,000，但带压缩的层用的是 compress_rope_theta = 160,000，并且做 YaRN；10,000 只用在只有窗口、不压缩的层。
  - V4-Pro 主干 61 层全部带压缩（4 或 128），所以主干全是 160,000，10,000 只出现在 DSpark 草稿层。
  - V4.1-Flash 第 1、2 层是 10,000，不做 YaRN；第 3–40 层是 160,000。
- **出处**：
  - 两个仓库 `inference/model.py` 的 `Attention.__init__`：有压缩时用 compress_rope_theta 加 YaRN；没有压缩时代码注释写着 “disable YaRN and use base rope_theta in pure sliding-window attention”。
  - config 里 compress_rope_theta = 160000。
  - transformers `deepseek_v4` 的注释也这么写。
- **改法**：
  - V4-Pro 写“160,000（compress_rope_theta；config 的 rope_theta 10,000 只用于 DSpark 草稿层）”。
  - V4.1-Flash 手写一条 `partNotes.rope`，因为自动拼出的“rope_theta …”句子装不下分层说明。它的 yarn 说明加一句“只用在第 3–40 层”。

**8. `models.ts` extras 少了 'vit'：qwen3.8-27b、qwen3.8-flash-next、glm-5.3-flash**
- **出处**：
  - 三个 config 都有 vision_config（depth 分别是 27、27、24）。
  - 两个 Qwen 的 README 写 “Causal Language Model with Vision Encoder”。
  - GLM 的 README 写 “the first natively multimodal model in the GLM-5 series”。
  - 其他四个多模态模型（Gemma、Inkling、V4.1、Kimi）都列了 vit，ViT 零件页“哪些模型用了它”现在少了这三个。
- **改法**：三处 extras 加 'vit'，partNotes 加一句 vit 的来源。

## 二、建议改

**简短回答和 question**
- **yarn**：
  - 题里“不到 1%”是推算出来的，可以把算法写出来。V3 §4.3：两阶段各 1000 步，32K×1920 和 128K×480，合计约 1258 亿 token，是 14.8T 的 0.85%（这个百分比是我算的）。
  - 简短回答漏了温度修正：YaRN 还会把注意力分数整体放大一点（2309.00071 式 15，0.1 ln s + 1；V3 用 s = 40）。
- **mqa 的简短回答**：“省不下缓存”说过头了。Llama 2 附录 A.2.1：8 卡张量并行时，MQA 的 KV 头要复制到每张卡，缓存变得和 GQA-8 一样大，省掉的是“比 GQA 多省的那部分”，不是全部。建议照这个改。
- **mqa 的 question**：表 1 里的 MQA-XXL 是从 MHA 检查点改造后补训 5% 的，可以写成“改成共用并补训 5%”。6.3 倍（1.51→0.24）和掉 0.6 分（47.2→46.6）都对。
- **hca**：V4 报告没解释为什么 CSA 和 HCA 交替排，现在的“全局概览 / 精确查找”是本站自己的理解。建议注明“报告没给理由，一种理解是…”。
- **swiglu**：“论文自己没有给出完整的理论解释”说轻了。原文是 “We offer no explanation… divine benevolence”，等于明说不解释。可以补表 1 的数字：65,536 步时 SwiGLU 1.944，ReLU 1.997。
- **attention**：“一个词和自己永远最像”只在余弦相似度下成立。用点积时，模长更大、方向相近的别的词可以超过自己。
- **quantization**：“通常比想象中小”是评价。换成数字：GPTQ 表 3，OPT-175B 在 WikiText2 上 FP16 是 8.34，GPTQ 4 位是 8.37，直接四舍五入是 10.54。
- **flash-attention**：可以补图 2 的显存读写，40.3 GB 降到 4.4 GB，正好回答“时间省在哪”。题里的 66.6→75.2 GFLOPs（多 12.9%）和 41.7→7.3 ms 都对。
- **hicache**：“就不会让模型停下来等”太绝对。改成“只要搬回来比重新计算快、又能和计算重叠，就划算”。
- **`parts.ts` kv-cache 到 mla 那条关系**：“从几千个数降到 576 个”和模型页的说法对不上。按 V3 的 128 头 MHA 算，是 32,768 降到 576（约 1/57）。

**模型数据（`models.ts`）**
- **Inkling highlight**：“每个 token 用 3.4B”漏了 README §3 的说法：跑 3 遍后，等效激活参数是 5.4B。建议两个数都写，否则和“计算没省”放在一起容易误读。
- **Inkling 的 mtp 说明**：mtp_config 里有 block_size = 8、markov_rank = 256、target_layer_ids = [5, 23, 41, 48]，看起来是一次起草一段的结构，和 DSpark 同类，不是 V3 那种逐个预测。这是我按字段名推断的，写进去要标“据字段名推断”。
- **V4.1 的 mtp 说明**：代码注释原文是 “the MTP head reads the attention input of its target layers, not their output”，所以读的是第 38–40 层的输入，也就是第 37–39 层的输出。V4-Pro 读的才是第 59–61 层的输出。
- **V4.1 的 ngram 说明**：写明 engram_layer_ids = [1, 14] 是从 0 数的，否则读者对着 config 看会以为写错了。
- **V4.1 的 hyper-connections 说明**：“混合方式按 README”可以写具体。代码里仍是 Sinkhorn，混合系数有 (2+4)×4 = 24 个，hc_sinkhorn_iters = 20。
- **Flash-Next 的 hyper-connections 说明**：“没有混合矩阵”是推断。README 只写了逐元素的读门和每条一个标量的写门；权重里有 `input_mix_weight_down/up`（秩 320）。建议标“推断”。
- **Flash-Next 的 attention-sink 说明**：它的 config 里没有 attn_output_gate 字段。门的证据是权重形状：q_proj 是 [12288, 2560]，等于 24 头 × 256 维 × 2。建议改引权重。Qwen3.8-27B 的 q_proj 是 [12288, 5120]，有 config 字段，transformers 里乘的是 sigmoid，那边写的没错。
- **Kimi 的 moe 说明**：“每个专家的输入降到 3584 维”应该是“每个路由专家”（字段名是 routed_expert_hidden_size）。
- **gpt-oss 的 highlight**：“不必把权重全分给窗口里的词”不准确。120b 的权重索引里 36 层全都有 `self_attn.sinks`，全局层也有。

**趋势榜（参考用，不收录）**
- Olala-v1.0-mini-7A1B（第 43，10-30 发布，下载 64,447）是前 100 里唯一的 Mamba 系原创模型：36 层里 29 层 Mamba-3、7 层注意力，README 说只有 7 层存 KV cache。以后要做 SSM 零件页，可以用它或 Nemotron 3 Ultra 当例子。
- NVIDIA Nemotron-Labs-Dory1.0-4B（第 375）是循环层模型，config 里有 recurrent_kv_cache_mode = per_loop，可以给循环层页当“每遍各存一份 KV”的证据。

## 三、已核对无误

**1. 趋势榜：没有要换的，也没有值得新收录的**
- 已收录模型今天的名次：

  | 名次 | 模型 |
  |---|---|
  | 1 | Inkling 2 Mini |
  | 13 | Qwen3.8-27B |
  | 32 | V4.1-Flash-1017（原仓库从上轮的 79 掉到 222，两版 config 逐字节相同） |
  | 69 | Kimi K3.1 Pro |
  | 72 | Qwen3.8-Flash-Next |
  | 175 | GLM-5.3-Flash |
  | 273 | gpt-oss-120b |
  | 276 | V4-Pro |
  | 397 | Qwen3-0.6B |
  | 526 | V3.2 |
  | 591 | Gemma 4 31B（base；-it 版是 312） |

- DeepSeek-V3 仍不在前 1000，和上轮一样是有意保留。
- 两句榜单说法今天仍成立：Inkling 趋势第 1；Qwen3.8-27B 是图文模型里点赞最多的（21,802）。
- 新进前 40 的 Raon-1-mini（第 28）结构是 18 层 KDA 类线性注意力、7 层不带 RoPE 的 MLA、4 条残差流、128 选 6 的 MoE，和 GLM-5.3-Flash 重复，不收录。
- 其余新面孔：
  - 只是滑窗 + 全局，和 Gemma 重复：Ripple-65B、Spark-X2.6、Muse-Glimmer-30B。
  - Qwen3.5 架构的衍生版：OCRia-1、clef、DaisyRose、Apex、Phai。
  - MemT 是 Nemotron-3-Ultra 的微调版。
  - Sulphur-3 没有 config。

**2. question 里的数字都对上了出处**
- yarn：14.8T、4K、128K（V3 §4.1、§4.3）。
- mqa：GQA 论文表 1。
- gqa：64 头配 8 组，1/8。
- mla：512 + 64 = 576。
- dsa：2048。
- csa：1M ÷ 4 约 26.2 万条，1024 条是 0.39%。
- hca：128 和 4。
- gated-deltanet：128×128（Qwen3.8 线性层每头 128 维）。
- kda：Kimi 有 mla_use_nope 且索引器 index_rope_dim = 0；GLM 的 qk_rope_head_dim = 0，transformers 的 glm5_next 代码里没有旋转。
- swiglu：3072 → 2048。
- moe：671B / 37B。
- ngram：两张表 384,006,168 + 384,016,682 行，每行 256 维，约 196.6B；每个 token 读 48 行 = 2 层 × 3 种 n-gram × 8 头。
- sampling：Qwen3 模型卡原文 “DO NOT use greedy decoding… endless repetitions”。
- mtp：V3 §2.2。
- flash-attention：论文图 2。
- paged-attention：20.4%–38.2%（图 2，三种 Orca 设置）。
- expert-parallel：V3 §3.4.2，40 节点 320 卡、每卡一个专家、每个 token 选 9 个。
- quantization：2¹⁶ 和 2⁴。

**3. 其余简短回答没发现问题**
tokenizer、embedding、vit、rope、nope、attention-scaling、mha、gqa、mla、swa、dsa、csa、gated-deltanet、kda、ngram-embedding、qk-norm、sampling、mtp、kv-cache、paged-attention、radix-attention、speculative-decoding、continuous-batching、expert-parallel。其中 qk-norm→mla 关系引的 Kimi K2 论文（“QK-Norm is not applicable to MLA”）也核对过。

**4. 12 个模型的 highlight 和 partNotes，除上面列的以外都和 config 一致**
- **Qwen3-0.6B**：Embedding 1.556 亿，占总量 5.96 亿的 26%，tie_word_embeddings 为 true。
- **V3 / V3.2**：128K 的 KV 是 8.58 GiB，约 1/57；V3.2 的 topk 2048、索引 key 128 维。
- **V4-Pro**：30 层 CSA 加 31 层 HCA，后 3 项属于 MTP；hash 路由 3 层；DSpark 读 [58, 59, 60]（从 0 数）；QK 归一化后除以 √512；输出反向旋转；27% 和 10% 出自报告摘要。
- **V4.1**：40 层的分布、Full / Reindex / Reuse 的层号、890 字节、预填充 8B / 解码 16B。代码里没有对每个 query 头做归一化，所以 extras 不列 qk-norm 是对的。
- **gpt-oss**：18 层滑窗 / 18 层全局交替，150,000，YaRN 把 4K 拉长 32 倍。
- **Gemma 4**：第 5 层的权重里确实没有 v_proj；V 的归一化不带缩放；只有 K 转 RoPE；全局层转 1/4 维。
- **Inkling**：第 6、12、18、24 层是全局层；每层都有 gate_attn 和 attn_sink_proj；README 写 48 次层计算。
- **Qwen3.8-27B / Flash-Next**：48 + 16 层、36 + 12 层；mrope_section [11, 11, 10]；n-gram 表在第 2 层（权重名 layers.1）；QSA 每 4 个 token 一块，预算 2048。
- **GLM-5.3-Flash**：34 层 KDA + 11 层 DSA，前 3 层稠密；索引器每 4 个 token 一组打分，共挑 2048 个。
- **Kimi K3.1 Pro**：69 层 KDA + 24 层 DSA，896 选 16 加 2 个共享，3584，不带 MTP，2.8T / 104B。