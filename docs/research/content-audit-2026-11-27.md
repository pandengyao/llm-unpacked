已按要求先读 `AGENTS.md`、`docs/WRITING.md`，并审查指定文件；`models.ts` 为重点抽查。**全程未修改、新建或删除文件，未运行 npm 或 git。插图结论来自绘图源码，不代表已经做过浏览器渲染验证。**

以下共 **28 条**，其中组件增删与重组建议 **8 条**。文件位置均相对于仓库根目录；数学反例与源码计算复核会明确注明，不冒充论文实测。

## 一、必须改（事实错误）

### 1. 把均匀分布的敏感度写成了下界

- **位置：** `src/content/topics/zh/attention-scaling.mdx:32`
- **原文：**“第二个读数不会低于 44% 左右（8 个词完全平分时是 43.75%）。”
- **问题：**组件定义的读数是
  \[
  S=\frac{\max_i p_i(1-p_i)}{0.25}.
  \]
  \(43.75\%\) 只是八个词均匀分配时的值，不是下界；接近 one-hot 时，该值可以趋近零。**按当前组件随机数与计算公式复核**，`draw=41`、\(d=1\)、选择“除以 d”时，最大权重约 \(90.44\%\)，读数约 **\(34.60\%\)**，实际可违反正文。
- **建议改成：**“八个词完全平分时，这个读数是 43.75%；这是均匀分布时的取值，不是下界。在这里的初始化假设下，维度较大时，除以 \(d\) 通常使权重更接近平均。”
- **依据：**`src/components/widgets/SoftmaxScaling.svelte:32–44,61–78`；上述边界由 softmax 导数直接得到。softmax 与缩放定义见 **《Attention Is All You Need》，arXiv:1706.03762，§3.2.1**。([arxiv.org](https://arxiv.org/pdf/1706.03762))

### 2. “必须把 q、k 学大才能挑词”不是必要条件

- **位置：** `src/content/topics/zh/attention-scaling.mdx:4`
- **原文：**“模型得自己把 q、k 学大才能挑词。”
- **问题：**范数不变，改变方向和相关性也能产生选择性。例如固定
  \[
  \lVert q\rVert=\lVert k_j\rVert=\sqrt d,
  \qquad \frac{q^\top k_j}{d}=\cos\theta_j.
  \]
  一个 key 同向、其余七个反向时，最高权重为
  \[
  \frac{e^2}{e^2+7}\approx51.35\%,
  \]
  不需要增大范数。这是**数学构造**，不是模型实测。
- **建议改成：**“除以 \(d\) 时，在上述初始化假设下分数方差为 \(1/d\)，开局更接近均匀。训练可以通过改变方向、相关性或尺度学出选择性，不一定要增大向量范数。”
- **依据：**点积定义及 **《Attention Is All You Need》，arXiv:1706.03762，§3.2.1、脚注 4**；也与本页第 52 行已经提到的“训练后相关性改变”一致。([arxiv.org](https://arxiv.org/pdf/1706.03762))

### 3. DeepSeek-V4 的不同型号与起始层例外被抹平了

- **位置：** `src/data/parts.ts:81,86`；`src/data/models.ts:131`
- **原文：**“CSA 只挑其中 1024 条”“DeepSeek-V4 一半的层用 CSA，一半用 HCA，交替排列。”
- **问题：**这些不能作为整个 V4 系列的统一配置：报告中 **V4-Pro 的 CSA 预算是 1024，V4-Flash 是 512**；Pro 前两层都是 HCA，Flash 前两层是纯滑动窗口，之后才交替。
- **建议改成：**
  - CSA 卡片注明“**以 DeepSeek-V4-Pro 为例**，最多挑 1024 条”。
  - HCA 关系改为“V4-Pro 前两层用 HCA，之后 CSA/HCA 交替；V4-Flash 前两层只有滑动窗口，之后再交替”。
  - Pro 的模型说明可精确写“30 层 CSA、31 层 HCA”，不要让文字与层条带存在例外不明的冲突。
- **依据：****《DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence》，arXiv:2606.19348，§4.2.1 Model Setups**。([arxiv.org](https://arxiv.org/html/2606.19348v1))

### 4. ERNIE 5.5 Flash Preview 的训练上下文不是“原生 64K”

- **位置：** `src/data/models.ts:472`，`partNotes.yarn`
- **原文：**“原生 64K，用 YaRN 拉长 16 倍到 1M。”
- **问题：**官方模型卡明确写中期训练把训练上下文从 **128K 扩到 1M**。YaRN 配置里的参考长度或缩放倍数，不能直接解释为原始训练上下文。
- **建议改成：**“官方模型卡说明：基础模型的训练上下文最高为 128K，Preview 在中期训练中扩展到 1M。YaRN 的配置参考长度另行标注，不等同于预训练上下文。”
- **依据：****百度官方《ERNIE-5.5-Flash-Preview》模型卡，Introduction**；Base 模型卡也明确写训练上下文最高 128K。这里应引用作者模型卡，而不是借用 YaRN 论文证明该型号的训练设置。([huggingface.co](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview))

### 5. MoE 专家不必是 SwiGLU，MoE 也不是 SwiGLU 的演化版本

- **位置：** `src/data/parts.ts:99`
- **原文：**`type: 'evolves_from'`；“每个专家本身就是一个 SwiGLU FFN。”
- **问题：**MoE 规定的是专家选择与组合方式，不规定专家必须使用 SwiGLU。仓库自己的 `models.ts:320` 就写了 Nemotron 专家激活为 `relu2`。把两者写成演化关系，也会混淆“路由结构”和“专家内部的激活结构”。
- **建议改成：**“每个专家通常是一套 FFN；在 DeepSeek-V3 等模型中使用 SwiGLU，也可以采用其他激活结构。”关系改为 `pairs_with`，而不是 `evolves_from`。
- **依据：****《Switch Transformers》，arXiv:2101.03961，§2；《Mixtral of Experts》，arXiv:2401.04088，§2**，均将专家网络与路由机制分别定义。([arxiv.org](https://arxiv.org/html/2101.03961))

## 二、应该改（术语、说得太绝对）

### 6. AWQ 的误差缩小结论漏了量化步长变化的条件

- **位置：** `src/data/essence.ts:49`
- **原文：**“放大后这些权重的相对误差约缩小到 1/s，而量化步长基本不变。”
- **问题：**这把论文中的条件性近似写成了通用机制。缩放可能改变组内最大值，从而改变步长；论文分析的误差比在相应近似下是
  \[
  \frac{\Delta'}{s\Delta},
  \]
  只有 \(\Delta'\approx\Delta\) 时才约为 \(1/s\)。过度放大还会恶化其他通道。
- **建议改成：**“在量化组的步长变化不大时，放大重要通道并对激活做逆缩放，可以降低这些通道对输出的量化误差；缩放也可能增大量化步长，因此需要在校准数据上搜索折中。”
- **依据：****AWQ，arXiv:2306.00978，§3.2，式（2）–（3）、表 2**。表 2 实际列出了步长变化，以及继续增大缩放后困惑度反而变差的情况。([arxiv.org](https://arxiv.org/html/2306.00978))

### 7. 多头的动机与缓存代价需要写清“固定什么”

- **位置：** `src/data/parts.ts:45,57`；`src/data/essence.ts:23`
- **原文：**“一个头只能找一种关系”“头多了，KV cache 也跟着变多”“总计算量和单头差不多。”
- **问题：**单头不是只能表达一种语义关系，而是每个 query 只产生一套权重分配。另外，缓存量取决于 \(h d_h\)，不是只取决于头数：
  \[
  M_{\mathrm{KV}}=2BLT\,h d_h\,b.
  \]
  若总宽度 \(h d_h\) 固定，增加头数、同比减小每头宽度，并不会自动增加 KV 元素数；若每头宽度固定，才会增加。
- **建议改成：**“多个头允许同一位置同时使用不同的投影和注意力权重分配。在总投影宽度固定时，主要矩阵乘计算量与单个宽头接近；在每头宽度固定时，增加 KV 头会增大缓存。”
- **依据：****《Attention Is All You Need》，arXiv:1706.03762，§3.2.2**；缓存公式为按张量形状直接推导。([arxiv.org](https://arxiv.org/pdf/1706.03762))

### 8. NoPE 的“能表示位置”不等于“遮罩自动数出前文长度”

- **位置：** `src/data/essence.ts:19`；`src/data/gists.ts:11`
- **原文：**“因果遮罩让第 n 个词只看得到 n 个词，这个数本身就能被推出来。”
- **问题：**softmax 做的是归一化加权平均，不直接输出元素个数。反例：没有特殊起始标记、所有位置的输入向量相同时，标准 NoPE 因果注意力对任意数量的相同 value 求平均，结果仍相同。论文的理论结果是**存在一套参数能够恢复位置**，不是任意输入、任意参数下自动获得位置。
- **建议改成：**“不显式加入位置编码，因果 Transformer 仍可能学出位置信息。因果遮罩打破了双向注意力的对称性；结合起始标记、内容和多层计算，模型可以构造位置表示，但不是遮罩直接提供了位置编号。”
- **依据：****《The Impact of Positional Encoding on Length Generalization in Transformers》，arXiv:2305.19466，§5.1、定理 1、附录 C.1**；其输入明确包含 `<bos>`。([arxiv.org](https://arxiv.org/html/2305.19466v2))

### 9. GQA 稳定性结论漏掉了 uptraining 条件

- **位置：** `src/content/topics/zh/gqa.mdx:96`；`src/data/gists.ts:16`
- **原文：**“MQA 训练不稳……GQA 则是稳的。”
- **问题：**附录 A 区分了三种情况：从头训练的 T5-Large MQA 不稳定；从 MHA 补训练得到的 MQA 更稳定但方差较大；**补训练得到的 GQA** 在作者实验中表现稳定。不是同一从头训练设置下证明了两种结构的普遍稳定性差异。
- **建议改成：**“在该论文的 T5 实验中，从头训练 MQA 出现了不稳定；从 MHA 补训练可缓解，补训练得到的 GQA 则表现稳定。这是该模型和训练设置下的观察。”
- **依据：****《GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints》，arXiv:2305.13245，附录 A Training Stability**。([arxiv.org](https://arxiv.org/html/2305.13245v3))

### 10. `full` 混用了英文全称、中文解释和阅读路线

- **位置：** `src/data/parts.ts` 的 `tokenizer`、`yarn`、`nope`、`swiglu`、`rmsnorm`、`qk-norm`
- **原文：**`BPE Tokenizer`、`长度外推：PI / NTK / YaRN`、`不加位置编码`、`ReLU → GELU → SwiGLU`、`Residual + RMSNorm`。
- **问题：**这些不是同一种字段含义。“ReLU → GELU → SwiGLU”也容易让人误以为它们只是同一种激活函数的连续升级，而忽略 GLU 增加乘法分支。
- **建议改成：**
  - `tokenizer`：若保持泛称“分词”，英文用 **Tokenization**；若专讲 BPE，名称与全称一起限定为 **Byte-Pair Encoding**。
  - `yarn`：**Yet another RoPE extensioN method**；PI/NTK/YaRN 移到简介。
  - `nope`：**No Position Encoding** 或统一使用 **No Positional Encoding**。
  - `swiglu`：**Swish-gated Linear Unit**，另写它是 GLU 变体。
  - `rmsnorm`：**Root Mean Square Layer Normalization**。
  - `qk-norm`：补 **Query-Key Normalization**。
- **依据：****YaRN，arXiv:2309.00071，摘要；《GLU Variants Improve Transformer》，arXiv:2002.05202，§2、式（5）；RMSNorm，arXiv:1910.07467**；BPE 名称见 Sennrich 等的原论文。([arxiv.org](https://arxiv.org/pdf/2309.00071))

### 11. HiCache 不保证搬回来一定比重算快

- **位置：** `src/data/essence.ts:45`
- **原文：**“再用到时从内存搬回来，比重新算一遍这段前缀快。”
- **问题：**速度取决于缓存大小、命中长度、互连带宽、排队及能否预取重叠。`gists.ts:37` 已经写得更准确，反而是本质句丢了条件。
- **建议改成：**“再用到时尝试把缓存搬回显存；当搬运和等待的代价低于重新预填充时，就能减少延迟，预取与计算重叠可以进一步降低等待。”
- **依据：****SGLang 官方《HiCache System Design and Optimization》，“Prefetch from L3”“Prefetch Strategies”**。文档提供不等待、等待完成、超时退出三种策略，本身就说明搬运与延迟存在取舍。([docs.sglang.io](https://docs.sglang.io/docs/advanced_features/hicache_design))

### 12. FlashAttention 的浮点误差不能只归因于运算顺序

- **位置：** `src/data/essence.ts:42`
- **原文：**“浮点结果只因运算顺序不同有极小差别。”
- **问题：**还可能涉及中间存储与累加精度、指数实现以及低精度路径。“极小”也不是对任意序列长度、输入尺度和数据类型的保证。
- **建议改成：**“标准精度路径不改变注意力的数学定义；实际浮点结果可能因分块顺序、中间精度和具体内核而不同，误差应按数据类型和输入设置检验。”
- **依据：****《Is Flash Attention Stable?》，arXiv:2405.02803，§IV-A–B；FlashAttention-3，arXiv:2407.08608，§3–4**。不要把前者某个 BF16 实验的偏差反过来概括成“FlashAttention 普遍不稳定”。([arxiv.org](https://arxiv.org/html/2405.02803))

### 13. MoE 的计算量不是“只和选中专家数有关”

- **位置：** `src/data/essence.ts:34`
- **原文：**“每个 token 的计算量只和被选中的专家数有关。”
- **问题：**还取决于专家宽度、隐藏维度、路由器、共享专家等。普通全专家打分的路由器本身也随专家总数增长；运行时间还受通信与负载影响。
- **建议改成：**“固定专家大小等条件时，专家部分的计算主要随每个 token 激活的专家数增长，而不是随专家总数同比增长；路由、共享专家和通信仍有额外开销。”
- **依据：****《Mixtral of Experts》，arXiv:2401.04088，§2；《DeepSeek-V3 Technical Report》，arXiv:2412.19437，§2.1.2、§3.2.2**。([arxiv.org](https://arxiv.org/html/2401.04088v1))

### 14. MoE 专家分工的实证说法没有对应实证来源

- **位置：** `src/data/essence.ts:56`，`views.moe`
- **原文：**“实际观察到的专家分工多是按词类、句法，不一定按知识主题。”来源却是“由 Geva 等 2021 的解释推出，未经专门验证”。
- **问题：**从 FFN 记忆类比不能推出 MoE 专家实际如何分工；“实际观察到”需要另给实验。现有说法还把个别模型观察扩大到了 MoE 总体。
- **建议改成：**“Mixtral 8×7B 的路由分析观察到一些句法相关模式和相邻 token 复用专家的局部性；在所分析的领域子集中，未观察到明显按主题分配专家的模式。”前半句记忆库类比与后半句实证分别标来源。
- **依据：****《Mixtral of Experts》，arXiv:2401.04088，§5 Routing Analysis，图 7–8、表 5**。([arxiv.org](https://arxiv.org/html/2401.04088))

## 三、建议增删组件

以下严格控制为 **8 条编辑建议**，不是建议把每篇论文都单独做成一个组件。

### 15. 补“输出投影／语言模型头”，填上输出链条的缺口

- **位置：** `src/data/catalog.ts:35–36`
- **原文：**输出组问题是“最后一层的向量怎么变成下一个词”，但只有 `sampling`、`mtp`。
- **问题：**采样发生在已经得到 logits 之后；当前清单漏掉了从隐藏状态到词表分数的关键一步。
- **建议：**增加 **LM Head / Output Projection**，讲清隐藏向量、词表 logits、softmax，以及与输入 Embedding 的权重共享。卡片问题可用：“只有几千维的隐藏向量，怎么给十几万个 token 各打一个分？”
- **依据：****《Attention Is All You Need》，arXiv:1706.03762，§3.4 Embeddings and Softmax**。([arxiv.org](https://arxiv.org/pdf/1706.03762))

### 16. 拆开“残差连接”和“RMSNorm”

- **位置：** `src/data/parts.ts:105–106`；`src/data/catalog.ts:33–34`
- **原文：**组件 id 是 `rmsnorm`，名称却是“残差与归一化”，问题全部在问残差。
- **问题：**读者找 RMSNorm 时，会读到“为什么加旁路”；真正的 RMSNorm 问题——为何不减均值、与 LayerNorm 差在哪——没有自己的入口。
- **建议：**拆成 **Residual Connection** 与 **RMSNorm** 两页；Pre-Norm/Post-Norm 作为它们的组合方式。`hyper-connections` 连接残差页，`qk-norm` 连接归一化页。
- **依据：****ResNet，arXiv:1512.03385，§3.2；RMSNorm，arXiv:1910.07467，§3**，两者改变的是不同机制。([arxiv.org](https://arxiv.org/html/1512.03385v1))

### 17. 补 SSM／Mamba，并修正注意力分段的概括

- **位置：** `src/data/catalog.ts:23,28–29`；`src/data/models.ts:304–318`
- **原文：**固定状态机制只有 Gated DeltaNet、KDA；Nemotron 的 Mamba-2 借 Gated DeltaNet 作“对照阅读”。HCA 又被归入“只看一部分前文”。
- **问题：**Mamba 与 delta-rule 的状态更新不能只用“固定大小状态”合并讲解；HCA 看的是全部压缩条目，也不适合由“只看一部分前文”统括。
- **建议：**增加 **State Space Model / Mamba**；将相关上层分组改成“序列信息处理”，内部区分注意力与状态模型。原稀疏段名改为“局部、稀疏与压缩注意力”，白话改成“减少参与计算的原始或压缩条目”。
- **依据：****Mamba-2《Transformers are SSMs》，arXiv:2405.21060，§2–3；Gated DeltaNet，arXiv:2412.06464，§2–3**；NVIDIA 的 2026 年 Nemotron 3 Ultra 官方介绍明确采用混合 Mamba-Attention。([arxiv.org](https://arxiv.org/html/2405.21060v1))

### 18. MoE 至少增加“路由与负载均衡”子页

- **位置：** `src/data/parts.ts:97–100`；`src/data/catalog.ts:31–32`
- **原文：**一个 MoE 卡片同时问“怎么挑专家”和“为什么不会全挤到同一个上”。
- **问题：**专家结构、路由选择、输出权重、负载均衡是不同问题，容易让读者误以为 top-k 自己就能保证均衡。
- **建议：**保留 MoE 总览，增加 **Router & Load Balancing**：对照辅助损失与动态偏置，明确“选择分数”和“输出加权分数”可以不同；共享专家、细粒度专家留在总览或子节。FFN 分组可改成“逐位置计算与条件记忆”，避免把 Engram 当作普通 FFN。
- **依据：****DeepSeek-V3，arXiv:2412.19437，§2.1.2；Engram，arXiv:2601.07372，§2**。([arxiv.org](https://arxiv.org/html/2412.19437v2))

### 19. 量化应分层组织，但不要把 GPTQ、AWQ、QAT 当成同一层级

- **位置：** `src/data/catalog.ts:49–50`；`src/data/parts.ts:150–151`
- **原文：**只有一个“量化”组件，问题只谈权重位宽。
- **问题：**当前本质句讲 AWQ、简答讲 GPTQ，KV-cache 又链接到这里谈 FP8/FP4；量化对象与方法混在一起。
- **建议：**
  - 总览先分 **权重量化、权重与激活量化、KV-cache 量化**。
  - GPTQ、AWQ 值得各有机制子页；SmoothQuant 放在激活量化路径。
  - **PTQ/QAT 是训练流程分类**，不是与 GPTQ/AWQ 同级的具体算法。
  - 卡片补上“省容量”和“实际加速”不是一回事。
- **依据：****GPTQ，arXiv:2210.17323，§3；AWQ，arXiv:2306.00978，§2–3；SmoothQuant，arXiv:2211.10438，§3；KIVI，arXiv:2402.02750，方法部分**。([arxiv.org](https://arxiv.org/html/2210.17323v2))

### 20. 调度补 chunked prefill 与 prefill/decode 分离

- **位置：** `src/data/catalog.ts:41–42`
- **原文：**调度组只有“连续批处理、专家并行”。
- **问题：**连续批处理回答“完成一个请求后能否补位”，没有回答长 prompt 的预填充怎样影响正在逐词输出的请求。
- **建议：**增加两个相互连接的机制入口：
  - **Chunked Prefill**：“一个长输入为什么会让别人的输出停顿，切成小块能改变什么？”
  - **Prefill–Decode Disaggregation**：“把首轮处理和逐词生成放到不同 GPU，为什么可能更快，又要付出什么 KV 搬运代价？”
- **依据：****Sarathi-Serve，arXiv:2403.02310，chunked-prefills／stall-free batching 方法；DistServe，arXiv:2401.09670，prefill/decode disaggregation 设计**。([ar5iv.labs.arxiv.org](https://ar5iv.labs.arxiv.org/html/2403.02310))

### 21. RoPE 变体按解决的问题组织，不把 YaRN 当总称

- **位置：** `src/data/catalog.ts:19–20`；`src/data/parts.ts:36`
- **原文：**位置组只有 RoPE、YaRN、NoPE；YaRN 的 `full` 装了 PI/NTK/YaRN。
- **问题：**一维长度扩展与图像、视频的多轴位置编码是不同问题；站内已经有多模态模型，现有目录没有承接这些差别。
- **建议：**保留 RoPE 基础页；将 **PI、NTK-aware scaling、YaRN** 放入“RoPE 上下文扩展”家族，分别说明是否改频率、是否改分数尺度、是否需要补训练。另补 **多模态 RoPE／M-RoPE**，讲时间、高、宽如何进入不同维度。Partial RoPE 可先作为基础页子节。
- **依据：****YaRN，arXiv:2309.00071，§3；Qwen2-VL，arXiv:2409.12191，M-RoPE 方法与消融部分**。([arxiv.org](https://arxiv.org/html/2309.00071))

### 22. FlashAttention 保留一个家族入口，内部讲 1–4 代

- **位置：** `src/data/catalog.ts:45–46`；`src/data/parts.ts:130–132`
- **原文：**只有 FlashAttention，问题和数字来自第一代 A100 实验。
- **问题：**第一代 IO 解释正确，但不足以解释后续代际为什么还会加速；反过来，拆成四个顶层“组件”又容易让读者以为是四种模型注意力结构。
- **建议：**保留总入口，按瓶颈分子节或子页：
  - FA1：分块、在线 softmax、减少 HBM 读写；
  - FA2：并行度、工作划分、减少非矩阵乘开销；
  - FA3：Hopper 异步流水与低精度；
  - FA4：Blackwell 上的算法与流水协同。
  
  每代数字标明硬件、数据类型、前向/反向及基线版本。
- **依据：****FA1 2205.14135；FA2 2307.08691，§3；FA3 2407.08608，§3；FA4 2603.05451，§3**。第四代已有原论文和作者技术介绍，不需要写成“待核实的未来版本”。([arxiv.org](https://arxiv.org/html/2205.14135v2))

## 四、插图问题

### 23. MLA 的 NoPE 变体把“零额外 key 维度”画成了“额外 64 维但不旋转”

- **位置：** `src/figures/parts.ts:39,49–58,691`
- **原文：**`mlaFig(false)` 仍固定画出额外 key 槽，图注为“缓存 512 + 64 维，k 不旋转”。
- **问题：**`src/pages/models/[id].astro:30` 给不使用 RoPE 的 MLA 统一选这个变体；但本站 `models.ts:251,254` 对 GLM-5.3-Flash 记的是 `ropeDim: 0`、主缓存 512 维。**不旋转与没有额外分支是两个独立条件**，当前绘图至少与自身模型数据确定冲突。
- **建议改成：**分别传入“是否旋转”和“额外 key 维度”；额外维度为零时删除该槽，图注写“主缓存 512 维；无额外 key 分支”。不要把所有 NoPE 模型一律删成同一种结构。
- **依据：**上述本地配置与调用链；vLLM 项目关于 GLM-5.3-Flash NoPE MLA 的实现问题也明确记录了 `qk_rope_head_dim=0`。**官方 config 正文在本次主线程抓取中未成功展开，该配置原文仍需要核对原文；本项内部不一致不依赖这一步。**([github.com](https://github.com/vllm-project/vllm/issues/56896))

### 24. 残差图把“旁路”错误画成了“各层梯度近似等大”的保证

- **位置：** `src/figures/parts.ts:420,427–428,441–445`
- **原文：**“没有残差……离输入越近越小；有残差，每层都能直接收到差不多大的梯度”；两侧柱高分别硬编码为 `[4,8,16,32]`、`[26,28,30,32]`。
- **问题：**恒等旁路提供直接传播路径，不保证总梯度近似等大。图还与正文“不能只归因于梯度消失”的解释冲突。
- **建议改成：**只比较“所有路径经过子层”和“新增恒等路径”；删掉没有实验或计算依据的梯度柱。图注改为“残差增加直接传播路径，不表示各层实际梯度大小”。
- **依据：****ResNet，arXiv:1512.03385，§3.2、§4.1 Plain Networks**。作者在 ImageNet＋BN 设置下明确报告普通网络反向梯度范数正常，但优化退化仍存在。([arxiv.org](https://arxiv.org/html/1512.03385v1))

### 25. Engram 的“上下文门”缺少上下文输入

- **位置：** `src/figures/parts.ts:467,475–480`
- **原文／画法：**查表结果进入一个标为 \(\sigma\) 的节点，再加入残差；没有当前隐藏状态到门的连线。
- **问题：**这会被读成“对查表向量做 sigmoid”。实际门由当前隐藏状态与取回记忆共同决定，门值再缩放记忆的 value；这正是它区别于静态查表的关键。
- **建议改成：**从加回点之前的残差流引出 \(h_t\) 到门；查表结果分出 key、value 两路；门输出 \(\alpha_t\) 在乘法节点与 value 汇合。可省略投影、卷积，但注明省略。
- **依据：****Engram《Conditional Memory via Scalable Lookup》，arXiv:2601.07372，§2.3 Context-aware Gating，式（3）–（5）**。([arxiv.org](https://arxiv.org/html/2601.07372))

### 26. FlashAttention 注释的“只有 O 写回”不对

- **位置：** `src/figures/parts.ts:591–592`
- **原文：**“马上乘 V 累加进输出 O。写回显存的只有 O。”
- **问题：**原始算法还写回每行归一化统计量；“马上乘 V”也省略了在线 softmax 与旧结果的重缩放。**图只突出主要输出可以接受，注释的排他性断言不行。**
- **建议改成：**“不把完整分数或概率矩阵物化到显存；分块更新 softmax 统计量并重缩放、累加输出。图中只画主要输出 O，省略按行保存的归一化统计量。”
- **依据：****FlashAttention，arXiv:2205.14135，§3.1，Algorithm 1 第 12–13 步**，明确写回输出及 \(\ell_i,m_i\)。([arxiv.org](https://arxiv.org/html/2205.14135v2))

### 27. GDN/KDA 的整列覆盖是合法特例，但条件没有标全

- **位置：** `src/figures/parts.ts:65,70–71,91–92`
- **原文：**“k 取接近单位向量”“这一列先擦后写”；计算直接把选中列替换为 `v[r]`。
- **问题：**这不是一般 delta update。取标准基向量 \(k_t=e_j\) 时，被选列应为
  \[
  S_{t,:,j}=(1-\beta_t)\alpha_t S_{t-1,:,j}+\beta_t v_t.
  \]
  代码完全覆盖该列，还隐含了 \(\beta_t=1\)；“接近”标准基也不能保证只修改一列。
- **建议改成：**保留现有简洁画法，但常驻标注“**示意特例：\(k_t=e_3,\ \beta_t=1\)**”；说明此时第三列完全改写，其余列仅衰减。不要将它称为一般更新过程。
- **依据：****《Gated Delta Networks: Improving Mamba2 with Delta Rule》，arXiv:2412.06464，§3.1 的 gated delta rule**；上式为代入该更新规则后的结果。([arxiv.org](https://arxiv.org/html/2412.06464))

### 28. 采样图的具体概率缺少“示意”身份

- **位置：** `src/figures/parts.ts:487–497`
- **原文：**`[['小说',0.38],['杂志',0.21],['漫画',0.12],['笔记本',0.08],['其他',0.21]]`；“这次抽到了第二名”。
- **问题：**概率和选中状态都是硬编码。分布和非贪心选择本身没有机制错误，但读者无法知道它不是模型导出的概率，也不是代码实际执行的一次随机抽样。
- **建议改成：**图内常驻“**示意概率，非模型实测**”；选中说明改成“一次可能的采样结果”。注释明确这是预设展示。
- **依据：****`docs/WRITING.md`“准确性”要求手工构造数据标注“示意”；本文件第 489 行为硬编码数组。**这里不应补挂一篇采样论文来充当这些数字的出处。
1,016,412
