# 英文讲解作品调研：具体模块与工程技术（2026-11-24）

范围：只收讲"具体模块或具体工程技术"的英文视频、交互网页、图文长文，不重复之前已调研的 bbycroft、poloclub Transformer Explainer、Jay Alammar、3Blue1Brown 第 5–7 章、AnimatedLLM、llm-intuition、llm-decoded、FT、TokenPrint 以及 Ciechanowski / Distill / Red Blob / Nicky Case。

数据来源：YouTube 用 `yt.py` 搜索、`ytv.py view` 或页面内嵌 JSON 取章节和点赞；网页用 WebFetch 打开正文核实；GitHub 星数用 `gh api`；Hugging Face Space 点赞用 HF API。播放量和点赞是 2026-11-24 抓取的数字。"未查到"表示没取到，不是 0。

深度标记：
- **A 只讲怎么算**：画出数据流或公式，不解释为什么这样设计。
- **B 讲了为什么**：给出动机或瓶颈（比如 KV cache 显存、HBM 带宽），说明设计是为了解决什么。
- **C 有对比**：把它和替代方案放在一起比（比如 MHA/MQA/GQA/MLA），讲取舍。
- **D 有消融或实测**：引用论文消融表，或作者自己跑了实验。

---

## 1. 作品总表

### 1.1 注意力变体：MHA / MQA / GQA / MLA

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 1 | [How DeepSeek Rewrote the Transformer [MLA]](https://www.youtube.com/watch?v=0VLAoVGf_74) | Welch Labs | 视频 18 分钟（Manim） | 102 万播放，4.07 万赞 | 2025-03-05 | B+C | 先用 GPT-2 的真实注意力图（TransformerLens）建立"KV cache 为什么吃显存"，再依次演示 MHA→MQA→GQA→MLA，每一步都落到同一个量（每 token 缓存多少数）上；简介里的 Technical Notes 还专门澄清 DeepSeek "93.3% KV 缩减"的口径。参考了 Ege Erdil 的文章（本表 #4）。 |
| 2 | [How Attention Got So Efficient [GQA/MLA/DSA]](https://www.youtube.com/watch?v=Y-o545eYjXM) | Jia-Bin Huang | 视频 29 分钟（Manim） | 12.6 万播放，4869 赞 | 2025-11-26 | B+C | 一条线串起 KV cache→MQA→GQA→MLA→"MLA 推理时矩阵吸收"→decoupled RoPE→DSA→DSA 的量化与旋转→DSA 训练。专门用一章讲"RoPE 为什么和 MLA 冲突、怎么解耦"，这是多数 MLA 讲解跳过的点。 |
| 3 | [A Visual Guide to Attention Variants in Modern LLMs](https://magazine.sebastianraschka.com/p/visual-attention-variants) | Sebastian Raschka | 图文，31 张图 | 475 赞，16 评论 | 2026-03-22 | C+D | 每个变体一节，节内固定三段："为什么流行 / 省了多少 / 2026 年谁在用"。KV cache 随上下文增长的曲线把 GQA、MLA、SWA、Gated DeltaNet 混合放在同一张图上；引 DeepSeek-V2 的 MHA/GQA/MLA 消融和 Gemma 3 的窗口比例消融。 |
| 4 | [How has DeepSeek improved the Transformer architecture?](https://epoch.ai/gradient-updates/how-has-deepseek-improved-the-transformer-architecture) | Ege Erdil（Epoch AI） | 图文，3 张图 | 未查到 | 2025-01-17 | B+C | 用 GPT-3 算一笔账：每 token KV 4.7 MB，100K 上下文每生成一个 token 要读 470 GB，H100 上约 140 ms、约 $80/百万 token。用"成本"把 MLA 的动机讲透；论证 GQA 的问题是"强迫同组的头对查询给出相似响应"。 |
| 5 | [Multi-Head Latent Attention Explained Visually](https://www.youtube.com/watch?v=DBdeFbNrIZI) | Visual AI | 视频 25 分钟 | 1.8 万播放，318 赞 | 2026-09-30 | B+C | 区分 Prefill 和 Decode 两个阶段来讲 KV cache，再进入 MQA/GQA/MLA。 |
| 6 | [Multi-Head Latent Attention From Scratch](https://www.youtube.com/watch?v=NlDQUj1olXM) | Vizuara | 视频 62 分钟（白板+代码） | 10.7 万播放 | 约 2025 年 | B | 手推加 PyTorch 实现，同系列还有 GQA、MLA+RoPE 两集。 |
| 7 | [Variants of Multi-head attention: MQA and GQA](https://www.youtube.com/watch?v=pVP0bu8QA2w) | Machine Learning Studio | 视频 8 分钟 | 1.6 万播放 | 约 2023 年 | A+C | 短而直接，只讲头怎么分组共享 K/V。 |

### 1.2 位置编码：RoPE 与长度外推

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 8 | [Positional Encodings and Group Theory](https://www.youtube.com/watch?v=k86eUj4hgdc) | 3Blue1Brown（Grant Sanderson）× Jane Street（Alok Puranik） | 视频 76 分钟（对谈+推导） | 40.4 万播放 | 2026-08-26 | B+C | 从"注意力只该依赖相对位置"等几条自然假设出发，用群表示论推出位置编码可能的形式，再把 RoPE 和 ALiBi 当成特例落回来。讲的是 RoPE 为什么必然长这样，而不是 RoPE 怎么算。 |
| 9 | [You could have designed state of the art positional encoding](https://huggingface.co/blog/designing-positional-encoding) | Christopher Fleetwood（HF） | 图文+动画 | 506 upvote | 2024-11-25 | B+C | "你也能设计出来"式推导：先立 5 条目标性质，依次试整数→归一化→二进制→正弦→RoPE，每种方案都因一个具体缺陷被淘汰（整数位置量级压过嵌入值等）。开头用 Llama 3.2 1B 的真实嵌入演示"两个 dog 输出相同"。 |
| 10 | [Rotary Positional Embeddings: Combining Absolute and Relative](https://www.youtube.com/watch?v=o29P0Kpobz0) | Efficient NLP | 视频 11 分钟 | 8.9 万播放，3368 赞 | 2023-08-08 | B+C | 绝对→相对→旋转三段式，最后给矩阵形式和实现。 |
| 11 | [How Rotary Position Embedding Supercharges Modern LLMs](https://www.youtube.com/watch?v=SMBkImDWOyQ) | Jia-Bin Huang | 视频 14 分钟（Manim） | 4.1 万播放，1610 赞 | 2024-10-19 | B+C | 有"频率分量分析"一章，并把 RoPE 自然引到长上下文扩展。 |
| 12 | [Extending the RoPE](https://blog.eleuther.ai/yarn/) | Honglu Fan, Bowen Peng, Jeffrey Quesnelle（EleutherAI） | 图文 | 未查到 | 2023-11-13 | C+D | 统一框架：每种外推方法都写成一对函数 g（作用于位置）和 h（作用于频率）；对数坐标的"各维波长 vs 上下文长度"图比较 RoPE/PI/NTK-by-parts；温度 t 的 U 形困惑度曲线。PI→NTK-aware→NTK-by-parts→YaRN→Dynamic 全在一篇里。 |
| 13 | [Rotary Embeddings: A Relative Revolution](https://blog.eleuther.ai/rotary-embeddings/) | EleutherAI | 图文 | 未查到 | 未查到 | B+C | RoPE 的经典英文介绍，YaRN 篇默认读者读过它。 |
| 14 | [Give me 30 min, I will make RoPE click forever](https://www.youtube.com/watch?v=hCzJo4ui1P8) | Zachary Huang | 视频 29 分钟 | 1.1 万播放，383 赞 | 2025-11-30 | B | 讲两种切分（几何切分 vs 成对切分），有点积不变性的证明和 PyTorch 实现。 |
| 15 | [RoPE Explained: PI vs NTK vs YaRN Fixes](https://www.youtube.com/watch?v=Mr4to-DKIfA) | Multi-Agent Academy | 视频 3 分钟 | 667 播放 | 2026-10 | A | 唯一一个专讲外推方法对比的视频，但只有 3 分钟。说明这个主题视频空缺。 |

### 1.3 滑动窗口与稀疏注意力（SWA / NSA / DSA / CSA）

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 16 | [Mistral / Mixtral Explained: SWA, Sparse MoE, Rolling Buffer](https://www.youtube.com/watch?v=UiX8K-xBUpE) | Umar Jamil | 视频 86 分钟 | 4.4 万播放，1318 赞 | 2023-12-26 | B | SWA 一节 25 分钟，讲清"层数堆叠让感受野变大"和配套的滚动缓冲区 KV cache、prefill 分块。 |
| 17 | [DeepSeek V4's Secret: 98% Less Memory](https://www.youtube.com/watch?v=q8holiIirgo) | Jia-Bin Huang | 视频 17 分钟（Manim） | 11.3 万播放，3272 赞 | 2026-04-28 | B+C | 从 MQA/GQA/MLA（缩头）讲到 token 级压缩（缩序列），再讲 DSA，最后组合成 V4 的 CSA/HCA。把"压缩 KV 的两个维度"讲成一张二维图。 |
| 18 | [DeepSeek Sparse Attention Explained](https://www.youtube.com/watch?v=hrDr2ZlOasM) | Tales Of Tensors | 视频 18 分钟 | 7163 播放，188 赞 | 2026-03-21 | B | 区分 prefill 和 decode 两种瓶颈来讲 DSA 省在哪。 |
| 19 | [The insane engineering of Deepseek V4](https://www.youtube.com/watch?v=XJUpuOBpT-4) | AI Search | 视频 30 分钟 | 59.9 万播放，1.85 万赞 | 2026-04-30 | B（科普） | 按"1M 上下文的挑战"组织：混合注意力→CSA→HCA→SWA→mHC→Muon→基础设施。热度最高，但偏科普。 |
| 20 | [Native Sparse Attention (paper)](https://www.youtube.com/watch?v=ReA6pSSDzLk) | Gabriel Mongaras | 视频 40 分钟（论文精读） | 6896 播放 | 约 2025 年 | B+D | 逐节读 NSA 论文：压缩/选择/滑窗三路分支和硬件对齐。 |

### 1.4 线性注意力、Gated DeltaNet、Mamba/SSM

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 21 | [Beyond Softmax — Linear Attention](https://www.youtube.com/watch?v=pUCWwGR5WmQ) | Jia-Bin Huang | 视频 35 分钟（Manim） | 5.8 万播放，2250 赞 | 2026-01-17 | B+C | 主线是"测试时回归"视角：线性注意力是一种线性损失，delta rule 是 MSE 的一步梯度；还讲了 chunkwise 并行训练和 DeltaNet 的高效训练。 |
| 22 | [DeltaNet Explained (Part I–III)](https://sustcsonglin.github.io/blog/2024/deltanet-1/) | Songlin Yang（杨松琳，DeltaNet/GDN 作者） | 图文三部曲 | 未查到 | 2024-12 | B+C+D | 用"孩子调整投掷角度"类比 delta rule，把 DeltaNet 映射成在线回归（β 是学习率，v 是目标，Sk 是预测）。用 MQAR、MAD 基准对比线性注意力、Mamba、GLA。Part II 讲序列并行算法。 |
| 23 | [Hybrid Attention and Gated DeltaNet: How 2026 LLMs Actually Work](https://www.youtube.com/watch?v=SH6Cyhunl8s) | Tales Of Tensors | 视频 25 分钟 | 4110 播放，98 赞 | 2026-06-15 | B+C | 从模型（Qwen3-Next、Kimi Linear、Ling 2.5）切入，先讲为什么 2026 年需要便宜的混合层（test-time scaling、agent），再讲检索能力的取舍。 |
| 24 | [MAMBA from Scratch](https://www.youtube.com/watch?v=N6Piou4oYx8) | Algorithmic Simplicity | 视频 32 分钟 | 32.9 万播放，9896 赞 | 2024-04-30 | B+C | 完全不用状态空间理论，从线性 RNN 推出 Mamba：线性 RNN→并行化→梯度消失/爆炸→稳定初始化→SSM→Mamba。证明换一条推导路径就能绕开最难的数学。 |
| 25 | [A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state) | Maarten Grootendorst | 图文，66 张图（10 个 GIF） | 未查到 | 2024-02-19 | B | 三种表示（连续/递归/卷积）并列成一张图；用选择性复制、induction head 两个任务说明"为什么需要选择性"。 |
| 26 | [MAMBA and State Space Models explained](https://www.youtube.com/watch?v=vrF3MtGwD0Y) | AI Coffee Break with Letitia | 视频 22 分钟 | 10.1 万播放，3186 赞 | 2024-02-17 | B | 讲到离散化步骤为止，节奏紧凑。 |
| 27 | [Mamba and S4 Explained](https://www.youtube.com/watch?v=8Q_tqwpTpVU) | Umar Jamil | 视频 74 分钟 | 7 万播放，2358 赞 | 2024-01-06 | B | 从微分方程基础讲到 HiPPO、选择性扫描、并行 scan、kernel 融合。 |
| 28 | [State Space Duality (Mamba-2) Part I–IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/) | Tri Dao / Albert Gu（Goomba Lab） | 图文四部曲 | 未查到 | 2024-05 | B+C+D | 把 SSM 写成 M = L∘CBᵀ，令 a_t=1 就退化成因果线性注意力，于是 SSM 和注意力成了同一个矩阵的两种算法。附一张对比表（状态大小/FLOPs/显存/是否用矩阵乘）。 |
| 29 | [Mamba: The Hard Way](https://srush.github.io/annotated-mamba/hard.html) | Sasha Rush | 带注释代码长文 | annotated-mamba 仓库 505 星 | 2024 | B（实现层） | 从零写 Triton kernel 实现 Mamba 扫描，讲解和代码一一对应。 |

### 1.5 其他模块：SwiGLU、RMSNorm、MoE、ViT

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 30 | [The GELU, SiLU and SwiGLU activation functions, clearly explained](https://www.youtube.com/watch?v=2FaI2Fen1mQ) | StatQuest（Josh Starmer） | 视频 24 分钟 | 5.4 万播放，529 赞 | 2026-09-07 | B+C | 先讲 Sigmoid 和 ReLU 为什么不行，再借 dropout 引出 GELU 的"随机门控"直觉，最后到 SwiGLU。 |
| 31 | [Stanford CS336 Lec. 3: Architectures, Hyperparameters](https://www.youtube.com/watch?v=ptFiH_bHnJw)（另有 [2026 版](https://www.youtube.com/watch?v=lVynu4bo1rY)） | Tatsunori Hashimoto（Stanford） | 课程录像 87 分钟 | 12.6 万播放（2026 版 8.4 万） | 2025-04-16 | C+D | 按设计选择组织，逐项对比各模型的做法：pre-norm vs post-norm、RMSNorm、门控 MLP、去 bias、位置编码、超参经验规则、串行 vs 并行块。每项都引论文或开源模型的实测证据。 |
| 32 | [Mixture of Experts (MoE), Visually Explained](https://www.youtube.com/watch?v=0QQlYR1r6pQ) | Jia-Bin Huang | 视频 32 分钟（Manim） | 5.7 万播放，1957 赞 | 2026-02-08 | B+C | 路由设计→细粒度专家→共享专家→token-专家分配→辅助损失→简化损失→无辅助损失均衡→router z-loss，把 DeepSeekMoE 的每个改动都落在"负载均衡"这条主线上。 |
| 33 | [A Visual Guide to Mixture of Experts](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)（另有[视频版](https://www.youtube.com/watch?v=sOPDGQjFcuM)） | Maarten Grootendorst | 图文 56 张图 + 视频 20 分钟 | 文章 459 赞；视频 7.9 万播放 | 2024-10-07 | B+C | 用 Mixtral 8x7B 算参数账（46.7B 加载、12.8B 激活），专家容量、Switch、V-MoE、Soft MoE 都覆盖到。纠正了"专家按领域分工"的误解：实际按语法和 token 上下文分工。 |
| 34 | [The Ultimate MoE Training Handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) | Nouamane Tazi, Leandro von Werra, Thomas Wolf（HF） | 交互式长文（标称阅读 1–2 天） | HF Space 841 赞 | 2026-11-05 | C+D | 每个话题固定七段：当前开源模型的选择表→机制→玩具模拟→Megatron 源码→该看的指标→建议→"症状-信号"排查表。有 softmax/sigmoid 打分、bf16 路由翻转、aux loss vs 无损偏置等小模拟，并附作者自己的实测（强制均匀路由 149.4 TFLOP/s vs 偏斜路由 100.5）。 |
| 35 | [MoEXViz](https://resource-efficient-ai-lab.github.io/MoEXViz/) | Resource-Efficient AI Lab | 交互工具 | GitHub 1 星 | 2026-07 | A+观察 | 用 OLMoE、JetMoE、DeepSeekMoE-16B 预先算好的**真实路由数据**：选模型和提示词，点每个模块看数学，看单 token 选专家、全 token×专家热图、逐层步进；另有六类文本的专家专长 UMAP。 |
| 36 | [Vision Transformer Quick Guide - Theory and Code](https://www.youtube.com/watch?v=j3VNqtJUoz0) | DeepFindr | 视频 17 分钟 | 22 万播放，5093 赞 | 2023-07-04 | A | 理论和 einops 代码交替讲，patch 切分→CLS→位置嵌入→编码器。 |
| 37 | [Why are Transformers replacing CNNs?](https://www.youtube.com/watch?v=KnCRTP11p5U) | Julia Turc | 视频 17 分钟 | 21.8 万播放 | 约 2025-12 | B+C | 用归纳偏置对比 CNN 和 ViT（未逐章核实）。 |

### 1.6 模型架构解读（按模型组织）

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 38 | [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) | Sebastian Raschka | 图文长文（23 节，持续更新） | 2089 赞，107 评论 | 2025-07-19，最后更新 2026-04-02 | C+D | 一个模型一节，模块在首次出现的模型里讲透，后面只回指。主要对比手段是两两并排的架构框图（DeepSeek V3 vs Llama 4 等）。详见第 4 节。 |
| 39 | [The Big LLM Architecture Comparison（视频版）](https://www.youtube.com/watch?v=rNlULI-zGcw) | Sebastian Raschka | 视频 87 分钟 | 4.9 万播放，1796 赞 | 2025-09-10 | C | 章节就是文章前 11 节；DeepSeek V3 一节占 23 分钟，后面的模型越讲越短。 |
| 40 | [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/) | Sebastian Raschka | 交互网页（卡片+筛选+两模型对比+显存计算器） | 未查到（配套视频 [A Visual Tour](https://www.youtube.com/watch?v=CepbWmGie0E) 1.9 万播放） | 2026-03 上线，2026-11-23 仍在更新，132 个模型 | A+C | 每个模型一张卡片，字段统一：总/激活参数、上下文、词表、解码器类型、注意力类型、层组合、每 token KV cache（bf16，标"很低～很高"）、关键细节。可按架构类型/公司/规模筛选，任选两个模型并排比较，显存计算器用 URL 参数分享。 |
| 41 | [From DeepSeek V3 to V3.2](https://magazine.sebastianraschka.com/p/technical-deepseek) | Sebastian Raschka | 图文 21 张图 | 未查到 | 2025-12-03 | B+C | 一个模型家族一篇，按时间线写成版本 diff：每个版本只讲相对上一版改了什么。V3.2 架构没变，就把篇幅给训练变化。 |
| 42 | [The Insane Infrastructure Design of DeepSeek V4](https://www.youtube.com/watch?v=AIRfT41A89s) | bycloud | 视频 27 分钟 | 7.8 万播放，2527 赞 | 2026-06-05 | B | 偏基础设施，从论文逐项过实现。 |
| 43 | [Kimi K3 Architecture Explained](https://www.youtube.com/watch?v=mIhzFKRsB2E) | Visual AI | 视频 20 分钟（全程动画） | 1.6 万播放，458 赞 | 2026-08-04 | B | 按模块章节：LatentMoE→SiTU-GLU→Quantile Balancing→KDA→3:1 混合注意力→Attention Residuals。 |
| 44 | [Kimi K2 Technical Breakdown](https://www.youtube.com/watch?v=m1PUl-aUk8c) | bycloud | 视频 11 分钟 | 4 万播放 | 约 2025 年 | B | 未逐章核实。 |
| 45 | [The Only LLM Visualisation You'll Need In 2026 (Qwen3)](https://www.youtube.com/watch?v=nviSz3p8EVE) | Inductive Bias | 视频 24 分钟（3D） | 1960 播放，33 赞 | 2026-08-13 | A | 用 3D 走一遍 Qwen3-8B，最后一章"2026 年改了什么"。还是数据流式讲法。 |
| 46 | [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | Loubna Ben Allal, Lewis Tunstall, Nouamane Tazi, Elie Bakouch 等（HF） | 交互式长文 | HF Space 3405 赞 | 2025-10-30 | C+D | 架构一章先列一张大表，对比 DeepSeek/MiniMax/Kimi K2/OLMo 2/SmolLM3 的注意力、位置编码、精度、优化器、LR 调度、批大小；然后在自己的 1B 基线（Llama 3.2 1B 结构，45B token）上**逐项做消融**，每项给 loss 曲线和下游分数，配置全部公开。正文还有参数量计算器（滑块调层数、头数、KV 头数，区分 MHA 和 GQA/MQA）。 |

### 1.7 工程：KV cache、FlashAttention、PagedAttention、RadixAttention、分层缓存

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 47 | [The KV Cache: Memory Usage in Transformers](https://www.youtube.com/watch?v=80bIUggRJf4) | Efficient NLP | 视频 9 分钟 | 15.5 万播放，6632 赞 | 2023-07-21 | B | 9 分钟里给出显存估算实例。 |
| 48 | [Give Me 20 Minutes, and the KV Cache Will Click Forever](https://www.youtube.com/watch?v=C_RnEVRvq7Y) | Zachary Huang | 视频 20 分钟 | 2.4 万播放，309 赞 | 2026-09-14 | B | 用一个具体词（"the crane"）把 QKV 投影和注意力完整走一遍，再引出缓存。 |
| 49 | [Prompt caching: 10x cheaper LLM tokens, but how?](https://ngrok.com/blog/prompt-caching) | Sam Rose（samwho） | 交互网页 | 未查到 | 2025-12-16，2026-11-24 更新 | B | 从"API 账单上缓存 token 便宜 10 倍"这个读者已有的经验倒推到 KV cache。用小数值矩阵演示"只喂最新 token、把新行追加到缓存的 K/V"。注意力网格用 GPT-2 真实权重，可悬停。 |
| 50 | [How FlashAttention Accelerates Generative AI Revolution](https://www.youtube.com/watch?v=gBMO1JZav44) | Jia-Bin Huang | 视频 12 分钟（Manim） | 4.4 万播放，1847 赞 | 2024-10-27 | B | 为什么慢→tiling→safe softmax→online softmax→FlashAttention，12 分钟讲清。 |
| 51 | [Flash Attention derived and coded from first principles with Triton](https://www.youtube.com/watch?v=zy8ChVd_oTM) | Umar Jamil | 视频 7.6 小时 | 11.2 万播放，2394 赞 | 2024-11-13 | B+D | 先手推 online softmax 和证明，再讲分块矩阵乘、手算前向、CUDA、Triton 实现前向和反向。目前最完整的推导。 |
| 52 | [Flash Attention Runs Softmax One Tile at a Time](https://www.youtube.com/watch?v=CX1WtsdMFh8) | DataMListic | 视频 14 分钟 | 6975 播放 | 2026-09-07 | B | 章节标题就是论证链："瓶颈找错了→两种内存→数每字节 FLOPs→分母需要整行→平移相互抵消→合并两块→片上循环→用算术换带宽→精确而非近似"。 |
| 53 | [FlashAttention-3 blog](https://tridao.me/blog/2024/flash3/) | Tri Dao | 图文 | 未查到 | 2024-07-11 | B+D | 给出逐项优化的 TFLOPS 阶梯：FA2 350→Hopper 特性约 540–570→pingpong 约 620→warpgroup 内重叠约 640–660。指出 H100 上指数运算（3.9 TFLOPS）在 head dim 128 时可占到矩阵乘时间的一半。 |
| 54 | [We reverse-engineered Flash Attention 4](https://modal.com/blog/reverse-engineer-flash-attention-4) | Charles Frye 等（Modal） | 图文 | HN 首页 | 2025-09-26 | B | "一个 tile 的一生"：跟着一个 tile 从全局内存→共享内存→Tensor Memory→写回。用 CPU 异步对比 GPU 异步来解释 warp 专精：CPU 里一个线程带着请求走完所有状态，FA4 里每个 warp 只负责一种状态转换。每个论断都链到源码具体行。 |
| 55 | [Lecture 80: How FlashAttention 4 Works](https://www.youtube.com/watch?v=VPslgC9piIw) | GPU MODE | 讲座 75 分钟 | 1.05 万播放 | 2025-10-01 | B+D | 有 FA1→FA2→FA3→FA4 的演进史。 |
| 56 | [Flash Attention Viz](https://hebangwen.github.io/flash-attention-vis/) | hebangwen | 交互工具（README 说由 Gemini 和 GLM 生成） | 0 星 | 2025-12 | A | 播放/暂停/单步/调速，同时显示 Q/K/V/O 分块、分数图、SRAM 占用，伪代码当前行高亮。 |
| 57 | [vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention](https://blog.vllm.ai/2023/06/20/vllm.html) | vLLM 团队 | 图文+动图 | vllm 仓库 9.7 万星 | 2023-06-20 | B | 用操作系统虚拟内存类比讲块表（本次未打开正文逐图核实）。 |
| 58 | [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://www.aleksagordic.com/blog/vllm) | Aleksa Gordić | 图文 18 张图 | 未查到 | 2025-08-29 | B（代码路径） | 钉在具体 commit 上，从单进程引擎讲到多节点服务；写到具体类、函数、数据结构和调用顺序（`free_block_queue`、`find_longest_cache_hit` 等）。作者称之为"倒金字塔"：先给完整心智模型，细节留给后续文章。 |
| 59 | [How LLM Serving Actually Works](https://www.youtube.com/watch?v=T4SRu-trimA) | Jia-Bin Huang | 视频 42 分钟（Manim） | 1.6 万播放，389 赞 | 2026-11-01 | B+C | 服务器四件套（调度器/KV cache/模型/采样器），用 vLLM 和 SGLang 作例子：continuous batching（Orca）→chunked prefill（Sarathi）→goodput 与 P/D 分离→KV 显存→虚拟内存→PagedAttention→抢占。 |
| 60 | [Continuous batching from first principles](https://huggingface.co/blog/continuous_batching) | Rémi Ouazan Reboul, Arthur Zucker, Luc Georges（HF） | 图文 | 未查到 | 2025-11-25 | B | 每节修补上一节暴露的浪费：KV cache→chunked prefill→padding 浪费（算出 (n−1)(B−1)，B=8、n=100 时 693 个 padding）→ragged batching→continuous batching。所有图都是同一种注意力掩码网格。 |
| 61 | [Fast and Expressive LLM Inference with RadixAttention and SGLang](https://lmsys.org/blog/2024-01-17-sglang/) | Lianmin Zheng, Ying Sheng 等（LMSYS） | 图文 | sglang 仓库 3.9 万星 | 2024-01-17 | B+D | 九格静态图演示基数树在两轮对话、few-shot 批次、self-consistency 采样下的插入、分裂、复用和 LRU 淘汰，绿/蓝/红标新建/访问/淘汰。前面先用四种前缀共享模式说明为什么值得做。 |
| 62 | [SGLang HiCache](https://lmsys.org/blog/2025-09-10-sglang-hicache/) | Zhiqiang Xie（LMSYS） | 图文 | 未查到 | 2025-09-10 | B+D | HiRadixTree 当作跨 GPU/CPU/存储的"页表"；GPU 用 layer-first 布局、其他层级用 page-first；预取三种模式和写回三种策略并列。附 Novita、蚂蚁的生产数字（TTFT −56%、−84%）。 |
| 63 | [Mooncake (FAST '25)](https://www.youtube.com/watch?v=-Lpx9QuCEsw) | USENIX | 会议报告 17 分钟 | 3964 播放 | 2025 | B+D | 以 KV cache 为中心的 P/D 分离架构，论文作者自己讲。 |
| 64 | [KV cache visualizer](https://kvcachevisualizer.vercel.app/) | Gandholi Sarat | 交互工具 | 1 星 | 2025-07 | A | 4 块×8 槽的 GPU 内存示意；单步执行；三种淘汰策略（滑窗/固定前缀/最近 N）；单请求 vs 连续批处理。不讲 PagedAttention 的块表和前缀共享。 |
| 65 | [kvcache-view（kvcache.io）](https://github.com/LMCache/kvcache-view) | LMCache | 交互工具 | 13 星 | 2025-10 | A | 选 20 多个模型、上下文从 128K 拉到 100M、切换数据类型，看 KV cache 显存涨到几张 GPU。 |
| 66 | [LLM Memory Calculator](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/) | Sebastian Raschka | 交互工具 | 未查到 | 2026 | A+B | 分开算权重和 KV cache，每个模型的每 token KV 字节数已经按 GQA/MLA 等算好；页面写明 SWA 按全量保留估算、线性层固定状态不计入、MoE 所有专家都计入权重。把"这个数是怎么估的、哪里不准"写在页面上。 |

### 1.8 工程：投机解码

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 67 | [How LLMs Get Faster Without Changing Their Outputs](https://www.youtube.com/watch?v=l8gWQlrVOKQ) | Jia-Bin Huang | 视频 25 分钟（Manim） | 3.3 万播放，473 赞 | 2026-08-28 | B+C | 拒绝采样单独讲 5 分钟（为什么输出分布不变），再按演进讲草稿树→Medusa→MTP→EAGLE→EAGLE-2→EAGLE-3→DFlash→DFlash 2。 |
| 68 | [Speculative Decoding: When Two LLMs are Faster than One](https://www.youtube.com/watch?v=S-8yr_RibJ4) | Efficient NLP | 视频 13 分钟 | 3.9 万播放，1738 赞 | 2023-10-12 | B | 专门一章"为什么要从 (q−p) 采样"。 |
| 69 | [EAGLE 项目页](https://sites.google.com/view/eagle-llm) | Yuhui Li, Hongyang Zhang 等 | 图文+动图 | EAGLE 仓库 2583 星 | 2023-12-08 | C | 一张图并列三种草稿结构：投机采样/Lookahead 是链，Medusa 是笛卡尔积树，EAGLE 是稀疏树；用"I am begin"说明 Medusa 不知道已采样 token 会拼出错句。 |
| 70 | [Medusa 项目页](https://sites.google.com/view/medusa-llm) | Tianle Cai, Yuhong Li, Tri Dao 等 | 图文 | Medusa 仓库 2774 星 | 2023-09 | B+C | 用 top-2×top-3 = 6 个分支的例子讲树注意力掩码。 |
| 71 | [SpecDecode Lab](https://specdecode-lab.vercel.app) | Surya 的 daily-webapp 系列（页面注明由 Claude 自动生成） | 交互工具 | 0 星 | 2026-04-08 | B | 滑块调草稿深度 K、接受率 α、两个模型的延迟，实时显示加速比；吞吐模拟器求最优 K；加速比-α 曲线族。数据是合成的。 |
| 72 | [A Hitchhiker's Guide to Speculative Decoding](https://pytorch.org/blog/hitchhikers-guide-speculative-decoding/) | IBM / PyTorch | 图文 | 未查到 | 2024-11 | B+D | 生产部署实测：语言模型 3–4 个头最好、代码模型 6–8 个；批大小超过 64 后吞吐开始下降。 |

### 1.9 工程：量化

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 73 | [Quantization from the ground up](https://ngrok.com/blog/quantization) | Sam Rose（samwho） | 交互网页 | 未查到 | 2026-03-25，2026-09-28 更新 | B+C+D | 交互最丰富的一篇：位级浮点控件（float32/16/bf16/fp8/fp4，可翻位、可步进到下一个可表示值）、六个真实开源模型的权重分布直方图、"2+2 is" 下一个词分布随量化级别变化并显示 KL。作者自己在 Qwen3.5 9B 上测了 bf16/Q8_0/Q4_1/Q4_0/Q2_K 的困惑度、KL、GPQA 和速度。 |
| 74 | [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) | Maarten Grootendorst | 图文约 60 张图 | 565 赞，27 评论 | 2024-07-22 | B+C | 对称/非对称、动态/静态、PTQ/QAT、GPTQ/GGUF、BitNet 两两对比；没讲 AWQ。 |
| 75 | [How LLMs survive in low precision](https://www.youtube.com/watch?v=qoQJq5UwV1c) | Julia Turc | 视频 21 分钟 | 8.8 万播放，3507 赞 | 2025-05-17 | B | 先讲为什么整数比浮点快（拆内部结构），再讲 scale、零点、裁剪、定点数学。同频道还有 [4-bit 训练](https://www.youtube.com/watch?v=-cRedoYETzQ)（6.3 万播放）。 |

### 1.10 工程：并行、Ring Attention、性能估算

| # | 作品 | 作者 | 形式 | 热度 | 发布 | 深度 | 最值得借鉴的一个讲法 |
|---|---|---|---|---|---|---|---|
| 76 | [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Nouamane Tazi, Ferdinand Mom, Haojun Zhao, Leandro von Werra, Thomas Wolf 等（HF） | 交互式长文 | HF Space 4151 赞 | 2025-02-19 | C+D | 显存计算器：10 个滑块（头数、批大小、隐藏维度、FFN 维度、层数、序列长度、词表、TP、k、DP），实时显示各部分显存；12 个嵌入式 Plotly 图都是作者实测（4000 多次扩展实验、最多 512 张 GPU）。章节按"一张卡放不下→加一种并行→新瓶颈"推进：DP→ZeRO→TP→SP→CP/Ring Attention/Zig-Zag→PP（1F1B/交错/ZeroBubble/DualPipe）→EP→5D。 |
| 77 | [How To Scale Your Model](https://jax-ml.github.io/scaling-book/) | Jacob Austin, Sholto Douglas, Reiner Pope 等（Google DeepMind） | 图文书 12 章 | scaling-book 仓库 1539 星 | 2025-02-04 | B+C+D | 方法论就是屋顶线估算：比较计算时间和内存/通信时间，找出瓶颈再选设计。每章有习题，有 LLaMA 3 训练和推理两个案例。 |
| 78 | [Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/) | kipply | 图文 | 未查到 | 2022-03-30 | B+D | 几乎每个概念都配 A100 实数例子（52B 模型每 token KV 约 2 MB；flops/字节比 208 决定是带宽瓶颈还是计算瓶颈），最后用 FasterTransformer 实测检验预测（预测 16.8 ms，实测 22.0 ms）并解释差距。 |
| 79 | [Ring Attention Explained](https://coconut-mode.com/posts/ring-attention/) | Kilian Haefeli, Simon Guo, Bonnie Li | 图文+2 个 GIF | 未查到 | 2024-04-10 | B | 动图里 K/V 块绕 N 个设备转 N 圈，每个设备累加部分和；推出完全隐藏通信的条件 s/N ≥ F/B。因果负载不均只提了一句。 |
| 80 | [Lecture 13: Ring Attention](https://www.youtube.com/watch?v=ws7angQYIxI) | GPU MODE | 讲座 75 分钟 | 7531 播放 | 2024-04-06 | B | 讲了因果掩码下的 striped 方案和 flash decoding。 |
| 81 | [Transformer FLOPs](https://www.adamcasson.com/posts/transformer-flops) | Adam Casson | 图文+FLOPs 计算器（HF Space） | 未查到 | 2023-05-16 | B+C | 对比 OpenAI（6N）和 DeepMind 两种 FLOPs 算法；算出二次项在 13B–30B 之间降到 10% 以下，但 175B 模型在 32K 上下文时回到 31%。 |
| 82 | [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) | Horace He | 图文 | 未查到 | 未查到 | B | 计算/带宽/开销三分法，后面讲 FlashAttention、kernel 融合的人大多默认读者知道它。 |
| 83 | [GPU Glossary](https://modal.com/gpu-glossary) | Modal | 交互词典 | 未查到 | 未查到 | A | FA4 那篇文章的术语全部链到这里，相当于把背景知识外置。 |
| 84 | [How to Make LLMs Go Fast](https://vgel.me/posts/faster-inference/) | Theia Vogel | 图文 | 未查到 | 2023-12-18 | B+D | 在笔记本 CPU 上用 GPT-2 实测每种优化，朴素 0.22 tok/s，KV cache 加投机解码后 2.01 tok/s。 |

总计 84 条。

---

## 2. 每个主题目前最好的讲解

**MHA/MQA/GQA/MLA：Welch Labs 视频（#1）和 Jia-Bin Huang 视频（#2）并列。**
- Welch Labs 好在把每一步都落在同一个量上：每 token 要缓存多少数。画面上 K/V 矩阵按头数变瘦，旁边的数字跟着变。开头用 GPT-2 的真实注意力图，而不是示意图。
- Jia-Bin Huang 好在覆盖了别人跳过的两个难点。一是推理时把上投影矩阵吸收进 Q 和 O，所以 MLA 不用每次重建完整的 K/V。二是 RoPE 和这种吸收冲突，所以要 decoupled RoPE。
- 文字版首选 Raschka 的注意力变体长文（#3）。它的 KV cache 随上下文增长曲线把几种方案画在同一张图上，读者一眼看出差距在哪个长度拉开。
- 三者都是看的，不能动手。

**RoPE：Fleetwood 的 HF 博客（#9）和 3Blue1Brown × Jane Street（#8）。**
- Fleetwood 的结构最值得学：先立 5 条目标性质，然后读者亲手淘汰一个个方案。每个方案都因为一个具体、可演示的缺陷被淘汰，比如整数位置的量级把语义嵌入值压没了，这一点用 Llama 3.2 1B 的真实嵌入值演示。
- 3B1B 那期证明 RoPE 不是拍脑袋的设计。从几条对称性假设出发，用群论推出它几乎是唯一选择。
- 长度外推（PI/NTK/YaRN）最好的是 EleutherAI 的 YaRN 博客（#12），核心画面是一张对数坐标的"各维波长 vs 上下文长度"图。高频维度波长远小于上下文，不用插值；低频维度波长超过上下文，必须插值。NTK-by-parts 的分段逻辑一眼就看懂。但它是静态图，而且没有视频讲到这个深度。

**SWA：没有专门的好作品。** 现有讲解分散在 Umar Jamil 的 Mistral 视频（#16，"层数堆叠扩大感受野"讲得最清楚）和 Raschka 长文的 Gemma 3 一节（窗口大小和局部:全局比例消融）里。

**DSA/NSA/CSA：Jia-Bin Huang 的 DeepSeek V4 视频（#17）。** 它把"缩 KV"拆成两个正交方向：缩头（MQA/GQA/MLA）和缩序列（token 压缩、稀疏选择）。CSA/HCA 就是两者组合，结构感强。

**线性注意力与 Gated DeltaNet：杨松琳的 DeltaNet 三部曲（#22）+ Jia-Bin Huang 的 Linear Attention 视频（#21）。**
- 两者共用一个核心讲法："状态矩阵 S 是一个在线回归器"。线性注意力是线性损失下的梯度步，delta rule 是 MSE 损失下的梯度步。一下子解释了为什么 DeltaNet 检索更准：它会擦除旧关联，线性注意力只能叠加。
- 杨松琳还用 MQAR 和 MAD 的数字说明代价：DeltaNet 的 memorize 和 compress 偏弱。

**Mamba/SSM：Algorithmic Simplicity（#24）和 Goomba Lab 的 SSD 系列（#28）。**
- 前者完全绕开连续时间状态空间理论，从线性 RNN 一路推到 Mamba。对"懂编程和一点线代"的读者最友好。
- 后者把 SSM 和注意力统一成同一个下三角矩阵 M = L∘CBᵀ，是理解"混合模型为什么能混"的钥匙。

**SwiGLU / RMSNorm：没有好的独立作品。** StatQuest（#30）讲了激活函数的来历，但没讲门控 MLP 为什么要多一个矩阵、参数量怎么配平（8/3 倍隐藏维度）。最有说服力的仍是 Stanford CS336 第 3 讲（#31）：每个设计选择都对比各模型做法并给证据。

**MoE：解释机制看 Jia-Bin Huang（#32），看真实行为用 MoEXViz（#35），讲训练实践看 HF MoE Handbook（#34）。**
- Jia-Bin Huang 把 DeepSeekMoE 的每个改动挂在"负载均衡"这一条主线上：细粒度专家、共享专家、无辅助损失均衡。
- MoEXViz 是唯一一个用真实路由数据的交互工具：选 DeepSeekMoE-16B，输入提示词，逐层看每个 token 选了哪些专家。
- HF MoE Handbook 有"症状→信号→原因"的排查表，以及 bf16 让路由翻转这种小模拟。

**ViT：没有新的好作品。** 高播放的 DeepFindr（#36，2023 年）只讲怎么算。没有人把 ViT 放进现代 VLM（动态分辨率、2D RoPE、视觉 token 压缩）的语境里讲。

**按模型的架构解读：Raschka 的长文加 Gallery（#38、#40）。** 详见第 4 节。

**KV cache：Sam Rose 的 Prompt caching（#49）。** 切入点是读者已有的经验："API 账单上缓存 token 便宜 10 倍"，然后倒推到 KV cache。动画只喂最新 token，把新行追加到缓存矩阵，读者能看到"只多算一行"。

**FlashAttention：入门看 Jia-Bin Huang（#50）或 DataMListic（#52），推导看 Umar Jamil（#51），新版本看 Tri Dao 的 FA3 博客（#53）和 Modal 的 FA4 逆向（#54）。**
- DataMListic 的章节标题本身就是一条完整论证链："分母需要整行→平移相互抵消→合并两块"，这正是 online softmax 的核心。
- FA3 博客给出逐项优化的 TFLOPS 阶梯，每个优化贡献多少一目了然。
- Modal 的"一个 tile 的一生"把 warp 专精讲成流水线，配 CPU 和 GPU 异步模型的对比。

**PagedAttention / continuous batching：Jia-Bin Huang 的 LLM Serving 视频（#59）和 HF 的 Continuous batching 博客（#60）。** HF 那篇的叙事是"每节修补上一节暴露的浪费"，所有图共用同一种注意力掩码网格，读者不用切换视觉语言。

**RadixAttention / 分层缓存：只有 LMSYS 官方博客（#61、#62）。** 九格静态图已经很清楚，但没有可以自己发请求、看树怎么长和怎么被淘汰的交互版本。

**投机解码：视频看 Jia-Bin Huang（#67），对比图看 EAGLE 项目页（#69），交互看 SpecDecode Lab（#71）。** EAGLE 那张"链/笛卡尔积树/稀疏树"三栏对比图，加上"I am begin"这个反例，是讲 Medusa 和 EAGLE 差别最省字的方式。

**量化：Sam Rose 的 Quantization from the ground up（#73），优势明显。** 位级浮点控件可以拖到下一个可表示值，看精度怎么变；"2+2 is" 下一个词的分布随量化级别变化，并显示 KL；作者还自己测了一个模型。目前没有同等质量的视频。

**并行与 Ring Attention：Ultra-Scale Playbook（#76）。** 显存计算器加 4000 多次实测，章节按"放不下→加一种并行→出现新瓶颈"推进，是按问题组织而不是按技术罗列。Ring Attention 单篇最好的是 Coconut Mode（#79），K/V 块绕环转的 GIF 加上隐藏通信条件的推导。

---

## 3. 内容空白

### 3.1 整体判断

- **讲具体模块和工程技术的交互式作品很少，热度也低。** GitHub 搜 FlashAttention、RoPE、MoE、Mamba、投机解码、PagedAttention 的可视化，找到的项目几乎都是 0–20 星，而且好几个注明是 AI 生成的（#56、#71）。高热度的交互作品集中在两类：通用 Transformer（poloclub Transformer Explainer 9210 星，已调研过）和训练基础设施长文（Ultra-Scale Playbook 4151 赞、Smol Playbook 3405 赞）。
- **视频有，但多数停在 A 级。** 每个主题都有几十个 YouTube 视频，绝大多数是 5–10 分钟的"X Explained"，几百播放，讲怎么算就结束。能稳定做到 B+C 的频道只有少数几个：Jia-Bin Huang、Welch Labs、Umar Jamil、Algorithmic Simplicity、Efficient NLP。
- **有对比、有消融的内容都是文字。** 讲"为什么选这个、和替代方案比代价多少"的作品基本是图文：Raschka、Smol Playbook、HF MoE Handbook、杨松琳、EleutherAI。数字在论文表格里，没有变成能拖动的东西。

### 3.2 缺交互式讲解的主题（按空白程度排序）

1. **MLA 的矩阵吸收和 decoupled RoPE。** 只有视频（#1、#2）。没有交互工具让读者调 latent 维度、头数、RoPE 维度，看每 token 缓存量和计算量怎么变，或者亲手验证"吸收后结果相等"。
2. **RoPE 的频率谱和长度外推。** 没有可交互的 RoPE 可视化，GitHub 上只有 3 星的仓库。理想的交互：拖动位置 m，看每对维度以不同角速度旋转；拖动外推倍数 s，切换 PI/NTK/YaRN，看哪些维度被插值、哪些不动、注意力分数随距离怎么衰减。EleutherAI 的波长图（#12）是现成的设计起点，但它是静态的。
3. **SWA 和混合局部/全局层。** 没有任何专门作品。适合做的交互：调窗口大小和层数，看感受野怎么随层扩大；调局部:全局比例（Gemma 2 是 1:1、窗口 4096，Gemma 3 是 5:1、窗口 1024），看 KV cache 和"最远能看到多远"。
4. **DSA / NSA / CSA 的 token 选择。** 只有视频。没有交互让读者看 lightning indexer 给每个历史 token 打分、选 top-k（代码里 k=2048），再和固定滑窗对比"选中了哪些"。
5. **线性注意力、DeltaNet、GDN 的状态更新。** 完全没有交互。可做的交互：一个 d×d 状态矩阵，逐步写入键值对，对比线性注意力（只叠加）和 delta rule（先擦再写）在第 d+1 个键时检索误差的差别。杨松琳的"记忆过载"论证天然适合做成可操作的演示。
6. **Mamba 的选择性和 SSD 对偶。** 交互空白。可做的：拖动 Δ 看"记住旧状态 vs 吸收当前输入"；同一个下三角矩阵 M 切换"按行递归算"和"按矩阵一次算"两种视图。
7. **SwiGLU、RMSNorm、Pre/Post-Norm、QK-Norm。** 视频和交互都很弱。这类"小设计"最适合用消融数据讲（比如 OLMo 2 的稳定性曲线、Smol Playbook 的 1B 消融），但没人把消融曲线做成可切换的交互。
8. **ViT 和现代视觉编码器。** 没有新作品讲动态分辨率、2D RoPE、视觉 token 合并在 VLM 里的作用。
9. **FlashAttention 各版本。** 唯一的交互工具（#56）是 AI 生成的、0 星，只演示 FA1 的分块。FA2 的并行划分、FA3 的 pingpong 和 warpgroup 重叠、FA4 的 warp 角色流水线都只有静态图或讲座。适合做"一个 tile 的一生"的可单步交互版。
10. **RadixAttention 和分层 KV cache（HiCache、Mooncake、LMCache）。** 只有官方博客的静态图。没有交互让读者发多轮对话请求，看基数树插入、分裂、命中、LRU 淘汰，以及 GPU→CPU→存储之间的预取和写回。
11. **投机解码的树结构。** SpecDecode Lab（#71）只有通用的树和合成数据，没有区分 Medusa（笛卡尔积树）、EAGLE（特征层草稿）、EAGLE-2（动态树）、MTP 的交互；没有用真实模型的接受率。
12. **MoE 的专家并行和 all-to-all 通信。** MoEXViz 只看路由结果。没有交互展示 token 分发到不同 GPU、负载不均让最慢的卡拖住整步。HF MoE Handbook 有实测数字，但没有可视化。
13. **量化方法本身（GPTQ、AWQ、SmoothQuant、FP8/FP4 训练）。** Sam Rose 只讲到分块 round-to-nearest。GPTQ"把误差分摊给相关权重"、AWQ"按激活保护显著通道"、SmoothQuant"把激活难度转移给权重"都没有交互讲解。

### 3.3 缺好视频的主题

- RoPE 长度外推（PI/NTK/YaRN）：只有一个 3 分钟的视频（#15）。
- SWA 和局部/全局混合：没有专门的高质量视频。
- RadixAttention / 前缀缓存：只有几百播放的小视频。
- KV cache 分层存储和卸载：只有会议报告（#63）。
- Ring Attention 和上下文并行：只有 GPU MODE 讲座（#80）。
- ViT 在现代 VLM 里的变化：没有。

---

## 4. 按模型组织的作品是怎么组织的

### 4.1 Raschka：The Big LLM Architecture Comparison（#38）

**结构是一个模型一节，模块挂在首次出现的模型下。** 23 个编号节，每节一个模型或模型家族。节内的小节是模块，比如 DeepSeek V3 下有 1.1 MLA、1.2 MoE；OLMo 2 下有归一化位置、QK-Norm；Gemma 3 下有 SWA。

- 一个模块在第一次出现的模型里讲透，之后的模型只回指。所以 DeepSeek V3 一节最长：视频版占 87 分钟里的 23 分钟。后面的模型越来越短，有的只有一段。
- 后加的模型（gpt-oss、Grok 2.5、Kimi K2 Thinking、Qwen3-Next、Gemma 4 等）直接续在后面，按加入时间排，所以编号和发布时间不完全一致。第 22 节甚至只放了一个指向另一篇文章的链接。

**横向对比的手段：**
- 主要手段是**两两并排的架构框图**：Llama 3 vs OLMo 2、DeepSeek V3 vs Llama 4 Maverick、Qwen3 0.6B vs Llama 3 1B、gpt-oss vs Qwen3、Qwen3-Next vs Kimi Linear、DeepSeek V3 vs Mistral 3 Large、Gemma 3 vs Gemma 4。
- 正文给具体配置数字，比如 DeepSeek V3 有 256 个专家、激活 9 个；gpt-oss 嵌入维度 2880，Qwen3 是 2048。
- 用自己的从零实现测了 Qwen3 0.6B vs Llama 3 1B 的显存和吞吐（A100）。
- **没有汇总对比表。** 表格只出现在论文截图里。
- 有"为什么"的地方引论文消融：DeepSeek-V2 的 MHA/GQA/MLA、Gemma 3 的 SWA 窗口、Gemma 2 的宽度 vs 深度（52.0 vs 50.8）。团队没给理由时，作者明确标注是推测，比如 Qwen3 为什么去掉共享专家；后来还补上了 Qwen 开发者林俊旸的回复（"No straight answer to this question honestly"）。

**范围限定写得很明确：** 只讲架构，不讲 benchmark、训练和数据；多模态模型只讲文本部分。作者原话："If I were to include training details and evaluations, this article would grow way out of scope and length."

**读者反馈：** 页面显示 2089 赞、107 评论（Substack，未逐条读评论；YouTube 评论由另一个 agent 负责）。从可见内容看到的反馈形式有三种：开发者回复被作者补进正文（Qwen3 共享专家）；读者在评论里问分类问题（注意力变体那篇里有人对"hybrid"的归类困惑，作者回复）；纠错走 GitHub issue。本次抓取能观察到的结构问题：长文持续追加后，节号的交叉引用出错了，第 22 节说 Trinity 和 GLM-5 在第 19、20 节，实际是第 20、21 节。

### 4.2 Raschka 的配套形式

- **LLM Architecture Gallery（#40）：一个模型一张卡片，字段统一。** 这是对长文"没有汇总表"的补救。132 个模型，每张卡片同样的字段：规模（总/激活参数）、上下文、词表、许可证、发布日期、解码器类型、注意力类型、层组合、每 token KV cache（bf16，并标"很低～很高"）、关键细节，再链到 config.json、技术报告和相关概念页。
  - 横向对比靠三样东西：按架构类型（Dense/MoE/Hybrid/Recurrent）、公司、规模、发布时间筛选；任选两个模型的 Architecture diff；共用同一套 KV 字节数的显存计算器。
  - 有 changelog 和 RSS，2026 年 10–11 月每周都在加模型。
- **按家族的版本 diff 文章：** 比如 DeepSeek V3→V3.2（#41），按时间线写，每个版本只讲相对上一版改了什么。
- **按模块的文章：** 比如注意力变体（#3），每个变体一节，节内列"哪些模型在用"并链回 Gallery 卡片。这等于把长文按模块重新切了一遍。

**组织方式小结：** Raschka 实际上用了三种切法，分开发布。长文按模型，Gallery 按模型但字段统一、可筛选和比较，专题文章按模块。三者互相链接。

### 4.3 其他按模型组织的作品

- **Smol Training Playbook（#46）：先模型对比表，再按模块消融。** 架构一章开头一张大表，行是模型（DeepSeek LLM、V2、V3、MiniMax-01、Kimi K2、OLMo 2、SmolLM3），列是注意力、位置编码、精度、初始化、优化器、LR 调度、批大小。然后不再按模型讲，而是**按模块**（注意力、嵌入共享、位置编码、稳定性、MoE、混合模型）在自己的 1B 基线上逐项消融，配置公开。它直接引用 Raschka 的长文作为"模型怎么不同"的参考，自己负责"差异有多大影响"。
- **HF MoE Handbook（#34）：每个话题开头一张"当前开源模型怎么选"的表。** 数据来自 config 和建模代码，然后讲机制、模拟、源码、指标、建议。模型只出现在对比表里，正文按设计维度组织。
- **YouTube 上的单模型视频**（DeepSeek V4 #19、#42，Kimi K3 #43，Qwen3 #45）：都是一个模型一期，按"这个模型的几个新模块"排章节。基本不和其他模型对比，热度主要来自新模型发布的时机。例如 AI Search 的 DeepSeek V4 视频有 59.9 万播放，但同频道的深度一般。
- **Stanford CS336 第 3 讲（#31）：完全按设计选择组织。** 每个选择（norm 位置、门控 MLP、去 bias、位置编码、超参比例、串行/并行块）下面列各模型的做法和证据，这是"模块一页、模型作为证据横向排列"的典型做法。

### 4.4 对 llm-unpacked 的启示

- **"一个模型一页"和"一个模块一页"各有缺陷，现有作品都是两种都做、互相链接。** 按模型写，读者容易读到"这个模型用了 A、B、C"就结束，不知道 A 为什么比 A' 好。按模块写，读者不知道哪些模型在用、组合起来是什么样。Raschka 的三件套（长文 + Gallery + 专题）和 Smol Playbook 的"表 + 消融"都是这么解决的。
- **统一字段 + 可筛选的模型卡，是横向对比最有效的形式。** Gallery 里"每 token KV cache"这一列把 MHA/GQA/MLA/SWA/混合注意力的差别变成了一个可排序的数字。模块页讲原理，模型卡给数字，两边互链。
- **"为什么"的证据来自消融，而消融数据目前只以静态图表存在。** 把 DeepSeek-V2 的 MLA 消融、Gemma 3 的窗口消融、Smol Playbook 的 1B 消融做成能切换、能对比的交互，现有作品里没人做。
- **长期追加会让编号和交叉引用失效**（Raschka 第 22 节的错误）。如果按模型持续更新，用稳定的锚点和自动生成的索引，比手写"见第 N 节"可靠。
