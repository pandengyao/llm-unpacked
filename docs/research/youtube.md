# YouTube 观众反应调研：LLM 原理讲解视频

调研日期：2026-11-24。数据来自 YouTube 页面（播放、点赞、章节）和热门评论接口。评论点赞数是抓取当时的值，YouTube 对 1000 以上的数字取整（如 1.1K）。评论只当数据看，下文引用保留英文原文，括号里是点赞数和所在视频。

口径说明：
- 共收录 102 条视频。播放量前 25 的视频都取了详情和热门评论（3B1B 第 1～7 章及 LLM 短片、Karpathy 全部主要视频、Welch Labs 的 AlexNet / scaling / MLA、StatQuest Transformer、Stanford CS25 / CS336 / CME295 第 1 讲、3B1B 信息论第 1 集、DeepSeek R1 grandma 等）。另外对约 40 条中小播放的技术视频取了评论。
- 没取到评论的：Jane Street 的 3B1B 位置编码讲座（k86eUj4hgdc，评论入口未查到，点赞也未查到）、AMD 的 SGLang 讲座（Ny4xxErgFgQ，评论入口未查到）。
- 3B1B 的扩散模型客座视频（iv-5mZ_9CPY，228 万播放）播放量能进前 25，但主题是图像生成，不在网站范围内，没有放进总表。
- 搜 “transformers explained” 时排前面的 The Engineering Mindset（382 万播放）讲的是电力变压器，已排除。
- “赞/播”是点赞数除以播放数。同一频道内比较有意义，跨频道比较受受众规模影响（大众向长视频普遍偏低）。

## 1. 视频总表

讲法分类：动画（3B1B 风格或 Manim）、白板（含 IBM 灯板）、代码实操、论文精读、幻灯片、课堂讲座、口播。

### 入门与总览（LLM 整体）

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [Large Language Models explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs) | 3Blue1Brown | 2024-11-20 | 7 | 8,728,101 | 205,502 | 2.35% | LLM 总览 | 动画 |
| [Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) | Andrej Karpathy | 2025-02-05 | 211 | 10,887,819 | 143,722 | 1.32% | LLM 全流程（预训练到后训练） | 白板+屏幕演示 |
| [[1hr Talk] Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) | Andrej Karpathy | 2023-11-22 | 59 | 4,413,132 | 106,263 | 2.41% | LLM 总览 | 幻灯片演讲 |
| [How I use LLMs](https://www.youtube.com/watch?v=EWvNQjAaOHw) | Andrej Karpathy | 2025-02-27 | 131 | 2,978,077 | 70,763 | 2.38% | LLM 使用 | 屏幕演示 |
| [AI can't cross this line and we don't know why.](https://www.youtube.com/watch?v=5eqRuVp65eY) | Welch Labs | 2024-09-13 | 24 | 2,531,610 | 55,997 | 2.21% | Scaling law | 动画 |
| [Visualizing transformers and attention (TNG Big Tech Day '24)](https://www.youtube.com/watch?v=KJtZARuO3JY) | Grant Sanderson | 2024-11-20 | 57 | 1,493,015 | 36,686 | 2.46% | Transformer 总览 | 演讲+动画 |
| [Stanford CS25 V2: Introduction to Transformers w/ Andrej Karpathy](https://www.youtube.com/watch?v=XfpMkf4rD6E) | Stanford Online | 2023-05-19 | 71 | 1,067,652 | 19,284 | 1.81% | Transformer 总览 | 课堂讲座 |
| [Stanford CME295 Lecture 1 - Transformers (Autumn 2026)](https://www.youtube.com/watch?v=114i2Kz-LZA) | Stanford Online | 2026-09-28 | 104 | 1,043,492 | 11,964 | 1.15% | Transformer 总览 | 课堂幻灯片 |
| [Stanford CS336 Lecture 1: Overview and Tokenization (2025)](https://www.youtube.com/watch?v=SQ3fZ1sAqXI) | Stanford Online | 2025-04-24 | 78 | 812,360 | 9,445 | 1.16% | 课程总览+tokenizer | 课堂+可执行讲义 |
| [Stanford CS336 Lecture 1: Overview, Tokenization (2026)](https://www.youtube.com/watch?v=JuoVZkPBiKk) | Stanford Online | 2026-04-14 | 79 | 416,652 | 5,734 | 1.38% | 课程总览+tokenizer | 课堂+可执行讲义 |
| [Large Language Models in Five Formulas](https://www.youtube.com/watch?v=KCXDr-UOb9A) | Sasha Rush | 2024-01-30 | 58 | 42,595 | 1,370 | 3.22% | LLM 总览（公式线索） | 幻灯片 |

### Transformer、Attention、MLP

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [Transformers, the tech behind LLMs (Deep Learning Ch5)](https://www.youtube.com/watch?v=wjZofJX0v4M) | 3Blue1Brown | 2024-04-01 | 27 | 11,752,432 | 240,114 | 2.04% | Transformer、embedding、softmax | 动画 |
| [Attention in transformers, step-by-step (Deep Learning Ch6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) | 3Blue1Brown | 2024-04-07 | 26 | 4,985,494 | 93,502 | 1.88% | Attention、MHA | 动画 |
| [How might LLMs store facts (Deep Learning Ch7)](https://www.youtube.com/watch?v=9-Jl0dxWQs8) | 3Blue1Brown | 2024-08-31 | 22 | 2,367,956 | 54,105 | 2.28% | MLP、ReLU、superposition | 动画 |
| [Let's build GPT: from scratch, in code, spelled out.](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Andrej Karpathy | 2023-01-17 | 116 | 8,382,343 | 173,269 | 2.07% | GPT 实现 | 代码实操 |
| [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) | Andrej Karpathy | 2024-06-09 | 241 | 1,248,050 | 33,091 | 2.65% | GPT-2 复现、训练工程 | 代码实操 |
| [Transformer Neural Networks, ChatGPT's foundation, Clearly Explained!!!](https://www.youtube.com/watch?v=zxQyTK8quyY) | StatQuest | 2023-07-23 | 36 | 1,229,206 | 26,985 | 2.20% | Transformer | 手绘动画+小数例 |
| [Decoder-Only Transformers, ChatGPTs specific Transformer](https://www.youtube.com/watch?v=bQ5BoolX9Ag) | StatQuest | 2023-08-27 | 36 | 251,224 | 5,503 | 2.19% | Decoder-only | 手绘动画+小数例 |
| [Attention for Neural Networks, Clearly Explained!!!](https://www.youtube.com/watch?v=PSs6nxngL6k) | StatQuest | 2023-06-04 | 15 | 485,904 | 8,730 | 1.80% | Attention（seq2seq） | 手绘动画+小数例 |
| [Attention Is All You Need](https://www.youtube.com/watch?v=iDulhoQ2pro) | Yannic Kilcher | 2017-11-28 | 27 | 818,012 | 17,617 | 2.15% | Transformer 论文 | 论文精读 |
| [Attention is all you need (Transformer) - Model explanation (including math)](https://www.youtube.com/watch?v=bCz4OMemCcA) | Umar Jamil | 2023-05-28 | 58 | 816,562 | 21,155 | 2.59% | Transformer | 幻灯片+公式 |
| [Coding a Transformer from scratch on PyTorch](https://www.youtube.com/watch?v=ISNdQcPhsts) | Umar Jamil | 2023-05-25 | 179 | 413,491 | 9,487 | 2.29% | Transformer 实现 | 代码实操 |
| [I Visualised Attention in Transformers](https://www.youtube.com/watch?v=RNF0FvRjGZk) | Gal Lahat | 2025-06-30 | 13 | 437,117 | 12,870 | 2.94% | QKV | 动画 |
| [The math behind Attention: Keys, Queries, and Values matrices](https://www.youtube.com/watch?v=UPtG_38Oq8o) | Luis Serrano Academy | 2023-08-31 | 36 | 400,360 | 11,247 | 2.81% | QKV | 幻灯片+几何动画 |
| [The Attention Mechanism in Large Language Models](https://www.youtube.com/watch?v=OxCpWwDCDFQ) | Luis Serrano Academy | 2023-07-25 | 21 | 154,501 | 5,132 | 3.32% | Attention | 幻灯片+几何动画 |
| [Keys, Queries, and Values: The celestial mechanics of attention](https://www.youtube.com/watch?v=RFdb2rKAqFw) | Luis Serrano Academy | 2025-02-18 | 51 | 87,620 | 2,516 | 2.87% | QKV | 幻灯片+几何动画 |
| [Self-Attention Explained: How Transformers Actually Work](https://www.youtube.com/watch?v=vkhPtpUiLd8) | Visual AI | 2026-04-26 | 13 | 173,929 | 4,468 | 2.57% | Self-attention | 动画 |
| [Transformers explained / The architecture behind LLMs](https://www.youtube.com/watch?v=ec9IQMiJBhs) | AI Coffee Break with Letitia | 2024-01-21 | 19 | 42,322 | 1,606 | 3.79% | Transformer | 动画+口播 |

### Tokenizer 与 Embedding

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | Andrej Karpathy | 2024-02-20 | 133 | 1,276,528 | 29,936 | 2.35% | BPE tokenizer | 代码实操 |
| [Word Embedding and Word2Vec, Clearly Explained!!!](https://www.youtube.com/watch?v=viZrOnJclY0) | StatQuest | 2023-03-12 | 16 | 627,812 | 13,807 | 2.20% | Embedding | 手绘动画+小数例 |

### 位置编码（RoPE）

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [Positional embeddings in transformers EXPLAINED](https://www.youtube.com/watch?v=1biZfFLPRSY) | AI Coffee Break with Letitia | 2021-07-12 | 9 | 98,295 | 3,368 | 3.43% | 正弦位置编码 | 动画+口播 |
| [Rotary Positional Embeddings: Combining Absolute and Relative](https://www.youtube.com/watch?v=o29P0Kpobz0) | Efficient NLP | 2023-08-08 | 11 | 88,925 | 3,368 | 3.79% | RoPE | 动画+公式 |
| [RoPE (Rotary positional embeddings) explained](https://www.youtube.com/watch?v=GQPOtyITy54) | DeepLearning Hero | 2023-08-02 | 14 | 67,738 | 1,616 | 2.39% | RoPE | Manim 动画 |
| [How Rotary Position Embedding Supercharges Modern LLMs [RoPE]](https://www.youtube.com/watch?v=SMBkImDWOyQ) | Jia-Bin Huang | 2024-10-19 | 13 | 40,746 | 1,610 | 3.95% | RoPE、长上下文外推 | 动画+公式 |
| [Give me 30 min, I will make RoPE click forever](https://www.youtube.com/watch?v=hCzJo4ui1P8) | Zachary Huang | 2025-11-30 | 29 | 10,635 | 383 | 3.60% | RoPE | 幻灯片+代码 |
| [Positional Encodings and Group Theory / 3Blue1Brown and Alok Puranik](https://www.youtube.com/watch?v=k86eUj4hgdc) | Jane Street | 2026-08-26 | 76 | 403,635 | 未查到 | 未查到 | 位置编码与群论 | 讲座 |

### KV cache 与注意力变体（MQA、GQA、MLA、DSA、CSA）

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [How DeepSeek Rewrote the Transformer [MLA]](https://www.youtube.com/watch?v=0VLAoVGf_74) | Welch Labs | 2025-03-05 | 18 | 1,020,897 | 40,681 | 3.98% | KV cache、MLA | 动画（纸艺+3D 矩阵） |
| [How Attention Got So Efficient [GQA/MLA/DSA]](https://www.youtube.com/watch?v=Y-o545eYjXM) | Jia-Bin Huang | 2025-11-26 | 29 | 126,165 | 4,869 | 3.86% | MQA、GQA、MLA、DSA | Manim 动画+公式 |
| [Multi-Head Latent Attention From Scratch](https://www.youtube.com/watch?v=NlDQUj1olXM) | Vizuara | 2025-04-15 | 61 | 106,996 | 2,068 | 1.93% | MLA | 白板 |
| [The KV Cache: Memory Usage in Transformers](https://www.youtube.com/watch?v=80bIUggRJf4) | Efficient NLP | 2023-07-21 | 8 | 154,818 | 6,632 | 4.28% | KV cache | 动画 |
| [How KV Cache Speeds Up LLMs for Faster AI Models on GPUs](https://www.youtube.com/watch?v=o0gkdZBtwEg) | IBM Technology | 2026-06-30 | 11 | 256,032 | 5,459 | 2.13% | KV cache、PagedAttention | 白板（灯板） |
| [Give Me 20 Minutes, and the KV Cache Will Click Forever](https://www.youtube.com/watch?v=C_RnEVRvq7Y) | Zachary Huang | 2026-09-14 | 20 | 23,927 | 309 | 1.29% | KV cache | 幻灯片+代码 |
| [LLaMA explained: KV-Cache, RoPE, RMS Norm, GQA, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) | Umar Jamil | 2023-08-24 | 70 | 132,628 | 3,504 | 2.64% | LLaMA 组件 | 幻灯片+公式 |
| [DeepSeek Splits the Transformer in Two. Here's Why.](https://www.youtube.com/watch?v=qkngB1Q46CY) | Jia-Bin Huang | 2026-09-30 | 16 | 38,775 | 500 | 1.29% | CSA、SWA、跨层 KV 共享 | Manim 动画 |
| [The insane engineering of Deepseek V4](https://www.youtube.com/watch?v=XJUpuOBpT-4) | AI Search | 2026-04-30 | 29 | 598,812 | 18,509 | 3.09% | CSA、HCA、SWA、mHC | 论文图解说 |

### FlashAttention

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [How FlashAttention Accelerates Generative AI Revolution](https://www.youtube.com/watch?v=gBMO1JZav44) | Jia-Bin Huang | 2024-10-27 | 11 | 44,067 | 1,847 | 4.19% | FlashAttention、online softmax | 动画 |
| [Flash Attention derived and coded from first principles with Triton](https://www.youtube.com/watch?v=zy8ChVd_oTM) | Umar Jamil | 2024-11-13 | 458 | 112,064 | 2,394 | 2.14% | FlashAttention | 白板推导+Triton 代码 |
| [FlashAttention - Tri Dao / Stanford MLSys #67](https://www.youtube.com/watch?v=gMOAud7hZg4) | Stanford MLSys Seminars | 2023-01-11 | 58 | 45,945 | 1,061 | 2.31% | FlashAttention | 作者讲座 |

### MoE

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [A Visual Guide to Mixture of Experts (MoE) in LLMs](https://www.youtube.com/watch?v=sOPDGQjFcuM) | Maarten Grootendorst | 2024-11-18 | 19 | 78,569 | 2,541 | 3.23% | MoE | 插图+口播 |
| [Stanford CS336 Lecture 4: Mixture of experts](https://www.youtube.com/watch?v=LPv1KfUXLCo) | Stanford Online | 2025-04-24 | 82 | 88,445 | 1,043 | 1.18% | MoE | 课堂 |
| [Mixture of Experts (MoE), Visually Explained](https://www.youtube.com/watch?v=0QQlYR1r6pQ) | Jia-Bin Huang | 2026-02-08 | 31 | 57,332 | 1,957 | 3.41% | MoE、路由、负载均衡 | Manim 动画 |
| [Mixture of Experts: How LLMs get bigger without getting slower](https://www.youtube.com/watch?v=7yR5ScbK1qk) | Julia Turc | 2025-04-23 | 26 | 40,527 | 1,913 | 4.72% | MoE 历史 | 论文精读+Colab |

### 线性注意力与状态空间模型（Mamba、DeltaNet、GDN）

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [MAMBA from Scratch: Neural Nets Better and Faster than Transformers](https://www.youtube.com/watch?v=N6Piou4oYx8) | Algorithmic Simplicity | 2024-04-30 | 31 | 328,568 | 9,896 | 3.01% | Mamba（线性 RNN 视角） | 动画 |
| [Mamba: Linear-Time Sequence Modeling (Paper Explained)](https://www.youtube.com/watch?v=9dSkvxS2EB0) | Yannic Kilcher | 2023-12-24 | 40 | 180,145 | 3,706 | 2.06% | Mamba | 论文精读 |
| [MAMBA and State Space Models explained](https://www.youtube.com/watch?v=vrF3MtGwD0Y) | AI Coffee Break with Letitia | 2024-02-17 | 22 | 100,843 | 3,186 | 3.16% | SSM、Mamba | 动画+口播 |
| [Mamba and S4 Explained: Architecture, Parallel Scan, Kernel Fusion](https://www.youtube.com/watch?v=8Q_tqwpTpVU) | Umar Jamil | 2024-01-06 | 74 | 69,642 | 2,358 | 3.39% | SSM、Mamba | 幻灯片+公式 |
| [Beyond Softmax - Linear Attention](https://www.youtube.com/watch?v=pUCWwGR5WmQ) | Jia-Bin Huang | 2026-01-17 | 34 | 57,726 | 2,250 | 3.90% | 线性注意力、DeltaNet、门控 | Manim 动画+公式 |

### 投机解码

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [This Simple Trick Made ALL LLMs 2x Faster](https://www.youtube.com/watch?v=4Ij9YOyrNdM) | bycloud | 2026-04-01 | 12 | 45,717 | 2,008 | 4.39% | 投机解码 | 论文图解说 |
| [Faster LLMs: Accelerate Inference with Speculative Decoding](https://www.youtube.com/watch?v=VkWlLSTdHs8) | IBM Technology | 2025-06-04 | 9 | 42,300 | 1,072 | 2.53% | 投机解码 | 白板（灯板） |
| [Speculative Decoding: When Two LLMs are Faster than One](https://www.youtube.com/watch?v=S-8yr_RibJ4) | Efficient NLP | 2023-10-12 | 12 | 39,415 | 1,738 | 4.41% | 投机解码、拒绝采样 | 动画+公式 |
| [How LLMs Get Faster Without Changing Their Outputs / Speculative Decoding](https://www.youtube.com/watch?v=l8gWQlrVOKQ) | Jia-Bin Huang | 2026-08-28 | 24 | 33,112 | 473 | 1.43% | 投机解码、Medusa、EAGLE、DFlash | Manim 动画 |

### 推理服务工程（vLLM、SGLang）

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [Fast LLM Serving with vLLM and PagedAttention](https://www.youtube.com/watch?v=5ZlavKF_98U) | Anyscale | 2023-10-12 | 32 | 87,066 | 1,660 | 1.91% | PagedAttention | 作者讲座 |
| [PagedAttention: Behind vLLM's Insane Speed](https://www.youtube.com/watch?v=6uPnLkCiy5g) | Tales Of Tensors | 2025-12-14 | 6 | 16,371 | 485 | 2.96% | PagedAttention | 动画 |
| [How LLM Serving Actually Works](https://www.youtube.com/watch?v=T4SRu-trimA) | Jia-Bin Huang | 2026-11-01 | 41 | 15,977 | 389 | 2.43% | 调度、PagedAttention、RadixAttention、HiCache | Manim 动画 |
| [Efficient LLM Inference with SGLang, Lianmin Zheng](https://www.youtube.com/watch?v=Ny4xxErgFgQ) | AMD Developer Central | 2024-12-18 | 24 | 8,518 | 199 | 2.34% | SGLang、RadixAttention | 作者讲座 |

### 量化

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [Optimize Your AI - Quantization Explained](https://www.youtube.com/watch?v=K75j8MkwgJ0) | Matt Williams | 2024-12-27 | 12 | 561,016 | 17,687 | 3.15% | 量化（Ollama 实用） | 口播+终端 |
| [What Is Quantization? How AI Models Get Smaller & Faster](https://www.youtube.com/watch?v=mmns33BsBcY) | IBM Technology | 2026-10-29 | 8 | 350,188 | 3,473 | 0.99% | 量化 | 白板（灯板） |
| [How LLMs survive in low precision / Quantization Fundamentals](https://www.youtube.com/watch?v=qoQJq5UwV1c) | Julia Turc | 2025-05-17 | 20 | 88,122 | 3,507 | 3.98% | 量化原理 | 动画+口播 |

### ViT

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [An Image is Worth 16x16 Words (Paper Explained)](https://www.youtube.com/watch?v=TrdevFK_am4) | Yannic Kilcher | 2020-10-04 | 29 | 401,028 | 10,391 | 2.59% | ViT | 论文精读 |
| [Vision Transformer Quick Guide - Theory and Code in (almost) 15 min](https://www.youtube.com/watch?v=j3VNqtJUoz0) | DeepFindr | 2023-07-04 | 16 | 219,704 | 5,093 | 2.32% | ViT | 讲解+代码 |
| [Why are Transformers replacing CNNs?](https://www.youtube.com/watch?v=KnCRTP11p5U) | Julia Turc | 2025-12-01 | 16 | 218,400 | 9,812 | 4.49% | ViT 与 CNN 归纳偏置 | 动画 |

### 后训练（RLHF、DPO、GRPO）

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [DeepSeek R1 Explained to your grandma](https://www.youtube.com/watch?v=kv8frWeKoeo) | AI with Alex | 2025-01-22 | 8 | 1,291,915 | 35,735 | 2.77% | R1、GRPO、蒸馏 | 白板 |
| [[GRPO Explained] DeepSeekMath](https://www.youtube.com/watch?v=bAWV_yrqx4w) | Yannic Kilcher | 2025-01-26 | 69 | 176,884 | 4,639 | 2.62% | GRPO | 论文精读 |
| [Reinforcement Learning with Human Feedback (RLHF), Clearly Explained!!!](https://www.youtube.com/watch?v=qPN_XZcJf_s) | StatQuest | 2025-05-04 | 18 | 85,688 | 1,922 | 2.24% | RLHF | 手绘动画+小数例 |
| [RLHF explained with math derivations and the PyTorch code](https://www.youtube.com/watch?v=qGyFrqc34yc) | Umar Jamil | 2024-02-26 | 135 | 80,464 | 2,171 | 2.70% | RLHF、PPO | 幻灯片+代码 |
| [DeepSeek's GRPO (Group Relative Policy Optimization)](https://www.youtube.com/watch?v=xT4jxQUl0X8) | Julia Turc | 2025-03-18 | 23 | 66,498 | 2,548 | 3.83% | GRPO | 动画+口播 |
| [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://www.youtube.com/watch?v=XZLc09hkMwA) | AI Coffee Break with Letitia | 2023-12-22 | 8 | 45,251 | 1,497 | 3.31% | DPO | 动画+口播 |
| [Direct Preference Optimization (DPO) explained](https://www.youtube.com/watch?v=hvGa5Mba4c8) | Umar Jamil | 2024-04-13 | 48 | 41,326 | 1,303 | 3.15% | DPO | 幻灯片+公式 |
| [Direct Preference Optimization (DPO)](https://www.youtube.com/watch?v=k2pD3k1485A) | Luis Serrano Academy | 2024-06-21 | 21 | 40,626 | 1,088 | 2.68% | DPO | 幻灯片 |

### 热门模型（DeepSeek、Qwen、Kimi 等）

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [DeepSeek's Insane Architecture Breakthrough [Engram Explained]](https://www.youtube.com/watch?v=xUlX6jvwVfM) | bycloud | 2026-03-24 | 17 | 148,508 | 6,606 | 4.45% | DeepSeek Engram | 论文图解说 |
| [Kimi K3 explained in 13min..](https://www.youtube.com/watch?v=rD20wJkPUB4) | Caleb Writes Code | 2026-07-21 | 13 | 240,453 | 4,132 | 1.72% | Kimi K3 | 口播+图 |
| [Kimi K2 explained in 5 minutes](https://www.youtube.com/watch?v=LSfpwaujqLQ) | Caleb Writes Code | 2025-07-16 | 5 | 126,460 | 3,476 | 2.75% | Kimi K2 | 口播+图 |
| [The Big LLM Architecture Comparison](https://www.youtube.com/watch?v=rNlULI-zGcw) | Sebastian Raschka | 2025-09-10 | 86 | 48,935 | 1,796 | 3.67% | DeepSeek V3、Qwen3、Kimi K2 等横向对比 | 幻灯片 |

### 训练基础（系列对照用）

| 视频 | 频道 | 发布 | 时长(分) | 播放 | 点赞 | 赞/播 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|
| [But what is a neural network? (Deep Learning Ch1)](https://www.youtube.com/watch?v=aircAruvnKk) | 3Blue1Brown | 2017-10-05 | 18 | 25,416,740 | 571,730 | 2.25% | 神经网络 | 动画 |
| [Gradient descent, how neural networks learn (Ch2)](https://www.youtube.com/watch?v=IHZwWFHWa-w) | 3Blue1Brown | 2017-10-16 | 20 | 9,813,019 | 192,075 | 1.96% | 梯度下降 | 动画 |
| [Backpropagation, intuitively (Ch3)](https://www.youtube.com/watch?v=Ilg3gGewQ5U) | 3Blue1Brown | 2017-11-03 | 12 | 6,466,792 | 109,729 | 1.70% | 反向传播 | 动画 |
| [Backpropagation calculus (Ch4)](https://www.youtube.com/watch?v=tIeHLnjs5U8) | 3Blue1Brown | 2017-11-03 | 10 | 4,041,712 | 79,232 | 1.96% | 反向传播 | 动画 |
| [The spelled-out intro to neural networks and backpropagation: building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) | Andrej Karpathy | 2022-08-16 | 145 | 4,525,182 | 86,059 | 1.90% | 自动微分 | 代码实操 |
| [The spelled-out intro to language modeling: building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo) | Andrej Karpathy | 2022-09-07 | 117 | 1,339,571 | 21,355 | 1.59% | bigram 语言模型 | 代码实操 |
| [The moment we stopped understanding AI [AlexNet]](https://www.youtube.com/watch?v=UZDiGooFs54) | Welch Labs | 2024-07-01 | 17 | 2,564,487 | 90,706 | 3.54% | CNN、embedding 空间 | 动画 |
| [ChatGPT is made from 100 million of these [The Perceptron]](https://www.youtube.com/watch?v=l-9ALe3U-Fg) | Welch Labs | 2025-01-31 | 24 | 829,293 | 29,816 | 3.60% | 感知机 | 动画+实物模型 |
| [The Misconception that Almost Stopped AI [How Models Learn Part 1]](https://www.youtube.com/watch?v=NrO20Jb-hy0) | Welch Labs | 2025-05-09 | 22 | 687,039 | 22,385 | 3.26% | 损失地形、梯度下降 | 动画 |
| [Why Deep Learning Works Unreasonably Well [How Models Learn Part 3]](https://www.youtube.com/watch?v=qx7hirqgfuU) | Welch Labs | 2025-08-09 | 34 | 404,832 | 19,002 | 4.69% | ReLU 几何、深度 | 动画 |
| [The most complex model we actually understand](https://www.youtube.com/watch?v=D8GOeCFFby4) | Welch Labs | 2025-12-20 | 35 | 908,492 | 33,807 | 3.72% | Grokking、可解释性 | 动画 |
| [The F=ma of Artificial Intelligence [Backpropagation, How Models Learn Part 2]](https://www.youtube.com/watch?v=VkHfRKewkWw) | Welch Labs | 2025-06-10 | 30 | 263,693 | 10,843 | 4.11% | 反向传播 | 动画 |
| [The Dark Matter of AI [Mechanistic Interpretability]](https://www.youtube.com/watch?v=UGO_Ehywuxc) | Welch Labs | 2024-12-23 | 24 | 320,807 | 13,651 | 4.26% | 可解释性 | 动画 |
| [Building makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I) | Andrej Karpathy | 2022-09-12 | 75 | 620,640 | 9,996 | 1.61% | MLP 语言模型 | 代码实操 |
| [Building makemore Part 3: Activations & Gradients, BatchNorm](https://www.youtube.com/watch?v=P6sfmUTpUmc) | Andrej Karpathy | 2022-10-04 | 115 | 576,099 | 9,340 | 1.62% | 初始化、BatchNorm | 代码实操 |
| [Building makemore Part 4: Becoming a Backprop Ninja](https://www.youtube.com/watch?v=q8SA3rM6ckI) | Andrej Karpathy | 2022-10-11 | 115 | 394,375 | 6,200 | 1.57% | 手写反向传播 | 代码实操 |
| [Building makemore Part 5: Building a WaveNet](https://www.youtube.com/watch?v=t3YJ5hKiMQ0) | Andrej Karpathy | 2022-11-20 | 56 | 308,259 | 5,030 | 1.63% | WaveNet 结构 | 代码实操 |
| [Shannon's dream: The limit of compressibility (Information theory, part 1)](https://www.youtube.com/watch?v=l6DKRf-fAAM) | 3Blue1Brown | 2026-06-07 | 31 | 1,792,960 | 57,436 | 3.20% | 信息论、压缩 | 动画 |
| [What is cross-entropy, and why is it used in ML? (Information theory, part 2)](https://www.youtube.com/watch?v=GlYgs6v2YfU) | 3Blue1Brown | 2026-07-16 | 33 | 973,602 | 23,547 | 2.42% | 交叉熵 | 动画 |

## 2. 让观众“真懂了”的讲法

每条先写具体做法，再给视频和评论证据。评论里的数字是该条评论的点赞数。

### 2.1 开头先给一句可复述的定义，再给一个能“感觉到”的预测任务

- 做法：3B1B 的 7 分钟短片开头用一张被撕掉结尾的电影剧本，让观众自己猜下一句，然后给出一句话定义。第 5 章第一个章节就叫 “Predict, sample, repeat”，先把“预测下一个词、采样、重复”这个循环讲清楚，再进入模型内部。
- 证据：[Large Language Models explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs)
  - “"A Large Language Model is a sophisticated mathematical function that predicts what word comes next for any piece of text" - you just couldn't describe it better”（5.4K）
  - “This should be the first video someone watches before watching all your other explainers. Its a great foundation.”（1.4K）
  - “Just the right amount of abstraction for a short video.”（291）
  - “The lightbulb went off as soon as you said, "A Large Language Model is a sophisticated mathematical function..."”（41）

### 2.2 用“方向就是含义”讲 embedding，并给一个能算的向量算式

- 做法：3B1B 第 5 章在 12,288 维空间里演示 Japan → sushi 与 Germany → bratwurst 的方向相同，把向量的每个方向说成一个“问题”。
- 证据：[Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M)
  - “The fact that meaning behind tokens is embedded into this 12000 dimensional space, and you get relationships in terms of coordinates and direction... Japan —> sushi is similar to Germany —> bratwurst is just so darn neat”（1.1K）
  - “-Japan+sushi+germany=bratwurst is pure gold.”（527）
  - “The idea of describing a vector basis as a long list of questions you need to answer is exactly the teaching tool I needed in my kit!!”（20）
  - “I listened to my professor explaining the crazy equation of softmax for a semester already, and you explained it so well with how temperature also plays a role there.”（80）

### 2.3 Attention 用一个具体短语贯穿，同时说明“这只是它可能在做的事”

- 做法：3B1B 第 6 章用形容词更新名词含义的例子讲 query 和 key 的点积网格，把公式里的转置和屏幕上的点积网格对上。作者在置顶评论里主动说明，这个例子只是帮助理解，模型不一定按人的方式组织含义。
- 证据：[Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc)
  - 作者置顶：“Keep in mind that the model doesn't have to conceptualize things the way we humans do... so I wouldn't over-index on the motivating example given in this video.”（1.1K）
  - “Your explanation of Q K V ... with your examples of what an attention "might be doing". Kudos”（4）
  - “Just the little things you point out - like the transpose notation corresponding to the grid of dot products - help so much”（4）
  - “As a Master's student in Data Science and AI, I never really understood how attention worked.”（137）

### 2.4 先让观众自己产生矛盾，再用一个反直觉的事实解开

- 做法：3B1B 第 7 章讲 MLP 存储事实时，观众自然会想“维度就那么多，怎么存得下这么多概念”。视频随后跑了一段代码，演示高维空间里能塞进远多于维度数的近似正交向量（superposition）。
- 证据：[How might LLMs store facts](https://www.youtube.com/watch?v=9-Jl0dxWQs8)
  - “During the whole video I was thinking "ok but it can only encode as many 'ideas' as there are rows in the embedding vector..." When you went over the superposition idea everything clicked”（477）
  - “Okay, the superposition bit blew my mind!”（1.4K）
  - “The script you ran with randomly distributed vectors was mind-opening”（174）
  - 同一段演示也有错。作者置顶更正：代码的损失函数有问题，100 维里放不下那么多 89°～91° 的向量（459）。可交互演示要让读者自己调维度和角度阈值，避免把结论讲过头。
  - 残差连接的“轻推而非替换”也被观众单独记住：“the layers perturb (nudge) the input vector, rather than replace it completely”（178）

### 2.5 从最笨的写法一步步改到正式写法

- 做法：Karpathy 在 Let's build GPT 里按章节写出 version 1（for 循环求过去 token 的平均）、version 2（换成矩阵乘法）、version 3（加 softmax）、version 4（self-attention，章节名写着 “THE CRUX OF THE VIDEO”），之后才加多头、FFN、残差、LayerNorm。Serrano 和 Jia-Bin Huang 也按“先遇到问题，再引入下一个设计”的顺序讲。
- 证据：
  - [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)：“I was always scared of Transformer's diagram. Honestly, I never understood how such schema could make sense until this day”（231）；“This lecture answers ALL my questions from the 2017 Attention Is All You Need paper... with a colab to tinker with.”（86）；“he doesn't even assume ppl to know how dot product is computed.”（14）
  - [Serrano: The math behind Attention](https://www.youtube.com/watch?v=UPtG_38Oq8o)：“Even better than 3blue1brown's because each step is explained with the intuition behind it as if you were re-discovering the architecture. Most videos don't explain the "why" of each step”（1）；“I really liked the fact that you explained matrix multplications with linear transformations.”（128）
  - [Jia-Bin Huang: How Attention Got So Efficient](https://www.youtube.com/watch?v=Y-o545eYjXM)：“I really like when explanation starts from first principle”（64）；“the lecture progresses as an engineer might progress with this material. I mean it's like a history lesson.”（6）；“you explain the "so what" that is usually missing in the papers”（0）

### 2.6 先把问题的代价算出来，再讲方案

- 做法：Welch Labs 的 MLA 视频按章节依次讲 attention 怎么工作（1:08）、KV cache 为什么能加速（7:11）、KV cache 有多大（12:21），最后才讲 DeepSeek 的 latent attention（13:36）。方案出现时，观众已经知道它要解决的是哪一块显存。
- 证据：[How DeepSeek Rewrote the Transformer [MLA]](https://www.youtube.com/watch?v=0VLAoVGf_74)
  - “I actually understand now not just how the attention arcitechure works but how and why DeepSeek's changes to the architechure result in such an incredible performance AND efficency improvement.”（2K）
  - “Honestly, the best visual explanations for KV Caching”（442）
  - “It's one of those ideas that look so so obvious when you see it, yet it is not at all!”（729）
  - “13:35 is the explanation, everything prior is the context”（4）
  - “So its literally just an autoencoder?”（37）。把 MLA 说成“压缩 KV”后，观众能用已知概念归类它。

### 2.7 把矩阵画成热图或立体块，并标出形状

- 做法：Welch Labs 用热图和 3D 矩阵块代替数字网格；评论认为矩阵形状标注帮助很大。反过来，Jia-Bin Huang 的视频里有几处形状对不上，观众就卡住了（见 3.4）。
- 证据：[Welch Labs MLA](https://www.youtube.com/watch?v=0VLAoVGf_74)
  - “The way you represent these large matrices as heat maps rather than grids of numbers helps a lot with reducing the overhead of processing the visuals.”（129）
  - “This is the first video that Successfully explains how Multihead Latent Attention (MLA) actually works with necessary mathematical details. The matrix shapes are super helpful”（15）
  - “Going 3D in your viz helped immensely”（4）

### 2.8 用小到能手算的模型和真实数字走完一遍

- 做法：StatQuest 用词表只有 4 个词的 Transformer，把每一步的数都算出来。作者在置顶里解释，例子刻意做得很小，所以注意力数值看不出细微差别。
- 证据：
  - [StatQuest Transformer](https://www.youtube.com/watch?v=zxQyTK8quyY)：“The example assumes total vacabulary size of 4 for each language... Finally the K, Q, V made clear sense”（22）；“It does not hide any complexities... but also does not get lost while explaining”（13）
  - 反例：[Stanford CME295 第 1 讲](https://www.youtube.com/watch?v=114i2Kz-LZA)：“I just don't understand why they cannot give a concrete example with real numbers, that way it would be so easy to understand the concepts. I have to pause the video and use GPT to discuss the math details all the time.”（20）

### 2.9 用实物、地图、实时激活这类“看得见在变”的画面

- 做法：Welch Labs 用电位器和指示灯做出实体感知机；用城市地图上的平面交叉讲 ReLU 网络的决策边界；在 AlexNet 视频里放卷积核的实时激活图。
- 证据：
  - [The Perceptron](https://www.youtube.com/watch?v=l-9ALe3U-Fg)：“The analogue potentiometer example communicates the concept so clearly to those not familiar with calculus, matrix algebra or high-dimensional spaces.”（365）；“Using dials/LEDs/switches really gets the idea across.”（42）
  - [AlexNet](https://www.youtube.com/watch?v=UZDiGooFs54)：“That real-time kernel activation map was life-changing. If... you've ever questioned if the vast amounts of effort are worth what amounts to a brief, 10s clip, just know that it's these moments that have truly stuck with me.”（3.5K）
  - [How Models Learn Part 2](https://www.youtube.com/watch?v=VkHfRKewkWw)：“The planes intersecting over the cities map blew my mind”（23）
  - [How Models Learn Part 3](https://www.youtube.com/watch?v=qx7hirqgfuU)：“that first geometric explanation is incredible, I always had a vague sense of it but the brilliant visual made it 'click'.”（678）

### 2.10 每集收束成一句能带走的结论

- 做法：观众最常引用的是能单独复述的一句话。
- 证据：
  - [How Models Learn Part 1](https://www.youtube.com/watch?v=NrO20Jb-hy0)：“That was the key take away for me: "For gradient descent to become fully stuck in a local minimum, it would have to get stuck in every dimension at once."”（1.1K），同一句另一条评论（381）
  - [Deep Dive into LLMs](https://www.youtube.com/watch?v=7xTGNNLPyMI)：“i love your analogy of a textbook: exposition = pre-training, worked problems = supervised training, and practice problems = reinforcement learning.”（35）
  - [Serrano](https://www.youtube.com/watch?v=UPtG_38Oq8o)：“Huge "aha" moment at 27:50: KQ for similarities, V for next word prediction.”（1）
  - 3B1B 第 1 章的高赞评论说明了这类讲法和“看起来学会了”的区别：“Most educational videos give viewers the impression that they are learning something, while in reality, they cannot reliably explain any of the important points of the video later... after watching them I find myself much better able to explain some of the concepts in simple, accurate terms.”（8.2K，[aircAruvnKk](https://www.youtube.com/watch?v=aircAruvnKk)）

### 2.11 用一张对比图或一棵树把多个步骤串起来

- 证据：
  - [Jia-Bin Huang 投机解码](https://www.youtube.com/watch?v=l8gWQlrVOKQ)：“When the parallel runs became trees, it was a light bulb moment!”（14）
  - [Julia Turc GRPO](https://www.youtube.com/watch?v=xT4jxQUl0X8)：“That last visualization comparing PPO and GRPO really made it click for me.”（10）
  - [Efficient NLP 投机解码](https://www.youtube.com/watch?v=S-8yr_RibJ4)：“my brain bulb went light up when you show the table”（16）

### 2.12 数学不回避，但符号表一直留在屏幕上

- 证据：
  - [Julia Turc GRPO](https://www.youtube.com/watch?v=xT4jxQUl0X8)：“I really love the notation legend on the left sticking around, I don't know if I've seen any other video producer doing this and it helps a ton!”（7）；“Never shy away from math if you got a good teacher.”（80）
  - [DeepLearning Hero RoPE](https://www.youtube.com/watch?v=GQPOtyITy54)：“Breaking up the visualisation of the 4D vector into 2x2D vectors is lovely - looks like a clock.”（14）
  - [Jia-Bin Huang RoPE](https://www.youtube.com/watch?v=SMBkImDWOyQ)：“I really appreciate you don't shy away from showing the math too much, it helps a lot with understanding!”（0）；“I tried asking the LLMs and they just gave me bunch of math formula. I am just watching how you explained the advantage of RoPE at around 3:45 and I am just jumping on my chair”（4）
  - [Julia Turc 量化](https://www.youtube.com/watch?v=qoQJq5UwV1c)：“When I watch your videos, I am constantly met with followup questions which you then answer in the next section!”（1）

### 2.13 换一个框架重新定性旧东西

- 做法：把新结构归到观众熟悉的类别里。
- 证据：
  - [Yannic ViT](https://www.youtube.com/watch?v=TrdevFK_am4)：“This view that Transformers are generalization of MLPs, while CNNs and LSTMs are specializations of it is brilliant.”（308）；“It has been difficult for me to understand the transformer until you mentioned "sets" at 7:06”（1）
  - [Julia Turc ViT](https://www.youtube.com/watch?v=KnCRTP11p5U)：“"Attention is a superset of convolution" 🤯”（3）；“the overview of self-attention on images at the pixel level makes this so much clearer (as opposed to explanations involving language tokens).”（0）
  - [Algorithmic Simplicity Mamba](https://www.youtube.com/watch?v=N6Piou4oYx8)：“Phrasing mamba in terms of a Linear RNN makes it much easier to understand.”（14）
  - [Jia-Bin Huang 线性注意力](https://www.youtube.com/watch?v=pUCWwGR5WmQ)：“everything is a RNN if you squint hard enough”（106）；“I've been studying Mamba and Gated DeltaNet for six months. Thanks to this video, I finally understood it in just 30 minutes.”（2）；“very good explaination of what is the "memory"”（1）

### 2.14 让观众动手：代码可以跟着跑，并留练习

- 证据：
  - Karpathy 在 makemore 第 1 集置顶：“imo learning requires in-person tinkering and work, watching a video is not enough.”并在简介里加了练习（500，[PaCmpygFfXo](https://www.youtube.com/watch?v=PaCmpygFfXo)）
  - [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)：“I am able to follow line by line and train it on labmda lab with light effort.”（335）；“spent 5 days on this video to fully understand every details”（12）
  - [Umar Jamil FlashAttention](https://www.youtube.com/watch?v=zy8ChVd_oTM)：“I finally finished this tutorial spent 2 weekend, Although I still have many doubt”（23）
  - Jia-Bin Huang 的观众要源文件：“Can you OS your manim projects? -- save the rest of us from redrawing stuff”（2）

## 3. 观众仍然困惑的点

### 3.1 Token 怎么变成向量，位置编码会不会弄乱含义

- 3B1B 第 5 章：“Hi at 3:43, how did the tokens change into vectors-- like what is the idea behind it? I am seeing a bunch of stuff online but nothing is making sense to me”（3）；“9:45 hold on, why do they have to be real? Why wouldn't complex numbers also work”（4）
- 3B1B 第 7 章：“I'm trying to understand why adding positional encoding doesn't disrupt the semantic clustering of initial words embeddings.”（5）
- 简化讲法会制造误解。[Gal Lahat](https://www.youtube.com/watch?v=RNF0FvRjGZk) 的评论区里更正最多：“tokenizing text does NOT involve turning each small chunk of text into a vector of numbers”（413）；“positional encodings do NOT involve adding additional dimensions to the embedding vector”（111）；“in the original paper positional and token embeddings are added, not concatenated”（37）

### 3.2 Q、K、V 各自为什么存在，训练时怎么学出来

- Value 矩阵看起来多余：“the Value matrix seemed sort of redundant if you already had the Keys, and the terminology coming from databases doesn't help much”（13，3B1B 第 6 章）；“I struggled so much with why value is there”（0，Gal Lahat）
- 这些矩阵从哪来：“I am completely stuck on how the K, Q, V matrices are built during training --nobody talks about that”（28，3B1B 第 7 章）；“all matrix/vectors used in this process are "discovered" by the model with the gradient descent mechanism”（21，第 6 章，观众自己补的解释）
- Serrano 在视频里说 K、Q 分别捕获低层和高层特征，被观众指出后作者删掉了这段（置顶 87）。
- 看了很多仍然不懂：“I'm hoping after I've watched 50 or so videos on this topic I'll start to understand attention”（12，Gal Lahat）；“LLMs feel like one of those things I will never understand even with videos from the best creators like Welch labs and 3b1b... I kinda get neural networks but to go from those to LLMs”（153，Welch MLA）；“I'm just kind of sitting here nodding my head without really comprehending anything”（110，Welch MLA）
- 多头的实现方式：“in multiple head of attention mechanism we usually don't have a separate Weight matrix for each head... but we divide the word embedding into chunks”（109，Welch MLA 6:52）

### 3.3 因果遮罩：后面的词明明会修饰前面的词

- “How does GPT3 handle the sentence: "The cat that left the town came back this morning"? The phrase "left the town" modifies the noun "cat." Later tokens do influence earlier ones in this case.”（98，3B1B 第 6 章）
- “12:40 why tho? For example, in portuguese we in general have adjectives after names”（3）
- 作者置顶回应：模型可以把最丰富的含义放到最后一个 token 上，有证据表明句子含义常被汇总到句末标点（1.1K）。这个问题足够普遍，作者专门置顶解释。

### 3.4 KV cache、MQA、GQA、MLA、DSA

- 深层的 KV cache：“How is KV cache possible for transformer blocks beyond the first block when the values of the token embeddings may change across blocks?”（5，Welch MLA）
- “每步工作量恒定”的说法不准确：“we still need to compute qK, and K has more and more rows”（5，[Efficient NLP KV cache](https://www.youtube.com/watch?v=80bIUggRJf4)）；观众补术语：“the industry jargon for this first computation is "prefill"”（15）
- Decoupled RoPE 被跳过：“Would love if you did a follow up video explaining RoPe positional embeddings and the decoupled RoPE implementation they use with MLA. I know you skip it this time for clarity purposes”（2）；“why they need to be decoupled for latent attention to work?”（3）（都在 Welch MLA）
- 矩阵吸收在论文和代码里不一致：“DeepSeek mentioned absorbing the Up projection matrices. However, in the actual deployment code, they did not do so... Instead, they simply reordered the computation.”（2，Welch MLA）
- [Jia-Bin Huang GQA/MLA/DSA](https://www.youtube.com/watch?v=Y-o545eYjXM)：“The first half, I understood almost crystal clearly. but most part of the second half went over my head.”（6）；“It's unclear to me at 17:16 what happened to the three matrices when you said "we do not need to explicitly compute the key vectors during inference"... And what do you mean at 21:43 by saying RoPE disrupts "absorbing the up-projection"”（0）；“in GQA when you show V = X * W_down^KV * W_up^V the shapes does not match”（1）；“deepseek said DSA was built on MLA in MQA mode not MLA on MHA mode. What does that mean?”（2）；“it moves fast, you gotta know your linear algebra basics and know it well.”（13）
- DeepSeek V4 系列的 CSA 和跨层共享：“16 minute video that will take me two weeks and 7 rewatches to understand”（15）；“how much you can REMOVE, and it still works!... how does the information make it through??”（1）；“"With a long prompt, most tokens only need to pass through the encoder layers during the prefill stage" - How so?”（1）（都在 [qkngB1Q46CY](https://www.youtube.com/watch?v=qkngB1Q46CY)）

### 3.5 FlashAttention

- [Jia-Bin Huang FlashAttention](https://www.youtube.com/watch?v=gBMO1JZav44)：“How to get O from O' is missing here... In the original paper, the inner loop is Q and O instead the outer loop being K, V”（2）；“I am confused by the memory accesses. Because even with tiling... results in 16 memory accesses”（1）；“can you explain how to vectorize such an iterative approach like flash attention?”（1）；“if S = Q.K^T... x_1, x_2.... should be column vectors... perhaps there's a missing outer loop?”（1）
- 作者讲座反而难懂：“I watched the video by one of the authors of this paper and was completely lost. This explanation was so much better but it was the animations that nailed it.”（3）
- 7.5 小时的代码推导版看完仍有疑问（23，Umar Jamil）。

### 3.6 线性注意力、Mamba、DeltaNet、GDN

- 分块并行推导跳步：“27:30-29:13 when we're deriving the chunk paralleization training, how exactly WY and UT transformation is applied is a little jumpy”（5）；“the last parts was a bit rushed. It'll be nice if you'll make a separate video detailing the chunked parallel method for gated delta net”（1）；“Intuitively. Why approximating v using k? Why is this related to LLM quality of deltanet?”（1）（都在 [Jia-Bin Huang 线性注意力](https://www.youtube.com/watch?v=pUCWwGR5WmQ)）
- SSM 的线性与表达能力：“Given that SSMs are entirely linear, how do they conform with universal approximation theorem?”（32，[AI Coffee Break Mamba](https://www.youtube.com/watch?v=vrF3MtGwD0Y)）
- SSM 框图难懂：“I work with state space models as a control/optimization engineer on a daily basis. But that diagram of the state space model has got to be the most confusing thing I've seen in my life”（26，[Yannic Mamba](https://www.youtube.com/watch?v=9dSkvxS2EB0)）；“I cannot believe single vector memory can carry all necessary information for every token”（19）
- 讲“并行”时画面却是串行的：“I really wish that when you're talking about things happening in parallel, your animations happened in parallel. Like 8:30.”（6，Algorithmic Simplicity）

### 3.7 投机解码的验证步骤

同一个问题在多个视频里反复出现：一次前向怎么同时拿到 K 个位置的概率，为什么 K 个 token 的代价接近 1 个。

- “One thing that I don't understand is how does the LLM knows the previous probability distributions in a single pass? I thought decoder llm's only outputs the new token's probability distribution”（24，[Efficient NLP](https://www.youtube.com/watch?v=S-8yr_RibJ4)）
- “why does target model running with K new tokens spend almost the same computation than with just 1 new token?”（2，同上）
- “How can we get the prob of all draft tokens in one call? Doesn't it will only give probabilty for the next k+1th token?”（4，[IBM](https://www.youtube.com/watch?v=VkWlLSTdHs8)）；“When you say "with one single forward pass of the target model" you actually mean 4 full forward passes executed in parallel”（2）；“In the worst case scenario when the first token generated by the draft model is rejected, how are you getting 1 token?”（0）；“Would be good to compare costs with no speculative decoding vs with speculative decoding.”（0）
- 拒绝采样为什么从 q(x)−p(x) 采样，观众在猜（5，Efficient NLP）。
- 树形草稿的位置编码：“at around 9:30, RoPE should be modified as well to assign correct positional embeddings to the flattened tree of tokens?”（2，Jia-Bin Huang）

### 3.8 MoE

- 公式写法误导：“the mathematical notation ∑ from i=1 till N is technically misleading... implies that we pass the input through every single expert and then simply multiply the "losers" by zero.”（0，[CS336 MoE](https://www.youtube.com/watch?v=LPv1KfUXLCo)）
- 路由和门控的关系：“How is MOE different from GLU based gating mechanism...? isn't routing also gating but on a wider network?”（0，同上）
- 负载均衡：“Why not use KL divergence to force the router distribution become similar to the uniform distribution?”（1，[Jia-Bin Huang MoE](https://www.youtube.com/watch?v=0QQlYR1r6pQ)）
- 常见误解：“He definitely thinks the experts are entire stacks of transformer blocks rather than individual expert FFNs.”（4，[Julia Turc MoE](https://www.youtube.com/watch?v=7yR5ScbK1qk)）

### 3.9 推理服务（PagedAttention）

- [vLLM 作者讲座](https://www.youtube.com/watch?v=5ZlavKF_98U) 评论里的问题集中在实现细节：copy-on-write 的并发读写（1）；不同长度的请求怎么一起算（0）；怎么估算 PagedAttention 下的 KV 显存（0）。

### 3.10 后训练

- GRPO 的重要性采样比方向：“51:30 I think u got it completely backward. Epsilon is the trust region replacement. The fraction is off policy correction”（23）；“50:09 I possibly got confused. Isn't it the other way around?”（24）（[Yannic GRPO](https://www.youtube.com/watch?v=bAWV_yrqx4w)）
- RL 术语：“The idea behind RL is simple, but all the different policy, off policy, etcetera terminology made it very confusing.”（1，Julia Turc GRPO）

### 3.11 对长度、节奏、数学深度、代码的评价

长度：
- 长视频只要内容密度高就被接受：“Do not ever look at how long your videos are. Your content is perfect and you should keep explaining things step by step.”（2K，[GPT-2 复现](https://www.youtube.com/watch?v=l8pRSuU81PU)，4 小时）；“No, no, no! You're not apologizing for the length of the video, Andrej.”（441，Deep Dive）；“Clearest explanation I've ever seen. The 7 hours are definitely worth it.”（5，Umar Jamil FlashAttention）
- 课堂录像的长度劝退：“Bookmarked but I know that I'll never watch it fully”（620，CME295 第 1 讲）
- 观众也会主动请求短一点：“maybe under 15 min format can be more relevant easier to digest”（0，Jia-Bin Huang 投机解码）

节奏：
- “Great delivery. Not too fast. Not too simple. No bamboozling of the viewer or showing off.”（10，Julia Turc 量化）
- 后半段赶：见 3.4、3.6 的 Jia-Bin Huang 评论。另有“rather than power rushing through a presentation in monotone, there needs to be ebb and flow of chunked information”（1，qkngB1Q46CY）；对 TTS 配音：“dude you sound too robotic”（3，[How LLM Serving Actually Works](https://www.youtube.com/watch?v=T4SRu-trimA)）
- 课堂需要反复重述问题：“Start the lecture to define the problem we are trying to solve... and then repeat the problem definition, every 15-20 minutes, so we don't loose focus”（4，CME295）

数学深度：
- 3B1B 第 4 章最高赞评论（2.2K）补充说明：实际实现里常见的向量化写法带来“extra mental burden to parse the Hadamard product and to think through why the transpose...”（[tIeHLnjs5U8](https://www.youtube.com/watch?v=tIeHLnjs5U8)）。视频里先用逐个神经元的标量形式。
- 观众会回头补前置知识：“I went and taught myself derivatives and came back to try again and suddenly I understand everything.”（1.3K，同上）；“It has taken me about 3-4 days worth time to understand all of these 4 lectures”（404，同上）
- 掉队的时间点被观众精确报出来：“I stopped understanding AI around the six minute mark.”（664，AlexNet）；“"one way to think about this vector, is as a point in 4096 dimentional space" give me a minute”（5.6K，AlexNet）；“The excluded loss bit was exactly the part I didn't understand.”（194，[Grokking](https://www.youtube.com/watch?v=D8GOeCFFby4)）；“"All of you watching this are smart enough to demand a more exact interpretation" Very kind of 3b1b but I was barely picking up the simpler explanation”（611，[信息论第 1 集](https://www.youtube.com/watch?v=l6DKRf-fAAM)）
- 论文写法被嫌弃：“It's funny how all there's to it is basically a 2 sentence explanation for a really basic idea and they write a quasi-scientific paper that is barely comprehensible.”（29，Efficient NLP RoPE）

代码：
- 有代码可跟就高度认可（见 2.14）。只说不演示会被追问：“I really wish you went back to the terminal and showed the commands you were using instead of just talking about them.. I've re watched this video 5 times now”（44，[Matt Williams 量化](https://www.youtube.com/watch?v=K75j8MkwgJ0)）；“Any repos where all this is implemented... Demos would help.”（0，IBM 投机解码）
- 附带代码出错会被逐行指出（7，[DeepFindr ViT](https://www.youtube.com/watch?v=j3VNqtJUoz0)）。

风格：
- “no silly jokes, stupid memes, gifs, popups, screaming editing.. just pure joy of teaching.”（775，Deep Dive）；“No fancy introduction... Just "Hi Everyone", and then he jumps right in.”（2.9K，[How I use LLMs](https://www.youtube.com/watch?v=EWvNQjAaOHw)）
- 音质差会压过内容：“Audio could be better”（416，[CS25 Karpathy](https://www.youtube.com/watch?v=XfpMkf4rD6E)）

## 4. 观众主动要求但还没人讲好的主题

| 需求 | 评论证据 | 现状 |
|---|---|---|
| 训练过程：QKV 等矩阵怎么学出来，预训练、微调、RLHF 怎么做 | 3B1B 第 7 章：“still waiting for episode 8, please do not forget. The training part ist the most important!!”（232）；“We pray for episode 8”（216）；“Been 7 months😢”（82）；“I am completely stuck on how the K, Q, V matrices are built during training”（28） | 3B1B 第 8 章截至 2026-11-24 未发布（频道最新 30 条里没有）。Karpathy 用代码和白板讲过训练流程，但没有 3B1B 式的训练过程可视化 |
| Welch Labs 讲完整的 Transformer 和 attention | “You should make a video deeply explaining how modern transformers and attention mechanism works.”（791，Perceptron）；“Please make a full video just on transformers”（2，MLA） | 未查到 Welch Labs 的 Transformer 专题 |
| MLA 的 decoupled RoPE、矩阵吸收在部署代码里的做法 | 见 3.4（2、3、2） | Jia-Bin Huang 在 18:15 讲了 decoupled RoPE，但评论仍问 21:43 的“RoPE 破坏吸收”是什么意思 |
| GDN / 混合注意力，以及它给 KV cache 带来的新问题 | “Can you do a video on gated delta nets thay kimi and Qwen are doing”（3，Jia-Bin GQA/MLA/DSA）；“Do you plan to make lectures about hybrid model/GDN layers used in Qwen-3.8 and latest Kimi models? As they post new challenges of KV caching”（0，Serving）；分块并行单独一集（1） | GDN 专题视频播放都在几千以内（搜索结果最高 4,109，Tales Of Tensors）。Jia-Bin 的线性注意力视频 5.8 万播放，评论说后半段赶 |
| FlashAttention 反向传播 | “真心希望还能出一个关于flashattention反向传播的相关视频”（7，Jia-Bin FlashAttention） | 本次检索到的只有 Umar Jamil 的 7.5 小时版本涉及（章节列表含 backward） |
| P/D 分离、分布式 KV cache（Mooncake）、Agent 负载下的调度 | “would be nice to get into P/D disaggregation and distributed KV caching servers like Kimi's Mooncake”（0）；“how might agentic workloads change the design trade-offs?”（4）（Serving） | 未查到面向原理的动画讲解 |
| RadixAttention / HiCache | 无直接请求评论，但供给极少：SGLang 作者讲座 8,518 播放；Jia-Bin Serving 视频 15,977 播放，是本次检索到的唯一一个同时讲 RadixAttention 和 HiCache 的动画视频 | 搜 “SGLang RadixAttention” 的其他结果都在 1,000 播放以内 |
| DeepSeek R1 论文、RL 系列课 | “Would love a video on the DeepSeek-R1 paper!!”（351）；“Would you consider doing a RL mini course?”（21）（Yannic GRPO） | 有 Julia Turc、Serrano、StatQuest（2026-11 新出）的 GRPO 视频，但没有成体系的 RL for LLM 系列 |
| MoE 并行（专家并行） | “Waiting for the discussion about parallelisation of MoE”（7，Julia Turc MoE） | Jia-Bin Huang 有 FSDP / 并行训练视频，未专门讲 EP |
| 投机解码的新方法（n-gram、DSpark、Delta attention 变体） | “And DSpark?”（3）；“Please do n-gram as it impacts qwen 4”（1）；“cover an updated attention variant? Mainly the different delta attention and maybe QSA?”（4） | Jia-Bin 讲到 EAGLE-3 和 DFlash |
| 热门模型的结构拆解（Qwen3、Kimi） | Raschka 的横向对比视频评论里要更多对比（多条 0～1 赞） | 搜 “Qwen3 architecture” 的专门结构可视化视频最高 1,957 播放；Kimi 相关的高播放视频是 Caleb Writes Code 的 5～13 分钟解读（12.6 万、24.0 万），从时长看以概览为主，本次没取评论。另有 freeCodeCamp 的 Qwen3 代码训练教程（5.5 万）。DeepSeek 是唯一有百万级结构解读的模型（Welch MLA） |
| ViT | “Please upload video of Vision Transformers, if possible”（67，3B1B 第 5 章） | 有 Yannic 论文精读（40 万）和 Julia Turc 动画（21.8 万），3B1B 没做 |
| 位置编码可视化 | “I would also love to learn more on positional encodings. The sinus used in the original paper and the more recent versions would surely make for some interesting visualizations”（21，3B1B 第 7 章） | 2026-08 Jane Street 发布 Grant 与 Alok Puranik 的 76 分钟讲座（40.4 万播放），是讲座而非章节视频 |
| Karpathy 补齐 RNN/GRU 到 Transformer 的中间部分 | “I feel like we missed the story in the middle, and jumped the story because of ChatGPT”（44，makemore 第 5 集） | 系列在 WaveNet 后直接跳到 GPT |
| Karpathy 展示训练曲线和调参过程 | “it would be beneficial for people learning to see the actual process of training, the graphs in W&B”（194，Let's build GPT） | GPT-2 复现视频部分回应 |

## 5. 系列怎么组织

### 5.1 3Blue1Brown：围绕一个贯穿例子按模块推进，单集 20～27 分钟，入口另做短片

- 结构：2017 年第 1～4 章全程只用手写数字识别一个例子，依次讲结构、梯度下降、反向传播直觉、反向传播微积分。2024 年第 5～7 章转到 GPT：第 5 章是总览、embedding、unembedding、softmax（章节里有 “Chapter layout” 预告后续），第 6 章 attention，第 7 章 MLP。另做 7 分钟的 LLM 短片作入口（评论提到它是为计算机历史博物馆 CHM 做的，2.6K）。
- 节奏：第 6 章在第 5 章一周后发布。评论：“ONE WEEK FOR 2 MASTERPIECES?!”（2.7K）。第 7 章之后断档，“This series should continue. I thought it was dead after the 4th video.”（103，第 5 章）
- 衔接：作者在第 2 章置顶下一集链接（“Part 3 is on backpropagation”，3.2K），在置顶里回答评论区的共性问题（第 6 章遮罩、第 7 章更正）。
- 播放衰减（截至 2026-11-24）：

| 集 | 播放 | 相对上一集 |
|---|---|---|
| 第 1 章 | 25,416,740 | |
| 第 2 章 | 9,813,019 | 39% |
| 第 3 章 | 6,466,792 | 66% |
| 第 4 章 | 4,041,712 | 63% |
| 第 5 章 | 11,752,432 | 系列重启，按新入口算 |
| 第 6 章 | 4,985,494 | 42% |
| 第 7 章 | 2,367,956 | 47% |
| LLM 短片 | 8,728,101 | 单独入口 |

- 观众行为：重复看整个列表。“I repeated the entire playlist from scratch at least 3 times in order to completely understand.”（144，第 6 章）；“I just rewatched the entire playlist (7 chapters so far)”（60，第 7 章）
- 2026 年的信息论系列（第 1 集 179 万、第 2 集 97 万）结尾落到交叉熵和 KL 散度（第 2 集 33:27），继续和 LLM 训练挂钩。

### 5.2 Andrej Karpathy：按“自己从零造出来”组织，单集 1～4 小时；另有一组面向大众的长讲座

- 结构：Neural Networks: Zero to Hero 依次是 micrograd（自动微分）→ makemore 1～5（bigram、MLP、初始化和 BatchNorm、手写反向传播、WaveNet）→ Let's build GPT → Tokenizer → GPT-2 复现。每集都在上一集的代码上继续写。另一组是概念讲座：Intro to LLMs（1 小时）、Deep Dive（3.5 小时）、How I use LLMs（2 小时）。
- 播放：

| 集 | 时长 | 播放 |
|---|---|---|
| micrograd | 145 分 | 4,525,182 |
| makemore 1 | 117 分 | 1,339,571 |
| makemore 2 | 75 分 | 620,640 |
| makemore 3 | 115 分 | 576,099 |
| makemore 4 | 115 分 | 394,375 |
| makemore 5 | 56 分 | 308,259 |
| Let's build GPT | 116 分 | 8,382,343 |
| Tokenizer | 133 分 | 1,276,528 |
| GPT-2 复现 | 241 分 | 1,248,050 |
| Intro to LLMs | 59 分 | 4,413,132 |
| Deep Dive | 211 分 | 10,887,819 |
| How I use LLMs | 131 分 | 2,978,077 |

- 规律：系列中间逐集流失，主题和当时热点重合的单集（2023 年 1 月的 GPT、2025 年 2 月的 Deep Dive）播放跳升，多数观众从这些单集直接进入，不走前置课。评论：“For those of you who got to this video through the makemore series, this lecture fills in some gaps... when jumping from makemore to transformers”（21，Let's build GPT）
- 观众评价：长度被普遍接受（见 3.11）；赞/播 1.3%～2.7%，低于 Welch Labs，与 3B1B 相近。

### 5.3 Welch Labs：按“一个问题或一段历史”组织，标题是悬念，方括号里写概念名

- 结构：标题写成问题或悬念，方括号标出技术名词，例如 “The moment we stopped understanding AI [AlexNet]”、“How DeepSeek Rewrote the Transformer [MLA]”、“The Misconception that Almost Stopped AI [How Models Learn Part 1]”。单集 17～35 分钟，常用历史人物和实验串起来。中间有 3 集的小系列 How Models Learn。
- 播放：单集爆款 AlexNet 256 万、scaling 253 万、MLA 102 万、Grokking 91 万、感知机 83 万。How Models Learn 三集是 69 万、26 万、40 万，第 3 集回升。赞/播 2.2%～4.7%，是本次调研里百万级视频中最高的一组。
- 观众评价：“Love the way these videos are all building on each other and presenting the same concepts from slightly different angles.”（330，Part 2）；“This is such a great complement to the 3blue1brown series, focusing more on the history and people who had to figure this stuff out.”（174，感知机）
- 观众的抱怨：“Huge flaw with YouTube: Creators make a series but don't come back and put a link into each episode pointing to the next episode.”（18，Part 1）

### 5.4 其他频道

- StatQuest：按前置依赖链组织（word2vec → seq2seq → attention → Transformer → decoder-only → PyTorch 实现），每集结尾预告下一集。“The end is a classic cliffhanger for the series... I wait for an entire summer for transformers.”（2，Attention 集）。Transformer 集 123 万，前后几集 25 万～63 万，同样是“总览集”最高。
- Jia-Bin Huang：每集讲一条技术演进线（“How Attention Got So Efficient [GQA/MLA/DSA]”、线性注意力、投机解码、Serving），11～41 分钟，Manim 动画加公式。最高 12.6 万，新视频 1.6 万～5.8 万。2024 年到 2026 年初的视频赞/播在 3.4%～4.2%，2026 年下半年的新视频在 1.3%～2.4%。观众认可“像工程师一样逐步推进”，但反复提到后半段太快（见 3.4、3.6）。
- Stanford 课程：CS336 第 1 讲（2025）81 万，第 4 讲 MoE 8.8 万；CME295 第 1 讲 104 万，“Bookmarked but I know that I'll never watch it fully”（620）。课程录像第 1 讲之后流失很快。
- Umar Jamil：单集 1～7.5 小时，从论文推导到代码，适合愿意花一个周末的观众。最高的是 Transformer 讲解 82 万。

### 5.5 单集爆款和系列各自的表现

- 百万级播放的视频几乎都是“总览入口”或“时效热点”：3B1B LLM 短片和第 5 章、Karpathy 的 GPT 和 Deep Dive、Welch 的 MLA（2025-03，DeepSeek 热度中）、AI with Alex 的 “DeepSeek R1 Explained to your grandma”（129 万，评论几乎全是玩笑）、AI Search 的 DeepSeek V4 解读（60 万，评论多在谈 DeepSeek 开源）。
- 深入单个技术点的视频，即使出自口碑最好的作者，播放也在 3 万～15 万：FlashAttention（Jia-Bin 4.4 万）、RoPE 专题（最高 8.9 万，Jane Street 的 3B1B 讲座 40 万除外）、投机解码（最高约 4.6 万）、MoE（最高 8.8 万）、线性注意力（5.8 万）。这些视频的赞/播多数在 3%～4.7%，高于百万级视频的 2% 左右，评论里提问的比例也更高。
- 系列内部，第 1 集或总览集之后逐集掉到前一集的 40%～65%（3B1B、Karpathy makemore、Stanford 课程都是这样）。热点相关的单集会把新观众直接拉到系列中段。

## 6. 和 B 站对比的线索

只记录搬运情况，中文观众反应留给 B 站调研。播放数据来自 B 站搜索结果，取于 2026-11-24。

| 英文原视频 | B 站版本（UP 主，形式） | B 站播放 |
|---|---|---|
| 3B1B 第 5 章 Transformers | [BV13z421U7cs](https://www.bilibili.com/video/BV13z421U7cs)（3Blue1Brown 官方账号，官方双语） | 826,989 |
| 3B1B 第 6 章 Attention | [BV1TZ421j7Ke](https://www.bilibili.com/video/BV1TZ421j7Ke)（3Blue1Brown 官方，官方双语） | 956,583 |
| 3B1B LLM 短片 | [BV1xmA2eMEFF](https://www.bilibili.com/video/BV1xmA2eMEFF)（3Blue1Brown 官方，官方双语） | 292,427 |
| 3B1B 第 1 章 | [BV1bx411M7Zx](https://www.bilibili.com/video/BV1bx411M7Zx)（3Blue1Brown 官方，官方双语） | 986,431 |
| 3B1B 第 7 章 | 官方版未查到；[BV1nMsezGEV1](https://www.bilibili.com/video/BV1nMsezGEV1)（黑纹白斑马，中配） | 3,080 |
| 3B1B 第 5、6 章其他搬运 | BV1qM4m1d7is（技术Flow，中文配音）18,852；BV1HNsez5EUo（黑纹白斑马，中配）7,505 | |
| 3B1B 合集式搬运 | [BV1idpkzsEwZ](https://www.bilibili.com/video/BV1idpkzsEwZ)（学AI的沐沐，“不愧是3Blue1Brown大神”合集，191 分钟） | 240,457 |
| Welch Labs “AI can't cross this line” | BV15NtseREJM（AI兔扒哥）230,368；BV1vh2GBCE5o（黑纹白斑马，中配）140,595；BV1ioyWBBEJn（AI译片君，中配）101,299 | |
| Welch Labs MLA | BV19bxdzcEcz（黑纹白斑马，中配）8,774；BV1gbRwYPEuz（NulvraGr，中字）3,325；BV1H5ivB4EAp（数理分享，中配）1,652；BV1zMUtBhER9（AI译片君，中配）1,414；BV11S91YyEJ7（爱摸鱼的月萌）320 | |
| Welch Labs Grokking | BV1c3736jEpG（旁白_B，中配） | 22,888 |
| StatQuest Transformer / Decoder-only / 编程实现 | BV1Sr421w7ZE、BV1Gx4y1b7YD、BV1DmDgYEEBx（StatQuest 官方账号，官方双语） | 65,320 / 46,924 / 25,954 |
| Karpathy Deep Dive | [BV16cNEeXEer](https://www.bilibili.com/video/BV16cNEeXEer)（KrillinAI俊希）386,132；BV1kPNpeTEQ5（AlphaSu，中英精校）15,934；BV11vJ962ErR（阿文2036，顶级中配）16,064 | |
| Karpathy Zero to Hero 全系列 | BV1mqrTBvEaf（常青藤中英字幕课程，重制版）116,404；BV11yHXeuE9d（同 UP 主，旧版）79,545 | |
| Karpathy GPT-2 复现 / Tokenizer | BV12s421u7sZ（Web3天空之城，精校中英）69,801；BV1wt421h7Cx（同 UP 主）18,059 | |
| Umar Jamil 系列 | 常青藤中英字幕课程：Transformer BV1S84seCEzo 15,663；LLaMA 2 BV1Utpne9E31 6,514；RLHF BV14v4segEZo 7,168 | |
| Jia-Bin Huang | ubilier：GQA/MLA/DSA BV1kudFBkE3Y 1,842；一摩尔炸鸡翅：DeepSeek V4 BV1rC9SByEmw 2,862 | |

可供 B 站调研核对的线索：
- 3B1B 第 5、6 章在 B 站官方双语版约 83 万、96 万播放，YouTube 原版 1,175 万、499 万。第 6 章在 B 站反超第 5 章，YouTube 上相反。
- Welch Labs 在 B 站最火的是 scaling law 那集，三个搬运版本合计约 47 万；MLA 那集在 YouTube 102 万，B 站 5 个搬运版本合计约 1.5 万。
- Jia-Bin Huang、Umar Jamil 的硬核内容在 B 站有搬运，但播放都在几千到一万多。
- YouTube 评论里有中文观众的直接反馈：“这视频真无敌了！一步步跟着推导公式一下子就搞懂了”（7，Jia-Bin FlashAttention）；“I've never seen anything like it in China”（4，Jia-Bin 线性注意力）；“I've noticed that most Chinese teachers usually just use a single image and explain concepts verbally, which feels quite rigid.”（1，Maarten MoE）。
