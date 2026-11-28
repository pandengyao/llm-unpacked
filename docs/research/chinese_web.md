# 中文互联网 LLM 原理图文与交互作品调研

调研日期：2026-11-24。范围：中文交互式网站、中文开源教程仓库、中文博客图文（重点是苏剑林的科学空间）、中文读者反复问的问题。B 站视频不在范围内。

方法与限制：
- 搜索用 cn.bing.com（`web.py`）和百度（`baidu.py`）。GitHub 星数用 `gh api` 在 2026-11-24 查询。
- 知乎正文 WebFetch 返回 403，curl 也只拿到 584 字节的空壳页。知乎条目只用搜索摘要，赞数一律写“未查到”。按协调方要求，后半程不再搜知乎和公众号，前面已搜到的保留。
- 科学空间（kexue.fm）可以直接抓取。文中的“评论数”是抓取评论区全部分页后数到的条数（含回复）。
- “讲解深度”分三档：**怎么算**（只给公式、流程、代码）；**为什么**（解释设计动机或推导出处）；**对比**（和替代方案比较，给出取舍或实验）。

---

## 1. 作品总表

### 1.1 中文交互式 / 可视化网站

| # | 名称 | 网址 | 作者/团队 | 主题 | 形式 | 热度 | 组织方式 | 讲解深度 |
|---|---|---|---|---|---|---|---|---|
| 1 | Transformer Explainer 中文离线版 | https://github.com/CDUT-AI-Club/transformer-explainer | 成都理工 AI 社团（CDUT-AI-Club） | GPT-2 全流程：词向量、多头注意力、MLP、温度与 Top-k/Top-p 采样 | 交互网页（需本地运行） | 0 星（2026-11-18 更新） | 照搬上游 Polo Club 的单页布局，加 20 页图文教材 | 怎么算。把模型换成中文 GPT-2（`uer/gpt2-chinese-cluecorpussmall`），一个汉字一个词元，能看 12 层 × 12 头的真实注意力。没有在线地址，权重 456 MB 不随仓库分发，原模型没有许可证标签 |
| 2 | LLM 可视化演示（中文版） | https://github.com/czhixin/llm-viz-cn ，在线站 http://llm-viz-cn.iiiai.com/llm | “AI探索官”（czhixin） | bbycroft llm-viz 的中文翻译：GPT 结构 3D 数据流 | 交互网页（3D） | 155 星；最后推送 2025-06 | 沿用原版逐步漫游 | 怎么算。只演示数据怎么流动。本次访问在线站无响应 |
| 3 | Attention Lab · 真正理解 Transformer | https://jeezliu.github.io/attention-lab/ | jeezliu | Transformer 入门：注意力、正弦位置编码、张量形状、生成与采样 | 交互网页（原生 JS + KaTeX） | 1 星（2026-11 更新） | 10 节课、62 个小节、30 道练习、4 个交互实验 | 怎么算，加少量为什么。README 称每课有手算、维度追踪、自我解释题和测验。没有覆盖 RoPE、GQA 等现代结构 |
| 4 | llm-engine-viz · SGLang 推理机制可视化 | https://kevinez06.github.io/llm-engine-viz/ | KevinEZ06，与 Datawhale《zero-to-sglang》课程对应 | 推理工程：连续批处理、PagedAttention、KV 调度（Swap 到 CPU）、RadixAttention、MTP 推测解码、TP/DP/EP、PD 分离、Ring/CP、Mooncake 全局 KV、GPU SIMT | 交互网页（按钮步进，每页一个机制） | 7 星（2026-11-14 更新） | 按问题组织，页面标题直接是问题，例如“如何平衡长短请求的处理速度”“Prefill 如何复用前缀减少重算” | 为什么，加对比。每页先讲问题，再对比方案，例如静态批和连续批。是本次找到的唯一一个中文推理工程交互站 |
| 5 | Transformer 原理可视化演示器 | http://app-7iobun54b0n5.appmiaoda.com/ | 未查到（托管在百度秒哒） | Transformer 四个步骤：嵌入、多头注意力、FFN、残差+LN | 简单交互网页 | 未查到 | 按步骤 | 怎么算，内容很浅 |
| 6 | LLMTheory | https://github.com/wxmou/LLMTheory | wxmou | LLM 工作流程（分词、嵌入等）3D 演示 | 交互网页（Three.js，作者说明用 Claude Code 生成） | 0 星 | 按流程 | 怎么算 |
| 7 | 其他 Transformer Explainer 汉化分支 | https://github.com/ZeeBJ/transformer-explainer-7D 等 | 个人 | 同上游 | 交互网页 | 0～1 星 | 同上游 | 怎么算 |
| 8 | Transformer Explainer 使用指南 | https://www.cnblogs.com/muziji/p/19569103 | 木子吉（博客园） | 英文原版 Transformer Explainer 的中文使用说明 | 图文 | 未查到 | 按界面区域讲 | 怎么算 |

对照（英文原版，不是中文作品）：poloclub/transformer-explainer 9,210 星，源码里没找到中文语言包；bbycroft/llm-viz 5,600 星。搜到的 FlashAttention 逐步可视化 hebangwen/flash-attention-vis（0 星）界面是英文。

### 1.2 中文开源教程仓库

| # | 名称 | 网址 | 作者/团队 | 主题 | 形式 | 热度（星） | 组织方式 | 有无动画/交互 | 讲解深度 |
|---|---|---|---|---|---|---|---|---|---|
| 9 | happy-llm | https://github.com/datawhalechina/happy-llm | Datawhale（宋志学、邹雨衡等） | 从零构建大模型：NLP 基础、Transformer、预训练模型、动手实现 LLaMA2、训练、RAG/Agent、Agentic-RL | 仓库 + 在线文档 | 35,078 | 按章节（8 章 + Extra Chapter 博客） | 无；第二章 Transformer 全文只有 7 张静态图 | 怎么算 + 代码。√d_k 只用一句话带过（“softmax 容易受影响……影响梯度稳定性”）。第五章 RoPE 只讲代码怎么算 cos/sin，不讲为什么这样能表示相对位置 |
| 10 | so-large-lm（大模型基础） | https://github.com/datawhalechina/so-large-lm | Datawhale | 基于斯坦福 CS324：能力、架构、数据、训练、并行、安全伦理、Agent、Llama 家族 | 仓库 + 在线文档 | 7,795 | 按章节（14 章） | 无 | 怎么算，偏综述。架构只占一章（ch03） |
| 11 | llms-from-scratch-cn | https://github.com/datawhalechina/llms-from-scratch-cn | Datawhale（陈可为等） | 按 rasbt 的书从 0 写 GPT；另有 ChatGLM3/4、Llama3、RWKV v2–v6、MiniCPM 的 notebook | 仓库（notebook） | 4,475 | 前半按章节，后半按模型 | 无 | 怎么算 + 代码 |
| 12 | tiny-universe（大模型白盒子构建指南） | https://github.com/datawhalechina/tiny-universe | Datawhale | 手搓 Tiny Transformer、Tiny Llama3、RAG、Agent、Eval、Diffusion，以及 Qwen 源码博客 | 仓库 | 5,150 | 按模块 | 无 | 怎么算 + 代码 |
| 13 | llm-algo-leetcode（大模型算法与系统教程） | https://github.com/datawhalechina/llm-algo-leetcode | Datawhale | 从 PyTorch 到 Triton 再到 CUDA；含推理优化路线（FlashAttention、PagedAttention、cache）和架构演进专题 | 仓库（notebook） | 818 | 按难度分层，另有主题路线 | 无 | 怎么算 + 工程实验；有“为什么要这样写”的定位，但多个专题还在建设中 |
| 14 | zero-to-sglang | https://github.com/datawhalechina/zero-to-sglang | SGLang × Datawhale 官方课程 | 推理入门：prefill/decode、GPU、KV Cache、Benchmark，然后手写 mini-sglang，再读 SGLang 源码 | 仓库 + 在线课程（中英） | 2,363 | 按部分（概念 → 手写 → 源码） | 正文无；配套交互站是 #4 llm-engine-viz | 为什么 + 怎么写 |
| 15 | 动手学大模型（dive-into-llms） | https://github.com/Lordog/dive-into-llms | 上海交大团队 | 微调部署、提示、知识编辑、数学推理、水印、越狱、多模态、GUI Agent、RLHF 安全 | 仓库（课件 + notebook） | 61,188 | 按应用/安全专题 | 无 | 实践为主，基本不讲模型内部结构 |
| 16 | minimind 及其解读仓库 | https://github.com/jingyaogong/minimind ；解读：Tongyun1/from-minimind-to-more、hans0809/MiniMind-in-Depth | jingyaogong；解读作者为社区个人 | 2 小时训 64M 模型；解读覆盖 tokenizer、RoPE、MoE、KV Cache、SFT、LoRA、DPO | 仓库 | 69,814；解读 1,886 和 1,245 | 按训练流程 | 无 | 怎么算 + 源码 |
| 17 | LLM-RL-Visualized | https://github.com/changyeyu/LLM-RL-Visualized | changyeyu（《大模型算法》作者） | 100+ 原创原理图：LLM 结构、解码、SFT/LoRA、RLHF、PPO/GRPO/DPO、RAG | 静态图（SVG/PDF） | 5,038 | 按主题 | 有图无交互 | 怎么算（结构图），解释放在配套书里 |
| 18 | LLMs-Zero-to-Hero + 博客 yuanchaofa.com | https://github.com/bbruceyuan/LLMs-Zero-to-Hero ，https://yuanchaofa.com | 袁超法（chaofa） | 手写 nanoGPT、MoE 演进、MLA 无吸收版和矩阵吸收版、激活函数从 ReLU/GELU 到 SwiGLU、手写 RoPE/GQA | 仓库 + 博客 + B 站 | 2,331（另有 Hands-On-LLMs-CN 3,044） | 按专题，多篇用“××的进化之路”组织 | 博客 RoPE 篇有可视化图；无交互 | 怎么算 + 对比（按演进路线串起替代方案） |
| 19 | llm_interview_note | https://github.com/wdndev/llm_interview_note | wdndev | LLM 算法岗知识点与面试题 | 仓库 + 在线文档 | 15,424 | 按知识点 / 面试题 | 无 | 怎么算，答案式短段落 |
| 20 | llm-action | https://github.com/liguodongiot/llm-action | 李国东 | 训练、微调、推理工程实战与原理（链接到作者知乎专栏） | 仓库（索引） | 25,304 | 按工程环节 | 无 | 怎么做，偏实战 |
| 21 | AISystem | https://github.com/Infrasys-AI/AISystem | ZOMI 酱团队 | AI 系统全栈：AI 芯片、编译器、推理系统与引擎、框架 | 仓库 + 文档 + 视频课件 | 18,207（最后推送 2025-09） | 按系统层次 | 课件 PPT，无交互 | 为什么 + 怎么算，偏系统 |
| 22 | AI-fundamentals | https://github.com/ForceInjection/AI-fundamentals ，站点 forceinjection.github.io | ForceInjection | GPU 与互连、集群运维、推理系统；有《HiCache 深入详解》《从 MLA 到 CSA + HCA：DeepSeek 注意力架构的进化之路》等长文 | 仓库 + 站点 | 3,544 | 按技术栈层次 | 少量静态图 | 为什么 + 演进。MLA 到 CSA+HCA 一文按“每代只解决一个核心瓶颈”组织 |
| 23 | AIInfraGuide | https://github.com/caomaolufei/AIInfraGuide | caomaolufei | AI Infra 全栈：CUDA 算子、分布式训练、推理优化（nano-vllm 源码、投机解码、PD 分离）、面试题 | 仓库 + 站点 | 3,412 | 按模块（4 大模块 + 面试宝典） | 静态图 | README 称遵循“先白话后术语” |
| 24 | 中文翻译书系列 | skindhu/Build-A-Large-Language-Model-CN；MLNLP-World/LLMs-from-scratch-CN；bbruceyuan/Hands-On-Large-Language-Models-CN | 社区译者 | 英文书中文翻译 | 仓库 | 4,197 / 3,100 / 3,044 | 按原书章节 | 无 | 同原书 |
| 25 | LLM 101（LLM-101-CN） | https://boots-coder.github.io/LLM-101-CN/ | boots-coder | 含“高效注意力：线性、稀疏与混合”页：线性注意力、Delta Rule、GDN、DSA lightning indexer、SWA、混合层、2026 年各家选择 | 站点 | 38 | 按主题；每页有“苏格拉底时刻”和“常见问题 & 面试考点” | 静态 | 为什么 + 对比（三条路线并列） |
| 26 | 知序 · LLM 学习手册（Atlas） | https://meko1.github.io/llm-interview-guide/ | Meko1 | 能力地图：线性注意力与混合架构、投机解码等 | 站点 | 43 | 按岗位、主题和阅读层级 | 静态 | 怎么算 + 工程判断 |
| 27 | SGLang 学习手册 | https://jwzheng96.github.io/sglang-learning/ | jwzheng96 | SGLang 9 部分工程笔记，RadixAttention 等，对照源码 | 站点 | 44 | 按引擎模块 | 静态 | 怎么算 + 源码 |
| 28 | llama.cpp 图解教程 | https://verdenmax.github.io/llama-cpp-visual-guide/ | verdenmax | llama.cpp 全项目图解，第 34 课投机解码 | 站点（中英双语） | 5 | 按课时 | 静态图 | 为什么。投机解码课有“深入：bonus token 与‘不改变输出’”和“自测·想一想为什么这么设计” |
| 29 | 动手学深度学习（d2l-zh） | https://zh.d2l.ai | 李沐等 | 深度学习通识，含注意力与 Transformer 章节 | 书 + 仓库 | 82,699（最后推送 2024-07） | 按章节 | 可运行代码，无交互动画 | 怎么算 + 部分为什么；不覆盖 2023 年以后的 LLM 结构 |

### 1.3 中文高质量图文（博客、技术社区）

| # | 名称 | 网址 | 作者/团队 | 主题 | 形式 | 热度 | 组织方式 | 讲解深度 |
|---|---|---|---|---|---|---|---|---|
| 30 | 科学空间：Transformer 升级之路系列（1–21） | https://kexue.fm/archives/8265 等 | 苏剑林 | Sinusoidal 溯源、RoPE（第 2 篇）、二维 RoPE、长度外推、β 进制（第 10 篇）、ReRoPE、RoPE 底数选择、第二类旋转位置编码、MLA 好在哪里（第 20、21 篇） | 图文（公式为主，图很少） | RoPE 原文评论区 85 条 | 系列连载，篇与篇互相引用 | 为什么 + 对比，推导和实验都有 |
| 31 | 缓存与效果的极限拉扯：从 MHA、MQA、GQA 到 MLA | https://kexue.fm/archives/10091 | 苏剑林 | KV Cache 瓶颈、MQA、GQA、MLA、解耦 RoPE、矩阵吸收 | 图文 | 评论区 64 条（7 页） | 按演进史，每一步都说清解决了什么问题 | 为什么 + 对比 |
| 32 | Attention 缩放三篇 | https://kexue.fm/archives/8620 ，https://kexue.fm/archives/8823 ，https://kexue.fm/archives/9812 | 苏剑林 | 为什么除以 √d：分别从初始化与方差、熵不变性、梯度最大化三个角度 | 图文 | 评论区 35 / 25 / 未统计 | 同一问题写三篇 | 为什么 + 新方案 + 外推实验 |
| 33 | MoE 环游记（1–9） | https://kexue.fm/archives/10699 等 | 苏剑林 | MoE 几何意义、负载均衡、无辅助损失、动态激活、门控归一化 | 图文 | 未统计 | 系列 | 为什么 + 对比 |
| 34 | 线性注意力系列 | https://kexue.fm/archives/11033 ，/11486 ，/11320 ，/11823 ，/11945 | 苏剑林 | 线性注意力简史、为什么 DeltaNet 要加 L2 Normalize、为什么线性注意力要加 Short Conv、把 Softmax Attention 线性化为 GDN、让 GDN2 更稳定 | 图文 | 简史一文评论区 32 条 | 先写总览，再单篇解释细节 | 为什么 |
| 35 | 架构“为什么”单篇 | https://kexue.fm/archives/9529 （另有 FAQ /9547），/9009 ，/11848 ，/11750 | 苏剑林 | 为什么 LLM 都是 Decoder-only、为什么 Pre Norm 效果不如 Post Norm、Kimi K3 的 MoE 和 Attention 取舍、DeepSeek V4 的 tid2eid | 图文 | Decoder-only 评论区 20 条 | 单篇回答一个问题 | 为什么 + 控制变量实验 |
| 36 | 探秘 Transformer 系列（27 MQA&GQA、28 DeepSeek MLA 等） | https://www.cnblogs.com/rossiXYZ/p/18827618 | 罗西的思考（博客园） | MLA 原理、低秩联合压缩、权重吸收、解耦 RoPE、源码与优化代码 | 图文（长文） | 未查到 | 系列，每篇按“问题 → 现状 → 改进思路 → 代码”展开 | 怎么算 + 部分为什么，源码级 |
| 37 | 从 Full Attention 到 Gated DeltaNet：Qwen3.5 线性注意力 | https://dingfen.github.io/2026/09/19/2026-9-19-gdn/ | 峰子（个人博客） | 线性注意力 → recurrent state → Delta Rule → GDN，以及 Qwen3.5 为什么还要保留 Full Attention | 图文 | 未查到 | 按推导顺序 | 为什么，有“为什么突然这么复杂？”这样的小节 |
| 38 | Linear Attention 入门：从核技巧到 Delta Rule 与 KDA；线性注意力从头到尾讲清楚 | https://lyf-00.github.io/paper-notes/wiki/Linear-Attention-Primer.html ，https://lilfry09.github.io/ai/linear-attention-from-scratch/ | 个人博客 | 线性注意力、RNN 视角、Delta Rule、KDA | 图文 | 未查到 | 按推导顺序 | 为什么（推导） |
| 39 | FlashAttention 全版本演进 v1 → v4 | https://chengenbao.github.io/notes/flashattention/ | chengenbao | IO 感知、分块、online softmax、v2/v3/v4 与硬件协同 | 图文 | 未查到 | 按版本 | 为什么 + 版本对比 |
| 40 | RadixAttention 系列文章 | https://pinghaoyang.com.cn/articles/insights/posts/radixattention/ ；https://forceinjection.github.io/09_inference_system/kv_cache/01_concepts/02_prefix_caching/01_radix_attention.html | 个人博客 | 前缀树复用 KV、LRU 淘汰、与 vLLM APC（哈希）对比 | 图文 | 未查到 | 按原理 → 实现 → 对比 | 怎么算 + 对比 |
| 41 | HiCache 资料 | https://docs.sglang.com.cn/advanced_features/hicache_design.html ；https://developer.aliyun.com/article/1694073 | SGLang 中文文档；阿里云 Tair 团队 | 三级 KV 缓存（GPU/CPU/存储）、全局调度 | 官方文档 / 厂商文章 | 未查到 | 按系统组件 | 怎么做 |
| 42 | DeepSeek V4 模型原理；DSA 解读 | https://cloud.tencent.com/developer/article/2666581 ；https://blog.csdn.net/yjc060228/article/details/153269148 | 腾讯云社区作者；CSDN 作者 | CSA 的 KV Compressor（每 4 个 token 压成 1 个）、HCA；DSA 的 lightning indexer | 图文 | 未查到 | 按技术报告顺序 | 怎么算，多为复述技术报告 |
| 43 | 投机采样为什么能保持同分布：用三个词元把残差算出来 | https://blog.csdn.net/iymei4986533030/article/details/168978832 | CSDN 作者 | 拒绝采样的无损性，用 p=(0.5,0.3,0.2)、q=(0.2,0.5,0.3) 的具体数字演算 | 图文 | 未查到 | 单题 | 为什么（数值例子） |
| 44 | 知乎专栏（只看了搜索摘要，正文 403） | p/16730036197《deepseek技术解读(1)-彻底理解MLA》；p/642962397《万字长文详解FlashAttention v1/v2》；p/676655352《Flash Attention原理详解(含代码讲解)》；p/647109286《十分钟读懂旋转编码（RoPE）》；p/651359908《大模型推理妙招—投机采样》；p/1959636888123049941《十分钟读懂 DeepSeek-V3.2 稀疏注意力 DSA》；p/678921340《RadixAttention 和 SGLang》；p/1993783072198509431《SGLang学习：HiCache（一）》；p/662498827《看图学KV Cache》；p/1906271294518956419《Qwen 3技术报告详细解读》；p/2015453121527181591《Gate Attention 与 Gate DeltaNet 详解》 | 各作者 | 见标题 | 图文 | 赞数未查到 | 未查到 | 未查到（没读到正文） |
| 45 | 公众号文章（只看了搜索结果，由另一个 agent 负责） | 《终于有人将 Transformer 可视化了!》（2024-10-05，介绍 Transformer Explainer）；《深度干货!一图彻底理解MLA的计算过程》 | 未查到 | 见标题 | 图文 | 未查到 | 未查到 | 未查到 |

补充：百度百科已经有“压缩稀疏注意力”“重度压缩注意力”“Lightning Indexer”“Gated DeltaNet”“RadixAttention”“KV Cache 卸载与复用技术”等词条，只给定义。CSDN、腾讯云、51CTO 上有大量 DSA、Kimi K2、Kimi Linear、Mooncake、PagedAttention、MTP 的解读，抽看的几篇大多是按技术报告顺序复述。

---

## 2. 中文读者反复问到的问题

下面的问题要么在多个来源里重复出现，要么科学空间评论区有多人追问。科学空间评论引用的是评论原文的意思。

1. **attention 为什么要除以 √d，而不是 d 或别的数？**
   - 知乎问题“transformer中的attention为什么scaled?”（https://www.zhihu.com/question/339723385 ，百度结果中出现）。
   - CSDN《为什么self-attention除以根号dk而不是其他值》、CSDN《五分钟看懂attetion为什么要除以根号dk》、博客园《self-attention为什么要除以根号d_k》、百度知道同题、知乎专栏《大模型算法工程师经典面试题：为什么在softmax之前要对attention进行scaled》（p/717645476）。
   - kexue.fm/archives/8620 评论：“q·k 的方差不是 d 吗，那为什么除的是根号 d，不是除 d 就能使方差为 1 了？”（混淆了方差和标准差）。kexue.fm/archives/8823 评论：“缩放因子过大为什么会导致梯度消失？”
   - 说明：主流教程只给“防止 softmax 饱和、梯度变小”一句话，读者既不清楚方差怎么算，也不清楚 scale 太小同样不行。

2. **RoPE 到底在做什么？为什么旋转就能表示相对位置？**
   - kexue.fm/archives/8265 评论区（85 条）反复问：式 (5)(6) 的第二个等号为什么成立；式 (14)(15) 怎么推出来；为什么不同维度分组的 θ 不一样；远程衰减曲线为什么振荡、影响大不大；有人用随机向量旋转 K，没观察到远程衰减；RoPE 该作用在 x 上还是 q、k 上；交错和前后半两种实现方式“众说纷纭”；QK-Norm 放在 RoPE 前还是后；“复变函数课也上了一学期，怎么就想不到这个 idea？”
   - CSDN《图解RoPE远程衰减特性》《浅析RoPE旋转位置编码的远程衰减特性》、奇绩创坛《探究RoPE中的远程衰减性》、百度知道同题。
   - kexue.fm/archives/10091 评论：用 GQA 时 RoPE 要不要适配；HF 的 DeepSeek 实现里 `apply_rotary_pos_emb` 为什么要先 view 再 transpose。

3. **MLA：为什么不能直接配 RoPE？矩阵吸收为什么只在推理时用？**（kexue.fm/archives/10091 评论区，多人问同类问题）
   - 为什么推理时要把 W_q 和 W_k 合并？分两次乘不是更省计算吗？
   - 训练时为什么不用吸收后的形式？
   - 解耦 RoPE 后，第二部分的 q·k 会不会也没法合并成固定矩阵？
   - 为什么 k 的 RoPE 部分从 h_t 算，而不是从 c_t 算？
   - 推理时 MLA 是不是就等于 MQA？和 MQA 有什么区别？
   - c_i 是不是就是压缩后的 x_i？等于把 KV Cache 换成了 x Cache？
   - KV Cache 变小真的能加快推理吗？
   - 相关博文也围绕这一点：CSDN / 博客园《MLA计算流全图解&吸收矩阵对比分析》，袁超法《从代码和公式角度理解 DeepSeek MLA 的矩阵吸收》。

4. **GQA 的分组到底怎么分？为什么效果损失不大？**
   - kexue.fm/archives/10091 评论指出“分成 g 组”和“每 g 个头一组”两种说法容易混。
   - 百度结果中的古月居《手撕大模型 | MQA 和 GQA 原理解析》、51CTO《MHA -> GQA：提升 LLM 推理效率》都在讨论 GQA 的精度损失。

5. **FlashAttention 计算量没减少，为什么更快？**
   - CSDN《【AI面试】小白理解大模型:Flash Attention并不能减少计算量,为什么能提升推理速度?》、51CTO《Flash Attention详解》、腾讯云《Flash attention 为什么那么快?》、知乎专栏《FlashAttention 为什么这么快?》（p/20190999500）。
   - 什么值得买的文章提到“N < 512 时 FlashAttention 收益微乎其微”。说明读者想知道什么时候它才有用，也就是 memory-bound 的条件。

6. **KV Cache 为什么只缓存 K、V，不缓存 Q？**
   - CSDN《大模型推理中 KV Cache为什么没有Q Cache》、CSDN《为什么KV cache不缓存Q?》、知乎专栏 p/2008990256578442264、百度文库、CSDN 文库都有同题。

7. **为什么现在的 LLM 都是 Decoder-only？**
   - 知乎问题 https://www.zhihu.com/question/588325646 （在搜索结果中出现，2026-11 仍有新回答）。
   - 苏剑林写了 kexue.fm/archives/9529，之后又写了 FAQ 篇 /9547。评论里有人问 LoRA 的低秩前提和“下三角满秩”是否冲突。

8. **为什么用 LayerNorm 不用 BatchNorm？Pre-Norm 和 Post-Norm 哪个好？**
   - 知乎问题“transformer 为什么使用 layer normalization，而不是其他的归一化方法？”（知乎专栏 p/492803886 的参考链接里引用）。
   - CSDN《BatchNorm和LayerNorm——通俗易懂的理解》说“很多人知道 BN 用于 CV、LN 用于 NLP，但不理解原因”。
   - 苏剑林专门写了 kexue.fm/archives/9009《为什么Pre Norm的效果不如Post Norm？》。

9. **为什么 LLM 用 SwiGLU 而不是 ReLU？**
   - 腾讯云《为什么所有主流LLM都使用SwiGLU?》、CSDN 问答《Llama2的MLP层为何采用SwiGLU激活而非ReLU?》、知乎专栏 p/691227850、什么值得买《为什么现在的大模型要高精度跑GeLU或SwiGLU,而不是改回ReLU跑低精度?》。

10. **投机解码为什么不改变输出分布？为什么多算几个 token 几乎不多花时间？**
    - CSDN《投机采样为什么能保持同分布》、CSDN《投机解码深度解析》中的“1.3 为什么是‘无损加速’”、掘金《图解投机解码:为什么大模型多算 7 个 token,几乎不多花时间?》、llama.cpp 图解教程第 34 课“深入：bonus token 与‘不改变输出’”。

11. **线性注意力 / DeltaNet：为什么要让 S·k 逼近 v？为什么要 L2 Normalize 和 Short Conv？混合架构为什么还要保留全注意力？**
    - kexue.fm/archives/11033 评论：“为何 Delta Net 要鼓励 Sk = v 呢？这是一个困惑我很久的问题”；“DeltaNet 能学到 full attention 的 attention pattern 吗？”；“最早的线性 Attention 对应的损失函数是怎么来的？”
    - 苏剑林专门写了 /11486（为什么加 L2 Normalize）和 /11320（为什么加 Short Conv）。
    - 峰子博客有一节“Qwen3.5 为什么还需要 Full Attention？”。

12. **MoE 为什么必须做负载均衡？专家真的学到了专门知识吗？**
    - 百度结果中的 CSDN《MoE 负载均衡详解》、CSDN《DeepSeek 训练提到的Auxiliary-Loss-Free Load Balancing是什么?》、百家号《当大模型的大脑被拆成许多小专家,第一次看清了“个性化”住在哪里》。
    - 苏剑林《MoE环游记：2、不患寡而患不均》专门讨论这一点。

13. **MLA 为什么比 GQA 好？**
    - kexue.fm/archives/10091 评论问 DeepSeek-V2 说 MLA 比 MHA 强的依据是什么。
    - 苏剑林在 /10907 开头写，他们试过很多 KV Cache 相同甚至更大的变体，效果都不如 MLA，于是做实验找原因。评论里接着问：增大 head_dim 有效是不是只因为模型小？各组 loss 差距是否显著？

---

## 3. 中文内容的空白

### 3.1 完全没有中文交互式讲解的主题

在中文网页搜索（必应、百度）和 GitHub 搜索中，下列主题都没找到中文交互作品：

- **RoPE**：只有 CSDN 上的 Python 动画脚本文章和静态动图。没有一个中文网页能让读者拖动位置 m、n 或频率 θ_i，看到 q·k 只随 m−n 变化，也看不到 base 和外推的关系。
- **MHA / MQA / GQA / MLA 的 KV Cache 对比**：只有静态流程图（博客园、CSDN、公众号的“一图看懂 MLA”）。没有能调 head 数、组数、latent 维度并实时看 KV Cache 大小和计算量的页面，也没有演示矩阵吸收前后计算顺序的页面。
- **FlashAttention**：中文只有“用 Excel 表格理解分块”的 CSDN 文章。唯一搜到的逐步可视化（hebangwen/flash-attention-vis）是英文界面、0 星。online softmax 的逐块重缩放没有中文交互。
- **MoE 路由与负载均衡**：没有交互演示。
- **线性注意力 / DeltaNet / GDN / KDA**：2026 年有几篇不错的中文推导博客（峰子、lyf-00、lilfry09、苏剑林），但都是静态的。“状态矩阵 S 怎样被写入和改写”正适合做交互，目前没有。
- **DSA、DeepSeek V4 的 CSA/HCA、NSA、SWA / attention sink**：没有交互。
- **ViT**：只有 patch embedding 的静态图文。
- **投机解码的接受/拒绝**：中文只有 llm-engine-viz 的 MTP 页，侧重流程。搜到的接受/拒绝交互演示 specdecode-lab 是英文、0 星。

### 3.2 有中文交互但很薄或不好用

- **Transformer 整体流程**：两个汉化版都有门槛。中文 Transformer Explainer（CDUT）要本地构建并自备 456 MB 权重，原模型还没有许可证；llm-viz-cn 的在线站本次访问无响应。Attention Lab（1 星）有 4 个小实验，但不涉及现代结构。另外，这些作品和英文原版一样，都在演示数据怎么流动，没有回答“为什么这样设计”。
- **推理工程**：llm-engine-viz（7 星）是唯一按问题组织的中文推理交互站，覆盖 Radix、Paged、连续批、PD 分离、Mooncake。热度很低，没有单独讲 HiCache 的分层缓存，也没有讲 FlashAttention。

### 3.3 中文图文也缺少直观讲解的主题

- **DSA / CSA / HCA（DeepSeek V3.2、V4）**：主要是 CSDN、腾讯云复述技术报告，加百度百科词条。只找到 forceinjection 一篇按演进逻辑写的长文。lightning indexer 为什么能用很小的代价近似 top-k，没有找到讲清楚的中文文章。
- **Kimi 架构**：K2 的中文解读集中在参数规模和 MuonClip（阿里云、CSDN、火山引擎）。K3（KDA + MLA + Stable LatentMoE + AttnRes）只有苏剑林本人的 /11848。没有找到解释 Kimi 为什么这样组合的第三方中文讲解。
- **Qwen3 / Qwen3.5 架构**：多数文章只罗列改动（QK-Norm 取代 QKV-bias、混合 GDN）。为什么去掉 bias、QK-Norm 解决什么问题，基本没人讲。
- **HiCache、KV Cache 卸载、Mooncake**：中文以官方文档、厂商文章、论文解读和配置调优为主。缺少从“HBM 放不下多少 KV、哪种访问模式值得卸载”讲起的直观解释。
- **为什么 SwiGLU、为什么 RMSNorm**：有不少问答文章，但多停在“效果好、更稳定”，很少给对比实验或推导。苏剑林讨论过 GLU 和 Norm，但不是面向入门读者写的。

### 3.4 组织方式和深度上的空白

- 高星中文教程几乎都按章节组织（NLP 基础 → Transformer → 预训练 → 训练 → 应用，例如 happy-llm、so-large-lm），或者按模型组织 notebook（llms-from-scratch-cn）。没有一个高星教程按“设计问题 → 候选方案 → 取舍和证据”组织。少数按问题组织的作品星数都很低：llm-engine-viz 7 星，LLM-101-CN 38 星，llama.cpp 图解 5 星。
- Datawhale 主力教程对关键“为什么”讲得很浅：happy-llm 的 √d 只有一句话，RoPE 只讲代码。读者想要的“为什么”目前主要靠苏剑林的博客，但他的文章以公式为主，评论区显示很多读者卡在推导的某一步。
- 新架构（GDN、DSA、CSA、KDA）的中文内容更新快，但都是静态图文，互相复述。

---

## 4. 苏剑林等作者讲“为什么”的方法，哪些可以借鉴

### 4.1 苏剑林（科学空间）

1. **先写出想要的性质，再把公式反推出来。** RoPE 原文（/8265）开头先提要求：“通过绝对位置编码的方式实现相对位置编码”。写成恒等式就是 ⟨f(q,m), f(k,n)⟩ = g(q,k,m−n)，然后用复数的模和辐角求解，旋转是解出来的结果，不是事先给定的。网站可以照这个顺序做：先让读者看到“内积只依赖 m−n”这个要求，再引出旋转。

2. **先指出标准解释的漏洞，再补上。** /9812 开头直说，常见的 √d 推导“纯粹是基于‘均值为 0、方差为 1’就会更好的信仰”。接着指出 scale 等于 0 时同样会梯度消失，所以太大太小都不行。然后用 softmax 梯度的 L1 范数作为优化目标，数值求解得到最优缩放约为 0.84√(log n)，n 在很大范围内时最优值在 2～3 之间。这正好回答了第 2 节的问题 1。

3. **同一个问题从几个角度各写一篇。** 关于 √d 有三篇：/8620 从初始化和方差讲，/8823 从熵不变性讲并推出新因子 log₅₁₂n/√d（训练长度 64 时，外推到 256 的 MLM 准确率从 23.02 提高到 34.04），/9812 从梯度最大化讲。网站可以为一个结构准备几种视角，让读者切换。

4. **按演化史串起替代方案，每一步只回答一个问题。** /10091 先单独用一节讲“为什么降低 KV Cache 如此重要”：显存要放参数、激活和随长度增长的 KV Cache；部署原则是“能一张卡部署的，就不要跨多张卡”；卡内带宽大于卡间，卡间又大于机间。然后按 MHA → MQA → GQA → MLA 往下讲，每步说明省了什么、损失了什么。讲到 MLA 和 RoPE 不兼容，再引出解耦 RoPE。/11033《线性注意力简史》也用“模仿、创新、反哺”三段串起来。

5. **换一个熟悉的类比，让读者突然理解。** /9675 把 RoPE 看成 β 进制编码：先问“1000 以内的整数怎么输入模型”，讲直接输入和缩放到 0～1 的毛病，再讲十进制分位。之后线性内插和 NTK-aware 外推就变成“进制转换”。/10699 从几何意义（向量模长排序）讲 MoE。

6. **先列猜测，再做控制变量实验。** /10907 先列出三个猜测：增大 head_dims、KV-Shared、Partial RoPE。再做对比：GQA2-128 的 loss 是 2.75，GQA1-256 是 2.72，GQA1-256-PR 是 2.711，MLA 是 2.721。/9529 指出 GPT 和 T5 对比时混了两个变量（双向注意力、参数翻倍），于是自己做 GPT 和 UniLM 的对比，只改注意力模式。网站的“对比”可以直接用这种表格，甚至让读者自己切换变量。

7. **写具体数字和配置。** /10091 直接写 LLAMA2-7b 的 d=4096、h=32、d_k=128，70b 的 d=8192、h=64。具体数字让读者能自己算 KV Cache 大小。

8. **说明自己的边界。** /9529 写道：“笔者目前训练过的模型，最大也就是10亿级别的……下面的内容只是笔者根据一些研究经验，从偏理论的角度强行回答一波。”/10091 写：“主要是笔者水平也有限，唯恐说多错多。”

9. **留一步让读者自己证。** /11486 在推导中写“（请证明这一点）”，并单独写 FAQ 篇（/9547）回应读者。

10. **系列连载，文章互相引用。** “Transformer 升级之路”写到第 21 篇，“MoE 环游记”写到第 9 篇。每篇只回答一个问题，前文结论直接引用。

需要补的地方：苏剑林的文章图很少，几乎全是公式。RoPE 和 MLA 两篇的评论区里，大量提问卡在“某个等号为什么成立”“式 (14) 怎么来的”“为什么训练和推理形式不同”。这些推导步骤正适合改成可交互的逐步演示和数值核对。

### 4.2 其他中文作者的可借鉴做法

- **llm-engine-viz**：每页标题直接是一个问题（“如何平衡长短请求的处理速度”“权重一张卡装不下”），然后把两种方案并排对比。这和网站“讲为什么”的目标最接近。
- **llama.cpp 图解教程**：每课末尾有“自测·想一想为什么这么设计”，还专门讲最容易误解的点（bonus token、“不改变输出”）。
- **LLM-101-CN**：每页有“苏格拉底时刻”（用提问引导）和“常见问题 & 面试考点”。线性、稀疏、滑窗三条路线并列，最后给出“2026 年各家的选择”。
- **AIInfraGuide**：明确遵循“先白话后术语”，先说是什么、为什么需要，再给技术细节。
- **CSDN《投机采样为什么能保持同分布》**：用三个词元的具体概率 p=(0.5,0.3,0.2)、q=(0.2,0.5,0.3) 把残差分布算出来。小例子手算比一般证明更容易记住。
- **袁超法、forceinjection**：用“进化之路”组织（MoE、激活函数、MLA 到 CSA+HCA），每一代只解决一个瓶颈。

---

## 附：未查到或未覆盖的内容

- 知乎文章和问题的赞数、关注数、浏览数：未查到（403）。
- 公众号文章的阅读数：未查到（由另一个 agent 负责）。
- 搜索中没找到 OpenBMB、上海 AI Lab（书生实战营）做的交互式原理教程。它们的公开课和实战营以视频、实操为主（OpenBMB/BMPrinciples 284 星，InternLM/Tutorial 1,983 星）。
- Datawhale 没有找到专门讲模型原理的交互式项目。它唯一相关的交互站 llm-engine-viz 由社区个人制作，与 zero-to-sglang 课程对应。
