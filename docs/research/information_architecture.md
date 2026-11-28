# llm-unpacked 信息架构调研：多入口、不按课程组织的内容网站

调研日期：2026-11-24。每个例子都实际打开过首页和至少一个单页；抓不到的内容在第 5 节列为“未查到”。

## 0. 结论

推荐方案：首页和全站骨架用两张可点击的“解剖图”，一张画模型内部，一张画推理系统。内容的最小单元是“零件页”和“模型页”。零件和模型之间的关系只在数据里写一次，反向列表由构建时自动生成。模型页里的某个零件（例如 DeepSeek 页里的 MLA）嵌入一个“预设版”小交互，再配几句只属于这个模型的说明和一个主条目链接，不复制零件页的原理讲解。投机解码、量化这类主题用多值标签处理，必要时在解剖图上做成“图层开关”，不放进互斥的分类。

---

## 1. 例子

### 1.1 按模型对比结构

#### Raschka：The Big LLM Architecture Comparison

- 网址：https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison
- 组织：一篇长文，按模型分 23 节（DeepSeek V3/R1、OLMo 2、Gemma 3 …… GLM-5、Gemma 4）。每节下面是这个模型有特色的零件，例如“1.1 Multi-Head Latent Attention (MLA)”“1.2 Mixture-of-Experts (MoE)”“3.1 Sliding Window Attention”“12.2 Gated DeltaNet + Gated Attention Hybrid”“13.3 Partial RoPE”。2025-07-19 发布，2026-04-02 最后更新。
- 单节结构：先说这个模型为什么值得看，然后放一张和相近模型并排的架构图（如 Llama 4 Maverick vs DeepSeek V3、gpt-oss-20b vs Qwen3 30B-A3B），再放论文里的消融图，最后是零件小节。全文约 48 张图。
- 互链：文末链到单独的 LLM Architecture Gallery；文中嵌入作者其他文章的卡片和 LLMs-from-scratch 的代码笔记本。
- 局限：一个零件（MLA、QK-Norm、SWA）只在它第一次出现的模型小节里讲，后面的模型只能回指。零件知识被“按模型”切碎了，作者后来做了图集和概念页来补。
- 可借鉴：并排对比图，把同规模的两个模型画在一起，差异处高亮。

#### Raschka：LLM Architecture Gallery（和 llm-unpacked 最接近）

- 网址：https://sebastianraschka.com/llm-architecture-gallery/
- 组织：两类实体。一类是模型卡，132 个，页头写着 2026-11-23 更新。另一类是概念页，首页链到的有 24 个，例如 `/mla/`、`/gqa/`、`/moe/`、`/swa/`、`/mtp/`、`/deepseek-sparse-attention/`、`/csa-hca/`、`/hybrid-attention/`。此外还有工具页：Architecture diff、Memory calculator、KV cache calculations、Attention mechanism distribution、Changes（变更日志）、RSS。
- 首页：顶部是“Compare two models”差异工具（Model A / Model B 两个下拉框），然后是字母序目录，再往下是筛选栏，最后是卡片列表。筛选项有搜索、发布时间、总参数量、Architecture（Dense / MoE / Hybrid / Recurrent）和公司，排序可以按日期、评测分、名称、公司、规模。默认只显示 2026 年以后的模型，点“Load 39 earlier architectures”才展开更早的。
- 模型卡字段：架构图缩略图、规模（总参数 / 激活参数）、上下文长度、词表、许可、日期、Decoder type、Attention、Layer mix（例如 “45 sliding-window + 15 global”）、KV cache / token (bf16)（附 Very low 到 Very high 的档位）、Key detail（一句话）、Related concepts 标签（链到概念页）、Model A / Model B / Jump to diff / Estimate memory 按钮。
- 概念页（以 MLA 为例）：顶部摘要框有三栏 “Core move / Practical benefit / Example architectures”。Example architectures 列出 DeepSeek V3、Kimi K2、GLM-5 等用到 MLA 的模型，每个都链到图集里对应卡片的锚点（如 `#card-kimi-k2`）。正文三节：“Compression, Not Sharing”“Ablation Studies”“How It Spread After DeepSeek”。全页 4 张静态图，没有交互。链到 GQA、DSA 概念页和 LLMs-from-scratch 的 MLA 章节，没有上一篇/下一篇。这份模型列表是手写还是自动生成，页面上看不出来。
- 模型 fact sheet（`/models/<slug>/`）：分“Architecture and specifications”“Training and benchmarks”“Further reading and tools”三节。在 DeepSeek V4-Pro 页里，“Sparse MoE”“MLA-style CSA/HCA with mHC”这些零件名是纯文本，没有链到概念页。也就是说，“模型→零件”的链接只出现在首页卡片的标签上，到 fact sheet 就断了。
- 统计页：Attention mechanism distribution 是一张表，列出每种注意力机制被多少模型使用、占比多少、具体是哪些模型。例如 GQA 家族 92/132（69.7%），MLA 家族 34/132（25.8%）。一个模型可以同时计入多行，所以占比加起来超过 100%。
- 数据：公开仓库 `rasbt/llm-architecture-gallery`（Apache-2.0）里的 `models.yml` 每季度导出一次。我取到的快照有 120 个条目，每个条目带 `related_concepts` 列表。出现最多的是 rope 103 次、rmsnorm 92 次、moe 76 次、gqa 72 次，mla 30 次。DeepSeek V3 条目写的是 `attention: MLA`、`layer_mix: '61 MLA'`、`kv_cache_per_token_bf16: '68.6 KiB'`。
- 可借鉴：
  1. 关系写在模型数据里（`related_concepts`），概念页可以反查“哪些模型用了它”。
  2. 模型对模型的 diff 工具。
  3. 计算器用 `?model=<slug>` 预填某个模型的参数，模型卡上一键带过去。
  4. “多少模型在用这个机制”的统计，给零件页一个直观的流行度。
  5. 教训：fact sheet 里的零件名没有链接。双向链接应该由数据生成，不要靠人手写。

#### Hugging Face Transformers 文档

- 网址：https://huggingface.co/docs/transformers/model_doc/deepseek_v3 ，导航来源是 GitHub 上的 `docs/source/en/_toctree.yml`
- 组织：顶层按读者要做的事分组：Get started、Base classes、Inference、Training、Hardware、Quantization、Ecosystem integrations、Resources、API。模型文档放在 API > Models 下，先按模态分（Text、Vision、Audio、Video、Multimodal、Reinforcement learning、Time series），组内按字母排，共 500 多页。Resources 下另有 Glossary 和 Models timeline。
- 单页：Overview（论文摘要）、使用说明和代码、Config 类参数表、各个模型类。Llama 页右上角有 FlashAttention、SDPA、Tensor parallelism 几个徽章。
- 互链：Config 参数的说明会链到通用指南，例如 `cache` 参数链到 kv cache guide。DeepseekV3Config 的 `num_key_value_heads` 说明直接写了：等于 `num_attention_heads` 时是 MHA，等于 1 时是 MQA，其他取值是 GQA。`num_mtp_layers` 的说明写着可以用 `generate(..., use_mtp=True)` 做投机解码。
- 工程主题都在 Inference > Optimization 下：Attention backends、Experts backends、Continuous batching、Paged attention、Kernels for inference、Tensor parallelism、Expert parallelism、How caching works、Cache strategies、Assisted decoding（即投机解码）。量化单独占一个顶层组。
- 可借鉴：
  1. 横切能力（FlashAttention、TP）在模型页上只是徽章，相当于标签，不当分类用。
  2. 配置参数是模型和零件之间最精确的连接点。MLA 的 `kv_lora_rank`、MoE 的 `n_routed_experts`、`first_k_dense_replace` 都是 config 字段（DeepSeek-V3 的默认值分别是 512、256、3）。模型页可以直接拿 config.json 的数字去驱动交互组件。
  3. MHA、MQA、GQA 在 config 里是同一个参数的不同取值，说明它们适合放进同一个交互。

#### 其他：推理引擎文档、labml

- vLLM 文档（`docs/.nav.yml`、`docs/features/README.md`）：Features 页有一张“Feature x Feature”兼容性矩阵，覆盖 Chunked prefill、APC（自动前缀缓存）、LoRA、SD（投机解码）、CUDA graph 等。
- SGLang 文档（`docs/docs.json`）：User Guide > Advanced Features 是一个平铺列表，里面有 session radix cache、radix eviction policy、attention backend、speculative decoding、quantization、quantized KV cache、KV cache sharing、expert parallelism、PD disaggregation，HiCache 自成一个子组（hicache、best practices、design 等四页）。模型相关内容放在 Cookbook 下，按厂商分（DeepSeek、Kimi (Moonshot AI)、Mistral……）。
- labml annotated implementations（https://nn.labml.ai/）：`transformers/` 目录下 MHA、RoPE、ALiBi、Flash attention、Switch Transformer 各占一页，代码和注释左右并排。
- 可借鉴：工程文档普遍把投机解码、量化、前缀缓存平铺在同一级“特性”里，按模型组织的内容另外放。兼容性矩阵是“特性 × 特性”交叉的现成形式。

### 1.2 知识图谱式、非线性

#### Andy Matuschak：evergreen notes

- 网址：https://notes.andymatuschak.org/About_these_notes
- 组织：没有目录和索引。About 页原话是 “there's no index or navigational aids: you'll need to follow a link to some starting point”，并且只推荐一个起点 “§What's top of mind”。以 § 开头的是提纲笔记（outline note）。
- 单页：标题是一句完整的论断，例如 “Evergreen notes should be densely linked”“Prefer associative ontologies to hierarchical taxonomies”“Tags are an ineffective association structure”。正文里的链接是句子的一部分。页面底部有反向链接区，页面数据里每条反链都带着引用处的原文段落（`backlinkedNotes` 的 `contextBlocks`）。URL 状态里有 `stackedNotes` 字段，对应他那种多篇笔记并排展开的界面（界面本身未核实）。
- 他关于组织方式的观点（原文）：
  - 分类问题：“often items belong in many places”。预先分好类会 “fuzz their edges”，所以他主张让关联网络自己长出来，不要先定层级分类。
  - 标签问题：标签是 “low-signal” 的，同一标签下的条目是 “just a jumbled, unordered list”。他建议用显式、细粒度、带说明的关联（“Prefer labeled associations”）。
  - 邻居问题：纯关联网络里很难走到没有直接链接的“邻居”笔记。他的解法是用 outline note 搭“伪层级”，再让界面支持通过 outline note 在邻居之间移动。
- 可借鉴：零件页可以配一句论断式副标题；“接着看”的链接要写明理由；后面建议的“路线”就是 outline note。

#### Maggie Appleton：digital garden

- 网址：https://maggieappleton.com/garden
- 首页：标题“The Garden”，共 168 条。三个筛选器：Topics；Growth Stages（Seedling / Budding / Evergreen）；Types（Essays、Notes、Patterns、Talks、Podcasts、Now Updates、Smidgeons）。卡片显示类型和相对日期，例如 “Essay over 1 year ago”。
- 单页（以 “A Brief History & Ethos of the Digital Garden” 为例）：有成熟度标记、“Planted over 6 years ago / Last tended over 5 years ago”、目录，文末是 “9 Backlinks”（每条带标题和一句副标题）和 “Mentions around the web”。
- 她在这篇文章的 “Topography over Timelines” 一节里写道：花园按上下文关系和关联链接组织，不按发布时间排；“a garden explorer can enter at any location and follow any trail”。在密集链接之外，还可以叠加主题堆、文件夹、标签筛选、搜索、节点图和中央索引。
- 可借鉴：成熟度标签让“还没写完”成为正常状态，不会像课程表里空着的课。类型筛选也有用，可以把交互页、短笔记、长文分开。

#### Gwern.net

- 网址：https://gwern.net/index ，https://gwern.net/design
- 首页：多栏的主题索引，约 40 个主题区块（Statistics、Deep Learning、Psychology……），每块是一列文章短标题；顶部有 Newest、Popular、Newest: Blog。
- 单页：
  - 页首元数据：status（notes / in progress / finished）、confidence、importance（0 到 10）、标签、创建和修改日期，然后是摘要。
  - 正文链接：分三种下划线：普通链接、可预览链接、带注释链接。带注释的链接悬停时弹出一个小页面，弹窗里还能继续弹。
  - 页尾：Backlinks（附引用处的上下文段落，按小节也有）、Similar links（用嵌入向量找的十来个最近邻）、Link bibliography。
  - 宽屏上脚注显示为边注。
- 标签：层级结构，和目录对应；一个 URL 可以挂多个标签；标签本身是一个页面，有导语，列出父标签、子标签、参见标签和条目。
- 可借鉴：
  1. 悬停预览让读者先看一眼再决定要不要跳走，很适合零件名到处出现的 LLM 内容。
  2. 页面状态标记。
  3. 标签页要有导语。

#### Wikipedia

- 网址：https://en.wikipedia.org/wiki/Transformer_(deep_learning) ，https://en.wikipedia.org/wiki/Wikipedia:Summary_style ，https://en.wikipedia.org/wiki/Template:Excerpt
- Transformer 条目：
  - 侧边栏：系列框 “Part of a series on Machine learning and data mining”。
  - 小节开头：hatnote 指向更详细的条目，例如 “Main article: Positional encoding”“Further information: Word embedding”。
  - 横切主题的位置：“Subsequent work > Efficient implementation” 下并列着 KV caching、Continuous Batching、Quantization、FlashAttention、Multi-Query Attention、Speculative decoding。
  - 页尾：See also 是每条带一句说明的链接；页底有三个 navbox（Google AI、Artificial intelligence navbox、Large language models）；条目属于 4 个分类。
- Large language models navbox 共 12 组（Concepts；Training, prompting, and alignment；Models；……；Hardware and infrastructure；……）。Concepts 一组里同时放着 Transformer（下挂 Attention、KV cache）、Mixture of experts、Inference、Model compression（下挂 Knowledge distillation）、Positional encoding、Speculative decoding、PagedAttention。
- DeepSeek 条目：公司信息框（成立时间、总部、创始人、产品、员工数），Models 一节按 R1、V3、V4 系列分小节，后面附一张模型列表。
- 编辑方针 Summary style：长条目里的子话题拆成独立的子条目，父条目只留一段摘要，用 {{Main}} 链过去。子条目要写够父话题的背景，“even if this produces some duplication”。
- {{Excerpt}} 模板可以把子条目的导语或某一节直接嵌进来。模板文档列了利弊：好处是减少重复维护；坏处是摘录放进新条目里 “not always a perfect fit”，子条目的改动不会出现在父条目编辑者的关注列表里，源页面一移动嵌入就断。
- 可借鉴：
  1. 模型页里的零件段落按 summary style 写：本地摘要加主条目链接。
  2. navbox 相当于“同一组零件”的横向导航条。可以放在零件页底部，例如一条“注意力家族：MHA · MQA · GQA · MLA · SWA · DSA · GDN”。

#### Our World in Data

- 网址：https://ourworldindata.org/ ，https://ourworldindata.org/co2-and-greenhouse-gas-emissions
- 主题页结构（以 CO₂ and Greenhouse Gas Emissions 为例），从上到下：
  1. 导语。
  2. Related Topics。
  3. Key Insights：每条一个结论式标题，配文字、“What you should know about this data”注意事项框、“Read more”文章卡片和一张图。
  4. Explore Data：交互式数据浏览器。
  5. Research & Writing：按子话题分组的文章。
  6. Key Charts：显示“Chart 1 of 158”，附“See all charts on this topic”链接。
  7. 国家档案、尾注、引用方式。
- 交互浏览器可以用 URL 参数打开预设视图，例如 `Accounting=Consumption-based`。
- 首页“All our topics”分 10 个领域，很多主题同时出现在几个领域下。Obesity 同时在 Health 和 Food and Agriculture 里；Indoor Air Pollution 出现在 Health、Energy and Environment、Living Conditions 三处。
- 可借鉴：
  1. 同一个主题可以在首页的多个分组里重复出现。
  2. 主题页以“关键结论”开头。
  3. 交互用 URL 参数预设状态，别的页面可以带着参数链过来。

#### Papers with Code：Methods

- 现状：2026-11-24 访问 `paperswithcode.com/method/multi-head-attention` 返回 302，跳到 `huggingface.co/papers/trending`。下面的内容来自 Wayback Machine 的 2024 年存档。
- Methods 索引：标题写着 “2,315 machine learning components”。先按领域分（General、Computer Vision、Natural Language Processing、Reinforcement Learning、Audio、Sequential、Graphs），领域下面是类别（例如 General > Attention：131 个方法），每个类别都显示方法数和论文数。
- 方法页（Multi-Head Attention），依次是：
  - 来源：“Introduced by Vaswani et al. in Attention Is All You Need”。
  - 描述和公式。
  - Papers 列表：论文、代码、日期、Stars。
  - Tasks 表：这个方法用在哪些任务上，各占多少比例，例如 RAG 9.05%。
  - Usage Over Time 图。
  - Components：Linear Layer、Scaled Dot-Product Attention、Softmax，各自标注所属类别。
  - Categories：Attention Modules。
- 页面可由社区编辑，类别可以有父类别。
- 可借鉴：
  1. Components 表达“零件由哪些零件组成”。例如 MLA 由低秩 KV 投影、解耦的 RoPE 维度和注意力本身组成。
  2. Usage over time 对应“多少模型在用、从什么时候开始流行”。

### 1.3 按“东西”组织的可视化讲解

#### Bartosz Ciechanowski

- 网址：https://ciechanow.ski/archives/
- 存档页：按年份倒序，只列日期和标题，没有分类、标签和缩略图。每篇讲一个对象：Moon、Airfoil、Bicycle、Sound、Mechanical Watch、GPS、Naval Architecture、Internal Combustion Engine、Cameras and Lenses、Lights and Shadows、Gears……
- 单篇（Gears）：
  - 开头一两句话之后就是第一个动画。
  - 正文按 Spinning → Disc → Transmission → Torque → Gears → Tangent & Normal → Strings Attached → Multiple Gears 展开，从台扇这种日常东西一直讲到齿形。
  - 全篇约 30 个交互演示，有一个全局暂停动画的开关。
  - 结尾是 Further Watching and Reading 和 Final Words。
- 跨篇复用：Mechanical Watch 讲到齿轮时写 “I've talked about gears on this blog before, so let me just recap things very briefly”，接着给一段简短复述和一个新的演示，并链回 Gears。Bicycle 链到 Internal Combustion Engine 和 Mechanical Watch。
- 可借鉴：这就是“DeepSeek 页里的 MLA 段”的现成做法：短复述，加一个贴合本篇语境的演示，再链回原文。每篇讲一个“东西”，读者冲着东西来，不会觉得在上课。

#### Red Blob Games

- 网址：https://www.redblobgames.com/ ，https://www.redblobgames.com/pathfinding/a-star/introduction.html
- 首页：
  - Learn：主教程，缩略图卡片。很多卡片带一行 “Also:”，列出相关概念（A* 卡片列了 Dijkstra's Algorithm 和 Breadth First Search）。不少主题配一篇“介绍”和一篇“实现”。
  - Play：做着玩的演示。
  - Ponder：没写成正式教程的探索，纯列表。
  - Meta：讲怎么做交互教程。
  - About me。
- 单篇（Introduction to A*）：
  - 第一句话之后马上是 “Move the blob (start point) and cross (end point) to see the shortest path”。
  - 接着说明 A* 属于一个算法家族（BFS、Dijkstra、A*）。
  - 然后按 Representing the map → Breadth First Search → Early exit → Movement costs → Heuristic search → The A* algorithm 一步步加功能。
  - More 一节给选择建议（“Which algorithm should you use for finding paths on a map?”）。
  - 页面标注了创建和历次更新日期（2014 年创建，最近一次 2023 年 7 月）。
- 可借鉴：
  1. 一页讲一个家族，从最简单的成员开始逐步加功能。MHA → MQA → GQA 正好适合这样讲。
  2. Ponder 区收半成品。
  3. 页尾用“该选哪个”的建议代替“下一课”。
  4. “介绍”和“实现”成对。

#### Distill

- 网址：https://distill.pub/ ，https://distill.pub/2020/circuits/
- 首页：一条按时间倒序的列表。每篇显示日期、类型标签（Peer-reviewed、Commentary、Editorial、Thread）、缩略图、标题、作者和一两句摘要。
- Thread（以 Circuits 为例）：一个集合页，说明主题和动机，按时间列出九篇短文。集合里的每篇文章顶部写着 “This article is part of the Circuits thread”，并链到前后两篇。Thread 公开接受投稿，在 Slack 频道里协调。
- 可借鉴：Thread 是“可选路线”的样板。文章各自独立，集合页把它们串起来，文章本身只在顶部提一句属于哪条线。开放投稿的做法也适合开源项目。

#### Nicky Case

- 网址：https://ncase.me/ ，https://ncase.me/trust/
- 首页：按媒介分三区，“SHTUFF YOU CAN PLAY / READ / WATCH”。卡片是缩略图、小写标题和一句话说明，每区末尾有 “see all”。没有标签和筛选，项目之间不互相链接。
- The Evolution of Trust：章节顺序是从仓库 `words.html` 的文本 id 推断的：intro → 一次性博弈 → 重复博弈 → 角色介绍 → 锦标赛 → 演化 → 失信 → 噪声 → 沙盒 → 结论。最后给读者一个可以自己调参数的沙盒。社区贡献了约 40 种语言的翻译。
- 可借鉴：每页末尾放一个参数全部放开的沙盒，比测验更像玩。线性内容用“下一关”的语气写，读起来就不像课程。

#### Brilliant

- 网址：https://brilliant.org/courses/how-llms-work/
- 课程页（How AI Works）：31 Lessons、94 Exercises，分 Level 1 到 7（Prediction and Probabilities、Language Model Training、Deep Network Models、Neurons and Layers、Image Models、Language Analysis with Python、Text Generation with Python）。每个 Level 下有 3 到 7 个小课，例如 Tokenization、Byte-Pair Encoding、Temperature。
- 首页现在主推一个叫 Koji 的 AI 导师，强调掌握度评估和 “Track your progress and know what to practice next”。
- 连续打卡、XP 这类机制：未查到。
- 可借鉴：小课粒度很细，一课只讲一个点，和“一页一个零件”一致。反过来，Level 编号和整套课程结构正是用户想避免的。

#### 3Blue1Brown

- 网址：https://www.3blue1brown.com/ ，https://www.3blue1brown.com/lessons/attention
- 首页：Lessons 区是一排主题方块，既有学科（Neural Networks、Linear Algebra、Calculus……），也有策划合集（Best Of、Lockdown Math、Guest Videos）。点方块会用 `?topic=` 过滤同一个目录。
- 单课页（Attention in transformers）：标题带 “Deep Learning Chapter 6”，有视频和文字版（Text adaptation），目录锚点，More Resources，页尾是 Previous Lesson / Next Lesson。
- 可借鉴：主题方块过滤同一个目录。反例是 “Chapter 6” 加上一课/下一课，这是典型的课程结构。

#### 专讲 LLM 的可视化站，以及几个结构参照

- Transformer Explainer（https://poloclub.github.io/transformer-explainer/）：单页。上半部分是可以操作的 GPT-2 small（输入提示词、Generate、温度滑块、top-k/top-p 切换），下半部分是文章（Embedding → Transformer Block → Output Probabilities → 辅助结构），图中的组件可以展开看细节。
- bbycroft LLM Visualization（https://bbycroft.net/llm）：3D 模型配旁白式导览。源码（`src/llm/walkthrough/Walkthrough.ts`）里导览分两组：Introduction（Overview、Preliminary）和 Detailed（Embedding、Layer Norm、Self Attention、Projection、MLP、Transformer、Softmax、Output）。
- Seeing Theory（https://seeing-theory.brown.edu/）：6 章，每章 3 节。Start 按钮进第 1 章，也可以从首页缩略图直接进 18 节中的任意一节。
- MLU-Explain（https://mlu-explain.github.io/）：14 张卡片平铺，没有分类。
- How to Scale Your Model（https://jax-ml.github.io/scaling-book/）：按 Part 分章。作者说各节 “need not be read in order”，但前三章引入了后面要用的记号。
- 可借鉴：这些站都只讲一个标准 GPT，没有处理“多种零件 × 多个模型”的组合，这块空白正是 llm-unpacked 能填的。bbycroft 和 Transformer Explainer 说明“图就是导航”能做成。

### 1.4 技术参考网站的多入口设计

#### MDN

- 网址：https://developer.mozilla.org/en-US/docs/Web/CSS/grid-template-columns
- 导航：顶部菜单里每门技术都分 Reference 和 Guides 两栏，另有独立的 Learn（入门课程）。
- 参考页：
  - 页首：面包屑 Web › CSS › Reference › Properties，Baseline 兼容徽章，一句话定义。
  - “Try it”交互演示排在最前面。
  - 之后依次是 Syntax、Formal definition、Formal syntax、Examples、Specifications、Browser compatibility、See also。
- 互链：See also 混放相关参考页（grid-template-rows）和指南页（Basic concepts of grid layout）。正文里，取值类型链到参考页，概念链到指南，术语链到 Glossary。
- 可借鉴：
  1. 可玩的东西放第一屏。
  2. 参考页和讲解页分开，但互相链接。
  3. 固定的页面骨架让读者知道去哪儿找数字。

#### Diátaxis

- 网址：https://diataxis.fr/ ，https://diataxis.fr/compass/ ，https://diataxis.fr/explanation/ ，https://diataxis.fr/how-to-use-diataxis/
- 四类文档：tutorial（学习时动手）、how-to guide（干活时动手）、reference（干活时查）、explanation（学习时理解）。罗盘就是两个问题：“action or cognition? acquisition or application?”
- 对 explanation 的要求：讲背景，讲 “why things are so”，要 “consider alternatives”，帮读者 “weave a web of understanding”。风险是 explanation “tends to absorb other things”。标题前面应该能加上 “About”。
- 对结构的态度：不要一开始就建四个空栏目（“Don't do that. It's horrible.”），“Good structure develops from within”。读者 “may enter the documentation anywhere”。
- 可借鉴：
  1. 分清各部分的类型。零件页的主体是 explanation，模型页的规格部分是 reference，“自己算 KV cache”之类属于 how-to。同一页里可以分区，但讲解部分不要吞掉规格表。
  2. 不要先开一堆空分类和空问题页。

#### caniuse

- 网址：https://caniuse.com/css-grid ，数据在 https://github.com/Fyrd/caniuse
- 特性页：
  - 页首：标题、规范状态徽章（CR）、全球支持率、一段描述。
  - 主体：浏览器 × 版本的支持表。
  - 之后：注释、已知问题、资源，最后是 “See also support for subgrids”。
- 顶部导航有 Compare browsers。
- 数据（`fulldata-json/data-2.0.json`）：554 个特性里有 94 个属于多个类别（例如 canvas 同属 Canvas 和 HTML5），75 个有 parent（例如 arrow-functions 的 parent 是 es6）。每个特性还带一组 keywords 供搜索。
- 可借鉴：
  1. “零件 × 模型”支持表可以照这个形式做：行是零件，列是模型，格子里填配置数字。
  2. 多类别加 parent 是处理横切主题的成熟做法。

#### Refactoring.Guru

- 网址：https://refactoring.guru/design-patterns/catalog ，https://refactoring.guru/design-patterns/factory-method ，https://refactoring.guru/design-patterns/python
- 目录：按 Creational / Structural / Behavioral 三类。
- 模式页的固定骨架：Intent、Problem、Solution、Structure、Pseudocode、Applicability、How to Implement、Pros and Cons、Relations with Other Patterns、Code Examples。Relations 一节是带理由的散文，例如 “Many designs start by using Factory Method ... and evolve toward Abstract Factory, Prototype, or Builder”。页尾有 “Read next” 和 “Return”。
- 交叉：10 种语言（C#、C++、Go、Java、PHP、Python、Ruby、Rust、Swift、TypeScript）各有一个总页，列出全部模式，每个模式给三个链接：Main article、Usage in Python、Code example。交叉的格子本身也是一页（“Factory Method in Python”），页尾有 “Factory Method in Other Languages”。
- 可借鉴：这是最接近“零件 × 模型”的现成结构：模式对应零件，语言对应模型，“Factory Method in Python”对应“DeepSeek-V3 里的 MLA”。区别在于 llm-unpacked 不需要给每个格子单独一页，模型页里的一节加一个锚点就够了。

### 1.5 让人想继续看下去、又不像上课的做法（横向汇总）

| 做法 | 出处 | 像课程吗 | 建议 |
|---|---|---|---|
| 第一屏就是可玩的东西 | Red Blob A*、Ciechanowski、MDN “Try it”、Transformer Explainer | 不像 | 每页都做 |
| 一页从最简单的版本逐步加功能 | Red Blob A*（BFS → A*）、Ciechanowski Gears | 页内有顺序，页间没有 | 每页都做 |
| 页尾分叉的“接着看”，每条带理由 | Red Blob “Also:” 和选择建议、Refactoring.Guru Relations、Matuschak 带说明的关联 | 不像 | 代替“下一课” |
| 可选路线（只把已有页面排个序） | Distill Thread、Matuschak outline note | 有一点 | 少量提供，只在从路线进入时显示 |
| 悬停预览 | Gwern | 不像 | 正文里的零件名都加 |
| 对比工具 | Raschka diff、caniuse Compare browsers | 不像 | 模型 diff、零件 diff |
| 预设参数的计算器 | Raschka `?model=`、OWID explorer | 不像 | 交互组件都支持 URL 参数 |
| 成熟度和状态标签 | Maggie Seedling/Budding/Evergreen、Gwern status | 不像 | 做 |
| 最新和变更日志 | Gwern Newest、Raschka Changes | 不像 | 做，新模型是天然的回访理由 |
| 收集与点亮 | Learn Git Branching 用 localStorage 的 `solvedMap` 给关卡标 solved | 看做法 | 只在图上点亮看过的零件，不计分 |
| 等级、章节编号、上一课/下一课 | Brilliant Level 1–7、3b1b Chapter 6、Seeing Theory Start → Chapter 1 | 像 | 不要 |

---

## 2. 从例子里看到的规律

1. 能多入口的网站，几乎都是少量实体类型加上多值关系，“分类”只是同一批实体的不同视图。Raschka 图集是模型和概念两种实体，Papers with Code 是方法、论文和任务，Refactoring.Guru 是模式和语言。
2. 交叉的格子值得有自己的地址。Refactoring.Guru 给“模式 × 语言”单独一页，Raschka 概念页链到模型卡锚点，Papers with Code 方法页列出用到它的论文。
3. 复用一段内容有三档：只放链接；本地摘要加主条目链接；整段嵌入。百科类网站的主流是第二档（Wikipedia Summary style）。Ciechanowski 在 Mechanical Watch 里复述 Gears 用的也是第二档。
4. 首页常见三种：可筛选的目录（Raschka、Maggie Appleton、3b1b 主题方块），多栏主题索引（Gwern、OWID），按用途分区（Nicky Case 的 Play/Read/Watch、Red Blob 的 Learn/Play/Ponder）。在我看过的例子里，只有 bbycroft 和 Transformer Explainer 这类单页工具用“图”当导航，而它们都只讲一个模型。
5. 不像课程的网站都不编号，不写“第 N 课”。像课程的网站（3b1b、Brilliant、Seeing Theory）都有编号和上一课/下一课。
6. 标签能解决“一个东西属于多处”，但信号太弱（Matuschak）。好用的标签都有导语页（Gwern），重要的关系要写成带说明的显式链接。

---

## 3. 针对 llm-unpacked 的信息架构建议

### 3.1 原子内容单元

| 类型 | 例子 | 一页讲什么 | 页面第一屏 |
|---|---|---|---|
| 零件 | GQA（含 MHA/MQA）、MLA、RoPE、SWA、DSA、CSA、GDN、MLP 与激活函数、MoE 层、ViT 的 patch embedding、FlashAttention、PagedAttention、RadixAttention、HiCache、投机解码 | 这个机制怎么工作、省了什么、付出什么代价、有哪些替代方案 | 一个能拖、能调的交互 |
| 模型 | DeepSeek-V3、Qwen3-Next、Kimi K2 | 用了哪些零件、配置数字是多少、和前代或同类比改了什么 | 填好零件的解剖图，加一条按层类型着色的层条带 |
| 模型家族（可选） | DeepSeek V2 → V3 → V3.2 → V4 | 每一代换了哪个零件 | 时间轴上的 diff |
| 问题（等内容多了再加） | KV cache 为什么会撑爆显存 | 把模型侧和系统侧的解法放在一起比 | 一个统一的计算器 |
| 路线（等内容多了再加） | 一个 token 的一生 | 现有页面的有序列表，不写新正文 | 无 |

拆页规则：

- 能用同一个交互的一个参数切换的，放在一页。MHA、MQA、GQA 在 config 里就是 `num_key_value_heads` 的不同取值，适合做成一页、一个滑块（Red Blob 的 A* 页就是这样讲一个家族的）。`/mqa`、`/gqa` 可以做成带预设参数的别名，打开时滑块停在对应位置。ReLU / GELU / SiLU 同理，放进“MLP 与激活函数”一页，用一个下拉框切换。
- 需要换一种交互才讲得清的，单独一页。MLA 讲的是“压缩”而不是“共享头”（Raschka 概念页的第一节就叫 “Compression, Not Sharing”），所以单独一页；SWA、DSA、GDN 也各占一页。
- 模型结构和工程实现里名字相近的东西要拆开：MoE 层（结构）和专家并行（工程）分开，MTP（训练目标和额外的输出头）和投机解码（解码循环）分开，两页之间用带说明的关系连起来。HF 文档（Experts backends / Expert parallelism）和 SGLang 文档（expert_parallelism / paged_experts）也是这样拆的。

### 3.2 数据层：每条关系只写一次

每个页面的 frontmatter 记录它和别的页面的关系，构建时自动生成反向列表、统计数字和 navbox。GitHub Pages 是纯静态托管，这些都可以在构建阶段算好。

```yaml
# models/deepseek-v3.md
title: DeepSeek-V3
family: deepseek
date: 2024-12-26
config_url: https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json
slots:
  attention: { part: mla, config: { kv_lora_rank: 512, qk_rope_head_dim: 64 } }
  ffn: { part: moe, config: { n_routed_experts: 256, n_shared_experts: 1, num_experts_per_tok: 8, first_k_dense_replace: 3 } }
  position: { part: rope }
  extra: [ { part: mtp, config: { num_mtp_layers: 1 } } ]
layers: 61

# parts/mla.md
title: MLA
layer: [model]                    # model | serving | training，可多选
solves: [kv-cache-memory]
relations:
  - { to: gqa, type: alternative, why: "同样是为了减少 KV cache，GQA 让多个头共用 KV，MLA 把 KV 压成一个小向量" }
  - { to: rope, type: needs, why: "RoPE 和低秩压缩不兼容，所以 MLA 单独留出一段维度给位置编码" }
  - { to: paged-attention, type: pairs_with, why: "推理引擎怎么存 MLA 的潜在向量" }
```

（DeepSeek-V3 的数字取自 HF 文档里 `DeepseekV3Config` 的默认值。）

关系类型建议只用这几种：`uses`（模型用了哪个零件，附配置）、`alternative`（可以互相替代）、`needs`（软前置：不懂它也能看，懂了更好）、`solves`（解决哪个问题）、`pairs_with`（结构零件和它在工程侧的对应物）。每条关系附一句 `why`，这句话直接显示在“接着看”和反向链接里（Matuschak 说的带说明的关联）。

### 3.3 同一个零件在不同入口里怎么复用

以“DeepSeek 页里的 MLA 部分”为例，三档做法的比较：

| 做法 | 例子 | 优点 | 缺点 |
|---|---|---|---|
| 只放链接 | Raschka fact sheet | 零重复 | 模型页读起来像规格表，读者要跳走才看得懂 |
| 本地摘要 + 预设小交互 + 主条目链接 | Wikipedia Summary style、Ciechanowski 在 Mechanical Watch 里复述 Gears | 模型页能独立读，零件页还是唯一的完整讲解 | 摘要要按模型分别写 |
| 整段嵌入零件页 | Wikipedia {{Excerpt}} | 维护最省 | 放到模型页里不贴合语境，零件页一改模型页跟着变，作者察觉不到 |

推荐第二档，具体做法：

- DeepSeek-V3 页“注意力”一节：
  - 标题行带主条目链接：“注意力：MLA（完整讲解 →）”。
  - 写 2 到 4 句只属于 DeepSeek-V3 的内容：kv_lora_rank 是 512，RoPE 单独占 64 维，61 层全部是 MLA，每个 token 的 KV cache 约 68.6 KiB（bf16，数字来自 Raschka 图集数据）。
  - 放一个预设版的 MLA 小交互：用的是零件页同一个组件，参数取 DeepSeek-V3 的 config，只保留一两个控件。例如一个上下文长度滑块，对比 MLA 和“假如改用 GQA-8”时的 KV cache 大小。
  - 不复制 MLA 页的原理讲解。
- MLA 页反过来：
  - 自动生成“用到 MLA 的模型”表，列出模型、kv_lora_rank、发布时间，每行链到该模型页的 `#attention` 锚点（Raschka 概念页链到模型卡锚点的做法）。
  - 交互组件带一个“换成某个模型的参数”下拉框，并支持 `?model=deepseek-v3` 这样的 URL 参数（Raschka 计算器、OWID explorer 的做法）。

技术上，交互组件按 config 参数化，组件代码只有一份，各处的说明文字按各自的语境写。

### 3.4 三个可选方案

**方案 A：图鉴加词条**（Raschka 图集、Papers with Code 的做法）

- 结构：模型卡和零件词条两类页面。首页是可筛选的卡片墙，可以按零件、模型家族、日期、问题筛。模型页链接到零件，零件页列出用到它的模型。
- 优点：第一版工作量最小，可以从 `models.yml` 一类的数据起步；新模型发布时加一条数据就行；开源贡献门槛低。
- 缺点：像资料库。首页是一个数据库，第一屏没有可玩的东西，读者不知道从哪开始，查完就走。

**方案 B：解剖图加零件页和模型页**

- 结构：两张可点击的结构图当首页和全站导航，示意如下：

```
模型图（一层 decoder，×N）
  输入：token embedding | ViT patch embedding
  位置：RoPE | NoPE | partial RoPE
  注意力：MHA·MQA·GQA | MLA | SWA | DSA | CSA | GDN（线性注意力）
  FFN：MLP + 激活函数 | MoE
  输出：LM head | MTP 额外头 → 采样

推理系统图
  请求 → 调度（continuous batching）→ 前缀缓存（RadixAttention）
       → KV 池（PagedAttention、HiCache 分层）→ 注意力算子（FlashAttention）
       → 解码循环（投机解码）
```

- 模型页用的是同一张图，槽位里填上这个模型的零件，配一条层条带（例如 Qwen3-Next 那种 3:1 混合层，一眼就能看出来）。两个模型可以在同一张图上做 diff。
- 优点：每个主题都有一个“位置”，读者能看出它在哪、替代的是谁。首页本身就能玩，有整体感，又不需要排章节。模型和零件的关系是看得见的。
- 缺点：两张图的设计成本高。有些主题在图上没有位置，比如量化、训练方法，需要用图层开关来处理（见第 4 节）。手机屏幕上图会很挤，需要一个列表形式的备用视图。

**方案 C：问题线**（Distill Thread、OWID 主题页、Matuschak outline note 的做法）

- 结构：枢纽是问题页，例如“KV cache 为什么会撑爆显存”“为什么解码只能一个一个吐字”“长上下文为什么贵”。零件页挂在多个问题下面，例如 MLA、GQA、SWA、PagedAttention、HiCache、量化 KV 都挂在“KV cache 显存”下。
- 优点：读者带着动机进来，最不像课程。用户提到的“MLA 既是注意力结构、又属于 DeepSeek、又和 KV cache 工程相关”，在问题页里能自然放到一起。
- 缺点：问题页要写很多讲解文字，容易越写越长（Diátaxis 说的 explanation 会把别的内容吸进来）。想直接查某个零件时不如方案 A 方便。哪些内容算一个问题，需要编辑来判断。

| 维度 | A 图鉴 | B 解剖图 | C 问题线 |
|---|---|---|---|
| 第一版工作量 | 低 | 中高（两张图） | 高（问题页要写长文） |
| 像不像课程 | 不像课，像资料库 | 不像 | 最不像 |
| 多入口 | 靠筛选器 | 图 + 卡片墙 | 问题页 |
| 横切主题 | 标签 | 在图上的位置 + 图层开关 | 问题天然是横切的 |
| 新模型上线成本 | 低（加一条数据） | 低（填槽位 + 写差异说明） | 中（还要更新相关问题页） |
| 主要风险 | 读者不知道从哪开始 | 图设计难、手机屏幕放不下、有些主题没有位置 | 问题页膨胀、查零件不方便 |

推荐：以 B 为骨架，从第一天起就用 A 的数据层（3.2 节的 frontmatter），首页第二屏的卡片墙就是方案 A。C 不预先建栏目：等同一个问题被三个以上零件页反复提到时，再把它写成问题页（Diátaxis 的“不要先建空栏目”）。路线（tour）是 C 的低成本版本，只是把已有页面排个序，可以较早提供一两条。

理由：B 把用户关心的三种划分（模型结构、热门模型、工程实现）分别对应到两张图上的位置和填了槽位的模型页，读者既有整体感，又不需要按章节走。A 的数据层保证双向链接不会像 Raschka fact sheet 那样断掉。C 的问题页写作成本最高，等内容积累起来再写更稳。

### 3.5 首页

1. 第一屏放模型解剖图，槽位可以点，悬停时显示“N 个模型在用”（数字由数据算出，参考 Raschka 的 attention distribution）。角上有切换按钮，切到推理系统图。
2. 一行“第一次来？”只给一个起点，例如从“一个 token 的一生”路线开始。Matuschak 也只推荐一个起点，不给读者一份大纲。
3. 第二屏是同一批卡片的三种排法：按零件、按模型、按问题。一张卡片可以出现在多个分组里（OWID 的做法）；也可以像 3b1b 那样，用顶部的方块去过滤同一个目录。
4. “最近拆解”：新加的模型和改动（Gwern Newest、Raschka Changes），加上 RSS。
5. 不放“开始学习”按钮，不放“第 1 章”，不显示总进度百分比。

### 3.6 页面之间怎么链接

| 链接类型 | 放在哪 | 出处 |
|---|---|---|
| 零件名悬停预览：一句定义 + 小图，点了才跳 | 正文里所有零件名 | Gwern 弹窗 |
| 主条目链接 | 模型页每个零件段落的开头 | Wikipedia hatnote “Main article” |
| 接着看：2 到 3 个分叉，每个带一句理由 | 每页末尾 | Red Blob “Also:” 和选择建议、Refactoring.Guru Relations |
| 反向链接，带引用处的那句话 | 零件页底部 | Matuschak 的 contextBlocks、Gwern Backlinks |
| 家族导航条 | 零件页底部 | Wikipedia navbox |
| 替代方案对比 | 零件页正文的一节 | Raschka MLA 页里和 GQA 的消融对比 |
| 模型 diff | 模型页 | Raschka Compare two models |
| 路线条（第 3 站 / 共 6 站，下一站……） | 只在带 `?tour=` 参数进入时显示 | Distill Thread 文章顶部的说明 |

“接着看”的样例（MLA 页末尾）：

- 想看另一条省 KV cache 的路：GQA，让多个头共用 KV，不做压缩。
- 想看 DeepSeek 怎么配 MLA：DeepSeek-V3，kv_lora_rank 是 512，RoPE 单独占 64 维。
- 想看推理引擎怎么存这些潜在向量：PagedAttention。

### 3.7 怎么让读者一页一页看下去

- 每页第一屏就是交互，说明文字放在它下面（Red Blob A*、MDN Try it）。
- 页内从最朴素的版本搭起。GQA 页先从 MHA 开始拖滑块，MLA 页先展示“如果不压缩，KV cache 有多大”。
- 页尾放一个参数全部放开的沙盒（Nicky Case），再加分叉的“接着看”，不放“下一课”。
- 看过或玩过的零件在解剖图上点亮，状态存在 localStorage（Learn Git Branching 就是用 localStorage 里的 `solvedMap` 标记已完成关卡）。不做积分、连续打卡和等级。
- 页面带成熟度标签（草稿 / 成形 / 完整），允许先发半成品。开源贡献者看到标签也知道哪里缺内容（Maggie Appleton、Gwern）。
- 新模型发布当回访理由。新模型页复用已有的零件组件，主要工作是填数据和写差异说明（Raschka 图集就是这样跟着新模型更新的）。
- 标题写成“东西”或问题，不出现“第 N 章”“学习目标”“小测验”。可以加一句论断式副标题，例如“MLA：把 KV 压成一个小向量，用的时候再展开”。

---

## 4. 投机解码、量化、MoE 这类横切主题

### 4.1 参考网站怎么处理

| 网站 | 做法 |
|---|---|
| Wikipedia | 在 Transformer 条目里，投机解码、量化、KV caching、FlashAttention、MQA 并列在 “Efficient implementation” 下。LLM navbox 把 MoE、KV cache、Speculative decoding、PagedAttention 都放进 Concepts 组。Speculative decoding 条目同时属于 Deep learning、Natural language processing、Machine learning algorithms 三个分类。 |
| HF Transformers | 投机解码叫 Assisted decoding，放在 Inference > Optimization 下；量化单独一个顶层组；MoE 拆成两处：MoE 层写在各个模型文档里，Experts backends 和 Expert parallelism 放在 Optimization 下。模型页用徽章标注支持的能力。 |
| SGLang / vLLM | 投机解码、量化、radix cache、HiCache、专家并行都平铺在同一级“特性”里，另附一张特性兼容矩阵。 |
| Raschka 图集 | MoE 既是 Architecture 筛选器的一个取值（Dense / MoE / Hybrid / Recurrent），也是概念标签；MTP 是概念标签。图集里没有投机解码和量化的概念页。 |
| caniuse | 554 个特性中 94 个属于多个类别，75 个有 parent。 |
| OWID | 同一个主题同时列在多个领域下。 |
| Gwern | 标签是层级的，但一个页面可以挂多个标签；标签本身是带导语的页面。 |
| Lilian Weng 博客 | 平铺标签，主题标签和形式标签混在一起用（long-read、math-heavy、tutorial）。 |
| Matuschak | 反对靠标签来关联，主张写显式、细粒度、带说明的关联，并用 outline note 做伪层级。 |

共同点：没有一个网站强行把这些主题塞进唯一的类别。它们的做法有三种：多类别或多标签；拆成结构和工程两页；平铺在“特性”或“概念”这种宽泛的类别里。

### 4.2 建议

1. 用多值分面代替互斥分类：

| 主题 | 层面（可多选） | 解决的问题 | 在图上的位置 |
|---|---|---|---|
| MLA | 模型 | KV cache 显存 | 模型图 · 注意力槽 |
| MoE 层 | 模型 | 训练和推理成本 | 模型图 · FFN 槽 |
| 专家并行 | 推理系统、训练 | 多卡显存和通信 | 推理系统图 · 多卡调度 |
| MTP | 模型、训练 | 训练信号；也可以拿来起草 token | 模型图 · 输出头 |
| 投机解码 | 推理系统 | 解码延迟 | 推理系统图 · 解码循环 |
| FlashAttention | 推理系统、训练 | 注意力的显存读写 | 推理系统图 · 注意力算子 |
| 量化 | 推理系统、训练 | 显存和带宽 | 没有固定位置，做成图层开关 |

2. 能在图上定位的就放进图里。投机解码放在推理系统图的“解码循环”上，MTP 放在模型图的输出头上，两者用 `pairs_with` 连接。MoE 层放在 FFN 槽，专家并行放在推理系统图的多卡调度上。用户还没想好投机解码归哪一类，按这个办法它就归“推理系统”，同时通过 MTP 连到模型结构那边。
3. 定位不了的做成图层或开关。量化是一种数字格式，作用于所有零件。可以在解剖图上加一个“精度”开关（BF16 / FP8 / INT4），切换后每个零件旁边的显存数字一起变；量化页本身讲格式和误差。
4. 横切主题的变体先按 3.1 节的拆页规则处理。投机解码的基本流程（起草 k 个 token，再并行验证，用接受率滑块控制）可以先做成一页；像 EAGLE 这种在特征层起草的变体，需要另一种可视化才讲得清，等到要写时再拆成单独一页。
5. 控制标签数量。每个标签都要有导语页，说明它是什么、页面按什么顺序排，否则标签页就是 Matuschak 说的一串无序列表。

---

## 5. 未查到或有限制的地方

- Papers with Code：现在 302 跳转到 huggingface.co/papers/trending。方法页结构来自 Wayback Machine 的 2024 年存档。
- Brilliant：连续打卡、XP 等机制在静态页面里未查到。
- roadmap.sh：节点点开后的侧栏、完成状态的界面是脚本渲染的，未查到。只核实了节点内容是 Markdown 描述加带类型的资源链接（`@article@`、`@video@`）。
- Matuschak 的并排堆叠界面：页面状态里有 `stackedNotes` 字段，具体交互未核实。
- explorabl.es：条目列表是动态加载的，未查到它们怎么分类。
- BentoML LLM Inference Handbook：域名在本环境解析失败，未查到。
- Metacademy：连接被拒，未查到。
- 3Blue1Brown 主题页的内容是脚本渲染的，只核实了首页的主题列表和一个单课页。
- Diátaxis 关于多维层级的专页：未查到。站内能找到的页面没有专门讲这个话题。
- Nicky Case 的 The Evolution of Trust：章节顺序是从 `words.html` 的文本 id 推断的，没有看到实际界面。
- Maggie Appleton 首页卡片上是否显示成熟度：抓取的首页里没看到。
- Raschka 概念页里的模型列表是手写还是从数据生成的：页面上看不出来。

## 6. 来源

- https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison
- https://sebastianraschka.com/llm-architecture-gallery/
- https://sebastianraschka.com/llm-architecture-gallery/mla/
- https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-pro/
- https://sebastianraschka.com/llm-architecture-gallery/kv-cache-calculations/
- https://sebastianraschka.com/llm-architecture-gallery/attention-mechanism-distribution/
- https://github.com/rasbt/llm-architecture-gallery （models.yml）
- https://huggingface.co/docs/transformers/model_doc/deepseek_v3
- https://github.com/huggingface/transformers/blob/main/docs/source/en/_toctree.yml
- https://github.com/vllm-project/vllm/blob/main/docs/features/README.md
- https://github.com/sgl-project/sglang/blob/main/docs/docs.json
- https://nn.labml.ai/
- https://notes.andymatuschak.org/About_these_notes
- https://notes.andymatuschak.org/Evergreen_notes
- https://notes.andymatuschak.org/Prefer_associative_ontologies_to_hierarchical_taxonomies
- https://notes.andymatuschak.org/Tags_are_an_ineffective_association_structure
- https://maggieappleton.com/garden
- https://maggieappleton.com/garden-history
- https://gwern.net/index
- https://gwern.net/design
- https://en.wikipedia.org/wiki/Transformer_(deep_learning)
- https://en.wikipedia.org/wiki/Template:Large_language_models
- https://en.wikipedia.org/wiki/DeepSeek
- https://en.wikipedia.org/wiki/Wikipedia:Summary_style
- https://en.wikipedia.org/wiki/Template:Excerpt
- https://ourworldindata.org/
- https://ourworldindata.org/co2-and-greenhouse-gas-emissions
- https://web.archive.org/web/2024/https://paperswithcode.com/method/multi-head-attention
- https://web.archive.org/web/2024/https://paperswithcode.com/methods
- https://ciechanow.ski/archives/ ，https://ciechanow.ski/gears/ ，https://ciechanow.ski/mechanical-watch/
- https://www.redblobgames.com/ ，https://www.redblobgames.com/pathfinding/a-star/introduction.html
- https://distill.pub/ ，https://distill.pub/2020/circuits/ ，https://distill.pub/2020/circuits/curve-detectors/
- https://ncase.me/ ，https://github.com/ncase/trust
- https://brilliant.org/courses/how-llms-work/
- https://www.3blue1brown.com/ ，https://www.3blue1brown.com/lessons/attention
- https://poloclub.github.io/transformer-explainer/
- https://github.com/bbycroft/llm-viz
- https://seeing-theory.brown.edu/
- https://mlu-explain.github.io/
- https://jax-ml.github.io/scaling-book/
- https://developer.mozilla.org/en-US/docs/Web/CSS/grid-template-columns
- https://diataxis.fr/ ，https://diataxis.fr/compass/ ，https://diataxis.fr/explanation/ ，https://diataxis.fr/how-to-use-diataxis/ ，https://diataxis.fr/map/
- https://caniuse.com/css-grid ，https://github.com/Fyrd/caniuse
- https://refactoring.guru/design-patterns/catalog ，https://refactoring.guru/design-patterns/factory-method ，https://refactoring.guru/design-patterns/python
- https://github.com/pcottle/learnGitBranching （src/js/stores/LevelStore.js）
- https://lilianweng.github.io/tags/
- https://til.simonwillison.net/
