# KV cache 页调研（第 6 轮，2026-11-26）

**调研范围**：WebSearch 工具这一轮一直报 API 错误，所以改用三条路：直接抓已知页面，调 Stack Exchange 和 CSDN 的搜索接口，再从 Hugging Face 下载 config 自己算。

**没读到原文的**：知乎（403）、Medium（403）、Reddit（被拦）、CSDN 正文（要人机验证，只拿到搜索摘要）。这几处的困惑信号沿用第 2 轮 `docs/research/` 里的记录。

**数字口径**：凡是我自己算的，都写明“我算的”。

---

## 1. 专业的人怎么讲 KV cache

| 来源 | 用什么图讲 | 讲到的点 | 值得借鉴 | 容易误导 |
|---|---|---|---|---|
| [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/)（2022） | 一张 KV 示意图、一张 roofline 图 | 每 token 字节数 2·2·n_layers·n_heads·d_head；算一个 token 的 k、v 只占整次前向计算的 1/6，这样每步省下的量还要乘以当前长度；A100 上 312e12/1.5e12 ≈ 208，批量小于 208 时受显存带宽限制；52B 模型放 3 张 A100 后只剩 16 GB，约 8000 个 token | 用“一张卡还能放多少 token”讲容量 | 公式默认 MHA（KV 头数等于头数）；没讲 Q，也不用 prefill 这个词；“小批量时干脆不用缓存”只在特定条件下成立，文中容量数字也有算错（23000 应为约 26,700） |
| [JAX Scaling Book, All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/)（Google DeepMind） | 不用缓存和用缓存的采样动画；GMQA、分页、前缀树示意 | 公式里用 KV 头数 K；LLaMA 2-13B 一条 8192 序列 6.7 GB，“Just 4 of these exceed the memory usage of our parameters”；decode 时注意力的计算强度约为 1，“basically always memory bandwidth-bound during attention”；每步时间 ≥（批量 × KV + 参数）÷ 带宽 | 最后这条下限公式最好用，可以直接放进第 5 节 | 例子用 TPU，篇幅很长，不适合读者第一次接触 |
| [HF Transformers 文档 Cache explanation](https://huggingface.co/docs/transformers/main/en/cache_explanation) | 公式里标出 `cached` 的 k₁…k_{t−1}；有缓存和没缓存的对比表 | 原文：“Once a token is processed, its representation never changes with respect to future tokens”，并说明只需要最后一个 token 的 q；缓存按层存；动态缓存、静态缓存、滑窗缓存三种实现 | 一句话把缓存成立的原因落在因果掩码上，是我见过最准的说法 | 只有公式，没有图 |
| [HF 博客 KV Caching Explained（nanoVLM）](https://huggingface.co/blog/kv-cache)（2025-06-04） | 用 ASCII 画 5×5 和 6×6 矩阵，标出哪些格是重复的、哪些是新的 | 明确写了 prefill 和 decode；代码用 `assert_close` 证明旧的 K、V 不变 | 5×5 到 6×6 的对比最接近我们的图 (a) | 图例一开始画反了，读者指出后才改，可见这种图很容易标错；没解释 Q；“38% 提速”没给硬件和长度 |
| [Raschka, Coding the KV Cache](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms)（2025-06-17） | “Time flies”逐步重编码的图；第 3 步没缓存和有缓存并排 | 124M 模型在 Mac Mini M4 的 CPU 上生成 200 个 token，约快 5 倍；缓存的代价是显存和代码复杂度，训练时用不上；小模型在 GPU 上编译后，不用缓存反而更快 | 同一步并排对比；老实交代什么时候收益小 | 不讲 Q；文中把累计复杂度和单步复杂度混着说 |
| [DeepSeek-V2 论文表 1](https://arxiv.org/abs/2405.04434) | 一张表加一张 MHA/GQA/MQA/MLA 结构图 | 每 token 缓存的元素数：MHA 2n_h·d_h·l，GQA 2n_g·d_h·l，MQA 2d_h·l，MLA (d_c+d_h^R)·l ≈ 9/2·d_h·l；“equal to GQA with only 2.25 groups” | 按元素个数算，和存储精度无关；所有方案落在同一个量上 | 摘要里的“KV cache 减少 93.3%”是和 DeepSeek 67B（95 层，8 组 KV）比的，而且部署时把 KV 量化到平均 6 bit。我按 config 算：只看结构、都按 BF16，是 389,120 B 对 69,120 B，减少 82.2%；再乘 6/16 才正好是 93.3%。页面引用时要拆开说 |
| [vLLM / PagedAttention 论文](https://arxiv.org/abs/2309.06180)（SOSP 2023） | 图 1 是显存条：13B 模型在 A100-40GB 上，权重约 65%，KV 接近 30%；图 3 标出三种浪费 | OPT-13B 每 token 800 KB，一条 2048 的请求最多 1.6 GB；以前的系统只有 20.4%–38.2% 的 KV 显存真的存了 token；decode 受显存限制，批量被 KV 卡住 | 图 (b) 可以学这种显存条画法 | 800 KB 用 hidden size 算，只对 MHA 成立 |
| [NVIDIA, Mastering LLM Techniques: Inference Optimization](https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/) | 图 1 是 prefill/decode 示意，另有 GQA 和分页的引图 | prefill 是矩阵乘矩阵，decode 是矩阵乘向量；Llama 2 7B 跑 4096 个 token 约 2 GB | 矩阵乘矩阵和矩阵乘向量的对照 | 公式把 n_heads·d_head 换成 hidden_size。对 Llama 2 70B 这种 GQA 模型会高估 8 倍（按 80 层、8 组 KV 算），很多计算器照抄了这个错 |
| [Databricks, LLM Inference Performance Engineering](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) | roofline 图、批量表 | 公式正确，带 n_kv_heads；Llama-2-70B 在 1024 长度下，批量 1 是 0.312 GiB，批量 64 是 20 GiB；MBU 例子：7B、16 bit、每 token 14 ms，就是 1 TB/s，放在 2 TB/s 的卡上 MBU 为 50%；批量 64 时吞吐涨 14 倍、延迟涨 4 倍 | MBU 例子可以直接改成我们第 5 节的数字 | 无 |

**补充来源**：
- [Pope 等 2022](https://arxiv.org/abs/2211.05102)：原文“For a 500B+ model with multihead attention… batch size 512 and context length 2048, the KV cache totals 3TB, which is 3 times the size of the model's parameters”。[Lilian Weng 的推理优化文章](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)转述了这句，但没写模型和 MHA，此外对 KV cache 再没有展开。
- [Jay Mody 的 picoGPT 文章](https://jaykmody.com/blog/gpt-from-scratch/)没有 KV cache 一节，只链到 kipply，不必参考。
- [Sam Rose 的 Prompt caching 交互页](https://ngrok.com/blog/prompt-caching)从“API 上缓存过的 token 便宜 10 倍”切入，切入点好。但图里的 W_V 是 W_Q 的复制，画出来的“cached V”也是 K 的数。这说明 Q、K、V 的示意图很容易做错，我们的数据要从真实模型导出。

**共同的缺口**：几乎所有来源都只演示了“存 K、V”，没说清“旧的 Q 为什么再也用不到”。只有 HF 文档那一句把原因落在因果掩码上。这正是本页要补的。

---

## 2. 最值得正面回答的误解

### ① 为什么不缓存 Q

**证据**：
- [知乎问题 653658936](https://www.zhihu.com/question/653658936) 的回答从 2024-09 一直到 2026-08，见 `docs/research/zhihu_wechat.md`。
- [AI Stack Exchange 48185](https://ai.stackexchange.com/questions/48185/why-not-cache-the-q-query-matrix) 有 3,047 次浏览。其中一条回答指出 ChatGPT 的说法“Q is recomputed every time”是错的：旧的 Q 既不存，也不重算。
- B 站向量隐修会的热评问“不存的意思是它用不着还是必须重新算”（35 赞）。

**准确回答**：
- 第 t 步的输出只需要注意力矩阵的第 t 行，o_t = Σ_{i≤t} softmax(q_t·k_i/√d)·v_i。
- 旧的 q_i 只用来算旧词的输出 o_i。因果掩码让 o_i 不受后来的词影响，算完就不会再变，所以旧的 Q 以后谁也不读。
- 旧词的 k_i、v_i 不一样：之后每个新词的 q 都要和它们算一遍，所以要存。
- **prefill 为什么算全部 Q**：下一层算这些 token 的 K、V，需要这一层这些 token 的输出，而算输出要用它们的 Q。算完以后这些 Q 就丢掉了。
- **反证数字**：DeepSeek-V3 每层每 token 的 Q 是 128×192 = 24,576 个数，KV 只有 576 个，存 Q 要多存 42 倍（我算的）。

### ② 缓存的是不是注意力分数

**证据**：
- B 站 LLM张老师 的视频下有两条热评说法相反：66 赞的说“复用之前 token 的 qk.t 的结果”，93 赞的说“只需要缓存 k 和 v，不用缓存 q·k”（见 `docs/research/bilibili.md` 3.5 节）。
- HF 社区文章下也有读者问同一件事，正文没有回答。

**准确回答**：
- 新的一行分数 q_t·k_i 里有新的 q_t，每一步都是新的，没法提前存。
- 旧的那几行分数是给旧词算输出用的，之后再也不读。
- 能跨步复用的只有 K、V。
- 顺带一提：FlashAttention 在 prefill 时连完整的分数矩阵都不落进显存，见 parts.ts 里 flash-attention 那页的问题。

### ③ 双向注意力（BERT）能不能用 KV cache

**准确回答**：不能直接在末尾追加。
- 去掉掩码后，加一个新词会改变所有旧词在第 1 层的输出，因为旧词现在也能看到新词。于是从第 2 层起，旧词的 K、V 全都变了。
- 只有第 1 层的 k、v 不受影响，因为它们只由词本身和位置决定。

**两种实际情况**：
- **编码器-解码器**（T5、Whisper）：编码器只跑一次，交叉注意力的 K、V 算一次就一直用。HF 有专门的 `EncoderDecoderCache` 存这两类缓存（见 [cache_utils.py](https://github.com/huggingface/transformers/blob/main/src/transformers/cache_utils.py)）。
- **扩散语言模型**（LLaDA、Dream）：用的是双向注意力，没有精确的 KV cache。[Fast-dLLM](https://arxiv.org/abs/2505.22618) 用“block-wise approximate KV Cache”，“negligible performance drop”。它报的 27.6 倍吞吐提升是和并行解码一起测的。

### ④ KV cache 省的是计算还是显存

**常见说法**：CSDN 搜索摘要里普遍写“空间换时间”。这只说对了一半。

**准确回答**：
- **先用显存换计算**。不缓存时，生成第 t 个词要把前 t 个词重新过一遍模型。用缓存后，线性层每步只算 1 个词，注意力每步算 t 个点积。
- **算多少**：按 Qwen3-0.6B 估算，提示 1000 个词、再生成 1000 个词，只看线性层，不缓存的计算量约是缓存的 750 倍（我算的，示意）。
- **代价**：显存随长度和并发数线性增长。decode 每一步都要把权重和全部 KV 从显存读一遍，所以瓶颈转到显存容量和带宽上。之后的 GQA、MLA、KV 量化、PagedAttention 省的都是显存。
- **吞吐怎么提上去**：B 站 RethinkFun 的热评问过“vllm 怎么加速的”（96 赞）。答案是显存省下来，同一批能多放几条序列；一次读权重分给更多请求，吞吐就上去了。

### ⑤ 可选：KV cache 是模型的能力还是推理框架的

**准确回答**：
- KV cache 是推理实现，训练时不用。
- 它有多大由模型结构决定：层数、KV 头数、每头维度、哪些层根本不存。

**措辞要注意**：缓存把注意力的总计算从 O(n³) 降到 O(n²)，单步从 O(t²) 降到 O(t)，不是“降到 O(n)”。

---

## 3. 现有计算器的好做法和坏做法

| 工具 | 好做法 | 坏做法 |
|---|---|---|
| [Raschka Memory Calculator](https://sebastianraschka.com/llm-architecture-gallery/memory-calculator/)，计算方法见[这一页](https://sebastianraschka.com/llm-architecture-gallery/kv-cache-calculations/) | 权重和 KV 分开显示，两者精度独立；每个模型的每 token 字节数按 GQA、MLA、索引器分别算好（我核对过，Qwen3.8 是 64 KiB、Kimi K3.1 Pro 是 33 KiB、V3 是 68.6 KiB，和我算的一致）；单位写明是 GiB；设置存在 URL 里；明说“The sum alone cannot determine whether a model fits on a GPU” | 滑窗层按“全部保留”算，所以 Gemma 4 31B 显示每 token 850 KiB，而实际随长度增长的只有 10 个全局层的 80 KiB；线性注意力的固定状态直接不算；没有显卡对比图 |
| [kvcache.io / LMCache kvcache-view](https://github.com/LMCache/kvcache-view) | 20 多个模型可切；上下文可以拉到 1 亿；按数据类型显示要几张 GPU | README 写“exponential memory growth”，但 KV 是线性增长的；有一个 FlashAttention 开关，打开后显示“O(n²) → O(n·d)”和省显存的大框（我读了代码），把 FlashAttention 和 KV cache 混为一谈；“Efficiency”指标定义奇怪；粒子动画和“爆炸”这类说法正是本站要避免的 |
| [apxml VRAM Calculator](https://apxml.com/tools/vram-calculator) | 把“同时在线的会话”（各占一份 KV）和“每步解码的批量”分开，这很准确；每个输入框下面都有一句说明；有上下文长度预设 | 没选模型时把“~0ms”显示得像实测值；两个面板写的显存容量不一致（16 GB 和 12 GB）；预设写成 33K、66K；“MHA”标签没有解释；控件太多 |
| vLLM 启动日志（[kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_utils.py)） | 输出“KV cache size: N tokens, Maximum concurrency for L tokens per request: X x”，把容量直接换成“能放几条满长请求” | 无 |

**提炼给图 (b) 的原则**：
1. 只给一个滑块（上下文长度），模型用按钮切换。
2. 精度固定为 BF16，在正文里说明 FP8 会减半。
3. 第二个读数学 vLLM，写成“这张卡只放 KV，能放几条这么长的序列”，不另加并发滑块。
4. 分开画三部分：随长度增长的、滑窗层封顶的、线性层固定的。
5. 权重只用一行字交代，不进对比条，因为 V3 的权重本身就要 9 张卡。
6. 公式要用 KV 头数，不能用 hidden_size。

---

## 4. 页面结构建议

**takeaway 草稿**：
> 生成时，旧词的输出已经算完，因果掩码保证它们不会再变，所以旧词的 Q 用一次就没用了。每个新词都要拿自己的 Q 去和全部旧词的 K、V 算，所以 K、V 要存。存下的量等于层数 × 2 × KV 头数 × 每头维度 × 字节数 × 长度，随长度和并发数线性增长，而且每生成一个词都要从显存读一遍。

### 导语和先猜题 1

**导语**：模型一次只生成一个词，新词要看前面所有的词。上一步已经为这些词算过 K、V，这一步是重算还是存下来？Q 呢？

**先猜题 1**：第 6 步要生成下一个词。为了少算，前 5 步算过的东西里，最值得存的是哪些？

| 选项 | 是否正确 |
|---|---|
| Q、K、V 都存 | |
| 只存 K、V | 答案 |
| 存每对词的注意力分数 q·k | |

解释写误解 ① 和 ② 的要点。

### 亲手把它弄坏：每一步都从头算

**图 (a) 第一个实例**：
- **默认状态**：“没有缓存”。用 6～8 个中文词，例如“床前明月光”，这个例子在 B 站楼中楼里讲通过（53 赞）。权重最好从 Qwen3-0.6B 导出；导出脚本还没写，没导出之前要标“示意”。
- **布局**：
  - 左边一列是 Q，蓝色；上面是 K 行，橙色；V 列是绿色。
  - 中间是下三角矩阵，上三角画斜线，标“被掩码挡住”。
  - 右边是一条会变长的“KV cache”。
- **控件**：“下一步”按钮，和“没有缓存 / 有缓存”切换。每次操作只改一样东西。
- **没缓存时读者要看到**：
  - 每一步整个三角都重画一遍；
  - 旧的几行标出“和上一步完全相同”；
  - 计数写“这一步算了 t 个 q、t 个 k、t 个 v，t(t+1)/2 个点积”。
- **切到有缓存后读者要看到**：
  - 只有最后一行亮起来；
  - 旧的 q 变淡，标“用过了，不存”；
  - K、V 条多出一格，标“新存入”；
  - 计数写“1 个 q、1 个 k、1 个 v、t 个点积”。
- **切换时**：在同一步上并排给出两种模式的数字，交代清楚变了什么。

### 为什么 Q 用一次就够了

**正文**：
- 推导写误解 ① 的回答。
- 补上 prefill 为什么要算全部 Q。
- 给出存 Q 的反证数字：DeepSeek-V3 要多存 42 倍。

**替代方案并排**（对应验收标准第 3 条）：

| 替代方案 | 为什么没选 |
|---|---|
| 全部重算 | 计算量随长度涨 |
| 连 Q 一起存 | 存了也没人读 |
| 存注意力分数 | 新的一行要用新的 q，旧行不再读 |
| 存每层的输入 x，读的时候再乘 W_K、W_V | 可行。Qwen3-0.6B 的 hidden 是 1024，每层 K+V 是 2048，这样存能省一半显存，但每一步都要把旧词的投影重算一遍。MLA 就是把这条路走通的做法 |

最后这条正好回答 kexue.fm 评论区问过的“等于把 KV Cache 换成了 x Cache？”（见 `docs/research/chinese_web.md`），顺势链到 MLA。

**先猜题 2**：去掉因果掩码，让每个词也能看后面的词（BERT 就是这样）。末尾加一个词后，前面词的 K、V 还能直接用吗？

| 选项 | 是否正确 |
|---|---|
| 都能用，K、V 只取决于词本身 | 常见的错误直觉 |
| 只有第 1 层的能用 | 答案 |
| 一层都不能用 | |

**图 (a) 第二个实例（预设“去掉掩码”）**：缓存开着，每走一步：
- 旧的行变成失败红，显示变化量；
- 旁边一条小的“第 2 层 K、V”标“过期”。

这个组件和第一个实例共用，做法和 MHA/MQA/GQA 三页共用组件一样。读者在这里亲手把缓存弄坏。

### 存下来有多大

**先猜题 3**：同样 32K 上下文，Qwen3-0.6B（0.6B 参数）和 DeepSeek-V3（671B 参数），谁的 KV cache 大？

| 选项 | 是否正确 |
|---|---|
| V3，大约大 1000 倍 | |
| 差不多 | |
| Qwen3-0.6B 更大 | 答案：3.50 GiB 对 2.14 GiB |

解释：KV cache 只看层数、KV 头数和每头维度，和专家、FFN 无关。V3 用 MLA，每层只存 576 个数；0.6B 每层存 2×8×128 = 2048 个。

**图 (b)**：
- 主图是 KV 随长度变化的直线，纵轴线性，横着画一条 80 GB 的线。
- 滑块在 1K、4K、32K、128K、256K、1M 几档停靠。超过模型原生长度的档位变灰，标“原生最长 32K”，不要偷偷截断。
- 切换模型时，上一个模型的线保留成浅灰并带标签，这样读者看得出变了什么。
- 图下写公式条，例如“61 层 × 576 个数 × 2 字节 = 68.6 KiB/词”，切模型时变化的因子要高亮。
- 读数：
  - 每个词多少 KiB；
  - 这条序列多少 GiB；
  - 占 80 GB 卡的比例；
  - 只放 KV 能放几条。

**图 (b) 的数据**（BF16，单条序列，只算 KV，GiB；我按 config 算）：

| 模型 | 随长度增长 | 封顶或固定的部分 | 32K | 128K | 原生最长时 |
|---|---|---|---|---|---|
| Qwen3-0.6B | 112 KiB/词 | 无 | 3.50 | 超出原生长度 | 32K：3.50 |
| gpt-oss-120b | 36 KiB（18 个全局层） | 18 个滑窗层封顶 4.5 MiB | 1.13 | 4.50 | 128K：4.50 |
| Gemma 4 31B | 80 KiB（10 个全局层，HF 实现存 K、V 两份） | 50 个滑窗层封顶 0.78 GiB | 3.28 | 10.78 | 256K：20.78 |
| Inkling 2 Mini | 32 KiB（循环后共 8 份全局层缓存） | 40 份滑窗层缓存封顶 0.16 GiB | 1.16 | 4.16 | 1M：32.2 |
| DeepSeek-V3 | 68.6 KiB | 无 | 2.14 | 8.58 | 160K：10.72 |
| DeepSeek-V3.2 | 83.9 KiB（含 128 维索引器 key） | 无 | 2.62 | 10.48 | 160K：13.1 |
| Qwen3.8-27B | 64 KiB（16 层） | GDN 状态固定约 72 MiB | 2.07 | 8.07 | 256K：16.07 |
| Kimi K3.1 Pro | 33 KiB（24 层） | KDA 状态固定约 207 MiB | 1.23 | 4.33 | 1M：33.2 |
| GLM-5.3-Flash | 11 KiB（11 层 × 512，索引器没算） | 固定约 68 MiB | 0.41 | 1.44 | 1M：11.07 |

**数据说明**：
- 线性层的固定状态按 BF16 估算。
- V3.2 的 KV 在 vLLM 里实际存 FP8，[每 token 656 字节](https://vllm.ai/blog/2025-09-29-deepseek-v3-2)。
- V4-Pro 我估算 BF16 约 9.6 KiB/词，和 models.ts 里“KV 是 V3.2 的 10%”基本对得上。但压缩层要读推理代码才能确认，建议标“估算”或者先不放。
- 显卡容量：[H100 SXM 是 80 GB、3.35 TB/s](https://www.nvidia.com/en-us/data-center/h100/)。全站用 GiB，那就说明“按 80 GiB 画”。nvidia-smi 上常见读数是 81,559 MiB，这个数这一轮我没核实，用之前要查。

### 代价：每生成一个词都要把它读一遍

这一节只写文字和数字，不加第三张图。
- **带宽**：Qwen3.8-27B 的 BF16 权重是 55.6 GB（safetensors 文件大小）。在 3.35 TB/s 的卡上，批量 1 时每步至少 16.6 ms，也就是最多约 60 词/秒。128K 上下文再加 8.7 GB 的 KV，每步至少 19.2 ms。公式用 JAX Scaling Book 的下限。
- **并发**：JAX Scaling Book 说 4 条 8192 序列就超过了 13B 的权重；Pope 等人说 3 TB 是参数的 3 倍；PagedAttention 论文说以前的系统只有 20.4%–38.2% 的显存真正被 token 用上。这些都留给“接着看”的那几页。

### 换一个情境想想（迁移题）

**主题：前缀共享**。两个请求开头 3000 个词完全一样（同一份系统提示），后面才不同：
- 前 3000 个词的 K、V 能不能算一次两边共用？**能**。因果掩码下，前缀的 K、V 只取决于前缀本身。
- 中间改一个词呢？从这个词往后全部作废，前面的还能用。OpenAI 文档的原话是“[Cache reuse requires the entire rendered prefix to match](https://developers.openai.com/api/docs/guides/prompt-caching)”。
- 如果是双向注意力呢？改任何地方都全部作废。
- 这道题连到 RadixAttention，也连到读者熟悉的“缓存 token 便宜 10 倍”。

**备选：Inkling 2 Mini**。它把第 7 到 18 层跑 3 遍，权重只有一份，这几层的 KV 要存几份？
- **答案**：3 份。每一遍的输入不同，算出的 K、V 也不同。
- **代码证据**：transformers 的实现会给每一遍追加一份缓存层，原文注释“Each pass uses its own copies of the loop cache layers”（[modeling_inkling2_loop.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py)）。
- **结论**：循环省了权重，没省 KV。

### 接着看

现在 `parts.ts` 里 kv-cache 只连了 gqa 和 paged-attention。建议补上：
- mla（存 x 的那条路）
- swa（每层封顶）
- gated-deltanet、kda（固定状态）
- radix-attention（迁移题）
- quantization（KV 用 FP8）

**页面篇幅**：正文约 6 节，和 √d 页相当。

---

## 5. Hugging Face 趋势榜对照

2026-11-26 抓了前 40 名。现有 12 个模型都还该留，不用换。

| 模型 | 名次 | 建议 |
|---|---|---|
| Hy4-flash | 第 13 | 第 4 轮就列为第一档，但 models.ts 里没有。它是 12 层 DSA 加 30 层窗口 512 的 SWA，还有 mHC 和 Engram。如果要加，只加这一个 |
| Kolibri-1.1 | 第 21 | config 里有跨层共享 KV（`kv_source_layers` 让第 9、14、49 层用第 4 层的 KV，第 34、39、44 层用第 29 层的），可以留作 KV cache 页的例子，不必收录 |
| Ling-3.2-air、SenseNova-Loop-9B、ERNIE-5.5-Flash | 各在前 30 | 结构和已有模型重复，不加 |
| MemT-1.0-Pro、DaisyRose-27B | 各在前 30 | 都是微调版，不加 |

这些名次和结论来自[趋势 API](https://huggingface.co/api/models?sort=trendingScore&limit=40) 和各模型的 config.json。