# 第 7 轮调研：下一页、对比页、信息架构（2026-11-26）

我没有改仓库里的文件。论文、Hugging Face 数据和实验脚本都放在 `/tmp/r7/`：论文在 `papers/`，趋势数据在 `hf/`，脚本在 `scripts/`，Qwen3-0.6B-Base 的权重在 `qwen06/`。对比页和早期网站的做法由一个子代理查网页，我抽查过它的结论。GSMArena 拦截了自动访问，所以没有查到。

---

## 1. 下一页写哪个零件

### 1.1 排序

| 名次 | 候选 | 读者常卡住吗 | 和已写两页怎么衔接 | 能不能亲手弄坏 |
|---|---|---|---|---|
| **1** | **GQA**（从 MHA 讲到 MQA，再到 GQA） | 中高。`chinese_web.md` 困惑第 4 条是“分组到底怎么分，为什么效果损失不大”。B 站有 5 条 MHA/MQA/GQA 视频，播放 1 万到 2.5 万，其中东川路那条收藏/播放 9.1%，全表中位数是 5.6%。PLAN 4 把“KV cache 和 GQA”排在一起 | 最直接。`kv-cache.mdx` 已经写了“少存一点：GQA、MQA……Qwen3-0.6B 只省了一半”。`KvCalc` 里有 Qwen3-0.6B、gpt-oss、Gemma 的预设，`figures/parts.ts` 里已有 `headRows(8/1/2)` 插图。复用的东西最多 | 最强。把真模型的 KV 头硬合并，模型当场坏掉（实测见 1.3） |
| 2 | Attention：Q、K、V 为什么是三个 | 高。PLAN 2.1 第 3 行，2020 年的知乎问题 2025 年又被提出来 | 它是两页的前提，但两页都已经在文中交代了 q、k、v，读者读完 KV cache 页不会马上想看它 | 强。用 x·x 当分数，每个词都最关注自己。但要先写 PLAN §7 第 3 条的参考模型导出脚本 |
| 3 | MLA | 高（困惑第 3、13 条，B 站评论“面试问了只能打出来压缩 kv latent”） | 强。KV 页已经给出 576 和 24,576 这两个数，以及 1/57 | 中。矩阵吸收的演示更像代数推导，算不上“弄坏”。它还依赖 RoPE 和 GQA，比如 DeepSeek-V2 表 1 说 MLA 的缓存“相当于 2.25 组的 GQA” |
| 4 | RoPE | 高（困惑第 2 条，kexue 8265 评论区 85 条） | 弱，和两页都没有直接关系 | 强 |
| 5 | MoE | 中（困惑第 12 条，负载均衡） | 没有衔接 | 中。路由塌缩要模拟训练过程才能演示。12 个模型里 9 个用 MoE，素材很多 |

GQA 和 Attention 按三条标准打分是平手。选 GQA 是因为它复用 `kv.ts`、`KvCalc` 和现成插图，成本最低，而且读者读完 KV cache 页最想接着看的就是它。

**拆页要先定一件事。** PLAN 3.1 在 2026-11-25 把 MHA、MQA、GQA 拆成了三页。我建议这样处理：
- `gqa` 这一页把整条线讲完。
- `mqa` 页的问题“为什么后来多数模型选了 GQA”就是 GQA 页的内容。它可以做成短页：放 Shazeer 的速度表，用同一个组件，预设成 1 组，再链到 GQA 页的对应小节。
- `mha` 页的问题是“为什么要分成多个头”，属于 Attention 的话题，不要并进来。

### 1.2 GQA 页结构草案

**问题**：沿用 `parts.ts` 现在这句：“gpt-oss-120b 的 64 个 query 头只配 8 组 K、V，KV cache 只有每头一组的 1/8。共用会丢掉什么？”

**一句话总结（草稿）**：生成时每一步都要把整份 KV cache 从显存读一遍，KV 头越多，越占显存，也越慢。MQA 让所有 query 头共用一组 K、V，缓存降到 1/h。但每个 token 只剩一套 key 和 value 的表示，效果会掉，训练也可能不稳。GQA 把头分成 g 组，组内共用，缓存是 MHA 的 g/h，效果接近 MHA。组数常取 8：再往上加，速度变慢得越来越快；而且 8 组正好分到 8 张卡上，不用复制。

| 小节 | 交互或插图 | 读者要看到什么 | 数字和出处 |
|---|---|---|---|
| 开头（接 KV cache 页最后一节） | 无 | 生成阶段主要在读 KV cache，不是在读权重 | Qwen3-0.6B-Base：28 层 × 8 组 × 128 维（config），32K 上下文时缓存 3.50 GiB。权重的 safetensors 文件是 1,192,135,096 字节。每步读的字节里 KV 占 **76%**（我按这两个数算的） |
| 1 生成时在等什么 | **A：KV 头数滑块**。Qwen3-0.6B 固定 16 个 query 头，KV 头只能停在 16 的约数上（16/8/4/2/1），旁边写明为什么只能取这几档。读数一次只变 KV 头数这一个量。插图里被缓存的 K、V 画斜线，共用关系画无箭头虚线（`figures.md` 的建议） | 缓存、读取量、能同时服务的序列数，都和 KV 头数成正比 | 32K 时，16/8/4/2/1 组的缓存是 7.0 / 3.5 / 1.75 / 0.88 / 0.44 GiB。每步读的字节里 KV 占 86% / 76% / 61% / 44% / 28%。一张 80 GB 卡能放 10 / 20 / 41 / 83 / 167 条序列。H100 上每个词约 2.6 / 1.5 / 0.9 / 0.6 / 0.5 ms（按 3.35 TB/s 只算读一遍的字节，标“示意”） |
| 2 亲手把它弄坏 | **B：合并已经训练好的 K、V 头**。28 层各有一个开关“把这一层的 8 组合成 4 组”，另有“全部合并”“只合并 K”“只合并 V”“复制成 16 组”四个按钮。困惑度来自预先算好的表 | 头与头存的内容不同，共用必须在训练中学会，不能事后硬合并 | 本站实测，见 1.3。GQA 论文的做法：把每组的投影取平均，再接着预训练，补上原预训练步数的 5%，约 600 TPUv3 chip-days（§2.1、§3.1）。取平均好过只留第一个头，也好过随机初始化（图 4） |
| 3 共用丢掉的是什么 | **C：两个头的注意力热图**。可以选“共用同一组 KV 的两个头”或“不同组的两个头” | 同组的头仍然能看不同的地方，因为每个头有自己的 q。共用的是 key 和 value 的表示：每个 token 只剩一套 | 本站实测：去掉第 0 个 token 后，同组两头注意力分布的总变差距离是 0.51，不同组是 0.66（0 表示完全相同，1 表示毫无重叠）。效果的证据并不一致，两份都要摆出来：Llama 2 表 18（30B，150B token）里 11 项的简单平均，MHA 44.15、MQA 43.76、GQA 44.28（平均是我算的）；DeepSeek-V2 表 8（7B，1.33T token）里 MMLU 是 MHA 45.2、GQA-8 41.2、MQA 37.9 |
| 4 为什么是分组 | **D：同样每层每词 256 个数，你会怎么花**。5 种方案可选，选中后显示论文的结果 | 保留多个 query 头、只共用 K、V，好过减少头数或缩小每头维度 | Shazeer 表 1：MHA 的 ln(PPL) 1.424，MQA 1.439；同样 KV 预算下 h=1 是 1.518，h=2、d=64 是 1.480，h=4、d=32 是 1.488，h=8、d=16 是 1.513。表 3（LM1B）的 PPL：29.9、30.2、31.2、31.1、31.0、30.9。“这几种 KV 预算相同”是我算的（都是 2×128=256） |
| 4（续） | 插值和组数 | GQA-1 就是 MQA，GQA-H 就是 MHA。组数从 1 加到 8 只慢一点，再往上越来越慢 | GQA §2.2、图 6、表 1：T5-XXL 的 MHA 用时 1.51 ms、平均分 47.2；MQA 0.24 ms、46.6；GQA-8 0.28 ms、47.1。Llama 2 附录 A.2.1：8 卡张量并行时，MQA 没法按头切分，只能每张卡复制一份 KV。vLLM 的 `get_num_kv_heads` 写着 KV 头少于卡数时就复制 |
| 4（续） | 本站模型的 KV 组数表，由 `models.ts` 生成 | 8 组常见，但不是规律 | Qwen3-0.6B 16 头 8 组；gpt-oss 64/8；Inkling 24/8；Gemma 4 窗口层 32/16、全局层 32/4；Qwen3.8-27B 24/4；Flash-Next 24/2；V4-Pro 128/1，就是 MQA。为什么后几个更少，我没找到出处，页面上不要给理由 |

**先猜再看**

1. “Shazeer 2019 把翻译模型的 8 个头改成共用一组 K、V。训练一步的时间和生成每个词的时间会怎么变？”选项：都快 8 倍左右 / 训练几乎不变、生成快 10 倍以上 / 都几乎不变，因为计算量没变。**答案是第 2 个。** 论文表 2：训练每 token 13.2 → 13.0 µs，解码 46 → 3.8 µs，beam-4 是 203 → 32 µs。注意 46/3.8 ≈ 12 倍，比 8 倍还多，论文没解释原因。页面只写实测数，不要说“正好快 h 倍”。
2. “把 Qwen3-0.6B 每两组 K、V 取平均合成 4 组，不再训练，困惑度会从 16.6 变成多少？”选项：17 左右 / 几十 / 几十万。**答案是几十万（302,024）。**
3. “共用同一组 K、V 的两个 query 头，注意力分布会一样吗？”选项：完全一样，因为 K 一样 / 不一样，因为每个头有自己的 q / 只有第一层不一样。**答案是第 2 个。**
4. “T5-XXL 有 64 个头。组数从 1 加到 64，生成速度会怎样变？”选项：随组数线性变慢 / 1 到 8 组只慢一点，之后越来越慢 / 几乎不变。**答案是第 2 个**（GQA 图 6）。

**迁移题**

- **Gemma 4 31B**：全局层只有 4 组 KV、每组 512 维；窗口层 16 组、每组 256 维。128K 时缓存主要花在哪类层？答案是全局层：10 层占 10.0 GiB，50 个窗口层只占 800 MiB，存满窗口就不再增长。数字来自 `kv.ts`，这道题同时连上 SWA。
- **把 8 组 KV 的模型放到 16 张卡上做张量并行**，每张卡的缓存还能再减半吗？不能。vLLM 按 `max(1, 8 // 16)` 给每张卡 1 组，KV 头会复制。
- **连到 MLA（检验 5）**：MLA 解码时 128 个头都对着同一个 576 维的缓存打分，它是不是 MQA？vLLM 的注释写着“When using MLA during decode it becomes MQA”。DeepSeek-V3 推理代码的 `absorb` 模式里，每个头的 q 先乘上展开矩阵，再和共享的 `kv_cache` 打分。所以缓存的形状和 MQA 一样，但每个头得到的 K、V 不同。

**五个检验在页面上的位置**：
- 检验 1“解决什么问题”：开头和第 1 节。
- 检验 2“去掉会怎样”：第 1 节的滑块拖到 16 组，缓存翻倍；第 2 节硬合并，模型坏掉。另外 Llama 2 图 24 显示，MHA 在 256 长度、批大小 1024 时显存溢出，MQA 和 GQA 能跑。
- 检验 3“为什么是这个形式”：第 4 节。
- 检验 4 和 5：迁移题，加上“接着看”里的 MLA、SWA、attention sink。

### 1.3 本站实测

条件：Qwen3-0.6B-Base，权重以 float32 加载，transformers 5.17.0，WikiText-2 raw 测试集。脚本在 `/tmp/r7/scripts/gqa_*.py`，写页面时要挪进仓库的 `scripts/`。

| 做法 | 困惑度 |
|---|---|
| 原模型，8 组（前 8×1024 个 token） | 16.59 |
| 复制成 16 组（MHA 的形式） | 16.59，完全不变：GQA 就是“组内 K、V 被绑成一样”的 MHA |
| 两两取平均成 4 组 / 2 组 / 1 组 | 302,024 / 435 万 / 757 万 |
| 只留第一个头成 4 组 | 310 万。取平均更好，和 GQA 论文图 4 的排序一致 |
| 第 2 到 28 层合成 4 组，第 1 层不动 | 2,952 |
| 只合并 K / 只合并 V（全部层，4×1024 个 token，基线 13.94） | 1,677 / 614 |
| 只合并某一层（4×1024 个 token，基线 13.94） | 第 1 层 490.8；其余任何一层在 14.3 到 17.4 之间。原因我没查，页面上只写现象 |

> 2026-11-26 更新：“只合并 K / V / 某一层”后来用 8 × 1024 个 token 重跑，基线 16.59（只合 K 1,975，只合 V 642，只合第 1 层 662），页面用新数字，见 scripts/gqa/README.md。

写页面时要注意三件事：

- **不要说“论文里直接合并就能用”。** GQA 论文图 5 里 α=0（没有补训练）的点，也是每个下游任务微调到收敛以后的分数（§3.1 的 Fine-tuning 一段），所以和我的结果不矛盾。
- **热图第 0 列要单独处理。** Qwen3-0.6B 所有头的平均注意力有 51% 落在第 0 个 token 上，74% 的（头，位置）组合里第 0 个 token 拿到最高权重。热图要把第 0 列单独标“sink”，再对其余部分重新归一化，否则什么也看不出来。这个数也可以留给 attention sink 页用。
- **原点（`origin` 字段）可以先填好。** MQA：论文 2019-11，第一个开放模型是 SantaCoder，HF 仓库建于 2022-12，config 里 `attention_head_type` = multiquery。GQA：论文 2023-05，Falcon-40B 仓库建于 2023-05-24（128 个头、`num_kv_heads` = 8），Llama-2-70B 是 2023-07。

---

## 2. 两模型对比页

### 2.1 同类网站的做法

**新查到的情况**
- Hugging Face 没有官方的模型对比功能。原来的 [Open LLM Leaderboard Comparator](https://huggingface.co/spaces/open-llm-leaderboard/comparator) 现在一打开就报错（Python 3.13 删掉了 `audioop`）。从[源码](https://huggingface.co/spaces/open-llm-leaderboard/comparator/blob/main/src/results.py)看，它有“Show Only Differences”勾选框，缺失值显示成空格，分数按大小涂渐变色。
- [RTINGS 对比页](https://www.rtings.com/tv/tools/compare)：最上面是“Main Differences”，有一个阈值控件，过滤掉不重要的差别。没有明显差别时直接写一句“No major differences”。每个数值的悬停说明里写着多大的差别人才感觉得到。表头吸顶。
- [Apple iPhone 对比](https://www.apple.com/iphone/compare/)：选择的机型存在 `modelList=` 参数里。没有的功能显示“—”，读屏软件读作“Not available”。行按类别分组。
- [Raschka 对比工具的说明](https://sebastianraschka.com/blog/2026/llm-architecture-gallery-diff-tool.html)：每个字段标 Shared 或 Different。“N/A”的意思是公开资料不够。他明确写了“the gallery comparison is not an ablation study”，也就是对比表不是消融实验。

**好做法**
1. 每一列是一个模型，每一行是一个属性，格子里写短语，不写长句（[NN/g](https://www.nngroup.com/articles/comparison-tables/)）。
2. 表头吸顶，否则读者滚动后会忘了哪列是哪个（NN/g）。
3. 提供“只看差别”开关（NN/g 举了 Best Buy 的例子，HF Comparator 也有）。
4. 最上面先给一段“主要差别”。没有差别时直说（RTINGS）。
5. 相同的行不删，折叠起来。它们说明了哪些没变（Raschka）。
6. 缺失值要明确标出，并说清缺的原因（Apple、Raschka）。
7. URL 能直接分享。预设的组合要选可比的两个模型（Raschka）。

**坏做法**
1. 缺失值显示成空格。读者分不清是“没有”“没公开”还是“没加载出来”（HF Comparator，[NN/g 空状态](https://www.nngroup.com/articles/empty-state-interface-design/)）。
2. 同一个值用不同写法（NN/g 举的 SmugMug 例子）。
3. 按数值大小给格子涂色。这样颜色表示的是大小，不是差别，也违反本站“概念色只表示对应概念”的规则。
4. 评输赢，比如 llm-stats 的“Which Is Better”。或者暗示表里的差别就是效果差别的原因。
5. 用红色标“不同”（Raschka），按字符串判断是否相同。这两点上一轮已经提过。

### 2.2 本站对比页的布局草案

上一轮说对比页的 KV 行要等 KV 计算器。计算器已经做好，这一页现在可以直接开工。

- **URL**：`/llm-unpacked/compare/?a=deepseek-v3&b=deepseek-v3.2`，可选 `&len=131072`，用来设 KV 行的长度。切换模型时用 `replaceState` 更新地址。
  - a 和 b 的顺序有意义（“从 A 到 B”），交换按钮负责对调，不做重定向。
  - 遇到不认识的 id，退回默认组合，并在页面上写一句说明。
  - 不带参数打开时，预渲染一个默认组合，不留空页。
- **默认组合选 V3 → V3.2。** 这一对只差 DSA，大部分行会合并，读者第一次来就能看懂“合并的行表示相同”这个规则。
- **预设组合**：V3→V3.2、V3.2→V4-Pro、Qwen3.8-27B→Flash-Next、gpt-oss→Inkling 2 Mini（两者都是窗口 + GQA + sink + MoE，差在窗口大小、比例、循环层和位置编码）、Qwen3-0.6B→Qwen3.8-27B。
- **入口**：
  - 模型页标题旁加“和上一代对比”，需要给 `Model` 加 `basedOn` 字段。
  - 热门模型总览和侧栏加一项“对比”。
  - KV 计算器里加“和上一个模型逐项对比”。`KvCalc.svelte` 第 7 行说明它已经记着上一个模型。
- **行的分组**：按结构图的顺序排，分成基本、注意力、KV cache、FFN、位置、残差、其他。每一行都取 `models.ts` 和 `kv.ts` 的字段，按零件 id 和数值判断是否相同，不比较文字。
  - 总参数和激活参数，`models.ts` 现在还没有结构化字段，第一版先不放。
- **缺失值分三种写法**：
  - “—（没有）”：例如稠密模型没有专家，旁边写“稠密 FFN”。
  - “不挑，看全部”：例如没有 `indexTopk`。
  - “未公开”：config 和 README 都没写。
- **差别怎么标**：
  - 不同的行左边放一个墨绿小点。墨绿是界面色，用在这里不违反颜色规则。
  - 零件相同、数字不同时，零件合并成一格，只把数字拆开并加粗。
  - 不用红色，也不用概念色。
- **状态变化怎么交代**：换 B 后，变了的行淡淡闪一下，持续 300 ms，开启“减少动画”时不闪。同时有一行文字说明，例如“B 换成了 Kimi K3.1 Pro：注意力、KV 头、残差这 3 行变了”。

```
热门模型 / 对比                                              （下面这一栏吸顶）
[A ▾ DeepSeek-V3 ]  ⇄  [B ▾ DeepSeek-V3.2 ]
常用的几对：V3→V3.2 · V3.2→V4-Pro · Qwen3.8-27B→Flash-Next · gpt-oss→Inkling 2 Mini

主要差别（按数据生成）
· 注意力：B 在 MLA 上加了 DSA，每个 query 只和得分最高的 2048 个前文算注意力 → DSA
· KV cache：128K 时从 8.58 GiB 变成 10.48 GiB（1.22 倍），多出来的是索引器每层 128 维的 key
其余各行相同，已折叠  [展开]

每层用哪种注意力（同一比例尺；悬停某一层，两边同一层同时高亮）
A ▕█████████████████████████████▏ 61 层 MLA
B ▕█████████████████████████████▏ 61 层 MLA + DSA

               DeepSeek-V3              DeepSeek-V3.2
注意力
● 零件          MLA                      MLA + DSA      （链到零件页）
  头 / 缓存     ───── 128 个头，压成 512 + 64 维 ─────
● 每次挑几个    不挑，看全部              2048
KV cache（BF16，一条序列）  长度 [128K ▾]
● 每个 token    35,136 个数               42,944 个数
● 一条 128K     8.58 GiB                  10.48 GiB
FFN            ───── MoE 256 选 8 + 1 共享，前 3 层稠密 ─────
位置           ───── RoPE + YaRN ─────
[ ] 只看差别                                  数据：两份 config.json
这张表只比结构。两个模型的训练数据和配方也不同，差别不能直接当成效果变化的原因。
```

上图里的 KV 数字是我用 `kv.ts` 的公式算的：V3 是 61×576，V3.2 再加 61×128。

---

## 3. 首页和入口页的信息架构

### 3.1 现状：半成品的信号集中在四处

- **图鉴**：36 张卡里 34 张写着“还在写”。
- **首页问题列表**：6 题里 4 题写着“还在写”，标题下还有一句“目前写好 2 篇，其余在写”。这是进度计数，和“不显示进度”的硬要求很接近。
- **结构图**：悬停任何没写的零件都显示“还在写”（`ModelDiagram.svelte` 第 324 行）。
- **写好的两页的结尾**：“接着看”的三张卡全是还没写的页。
  - √d 页接的是 attention、attention-sink、qk-norm。
  - KV 页接的是 mla、gqa、swa。
  - 原因是 `Topic.astro` 里 `next = [...outgoing, ...incoming].slice(0, 3)` 不优先选写好的页。

占位页本身也有问题：
- 13 个占位页连“哪些模型用了它”都没有：tokenizer、embedding、attention、mha、sampling，以及 8 个工程零件。这些页只剩一句问题和一个“正在写”框。
- 占位框里的“在 GitHub 上关注进度”链接，指向的仓库现在还是初始占位版本，链过去看不到进度。

### 3.2 同类网站怎么处理

- **只列写好的**：[Ciechanowski 的归档](https://ciechanow.ski/archives/)、[Seeing Theory](https://seeing-theory.brown.edu/)、Distill、Lil'Log，都不出现“即将推出”。bbycroft 把没做完的 GPT-3 示例在代码里直接关掉（`enabled: false`）。
- **列出未写的条目，但保证它有用**：
  - Raschka 的概念页只有 350 到 400 词，但每页都有数字、config 字段和用到它的模型（[例子](https://sebastianraschka.com/llm-architecture-gallery/attention-mechanism-distribution/)）。
  - [Wikipedia 的 stub 规范](https://en.wikipedia.org/wiki/Wikipedia:Stub)：至少有定义和 1 到 3 个来源，提示放在页尾。“under construction”模板不该用在几乎没内容的新条目上。
  - [MDN](https://developer.mozilla.org/en-US/docs/MDN/Writing_guidelines/Page_structures/Banners_and_notices) 的状态标签由数据生成，手工改了会被覆盖。
- **反例**：Maggie Appleton 的花园用手工维护的成熟度标签，现在筛选器里每一类的计数都是 0，标签已经失效。
- **信任**：NN/g 说，点进去却什么都没有，效果等同于断链，会损害可信度（[NN/g](https://www.nngroup.com/articles/trustworthy-design/)）。

### 3.3 建议，按优先级排

1. **把占位页改成“速查页”，不承诺什么时候写完。** 下面每一项都由数据生成：
   - 一句话说明它是什么：在 `parts.ts` 加一个 `gist` 字段，36 条一次写完。
   - 谁在用、关键数字：现在已经有。
   - 论文出处和第一个开放模型：这就是上一轮时间线要用的 `origin` 字段，一份数据两处用。
   - 站内已经能看到它的地方：例如 GQA、SWA、Gated DeltaNet 都对应 KV 计算器里的某个预设。
   - 一两条站外好读的讲解：例如苏剑林的 [kexue.fm/archives/10091](https://kexue.fm/archives/10091) 可以挂在 MQA、GQA、MLA 下。
   - 占位框里只留一句“讲解还没写，下面是能从模型配置里查到的”。删掉 GitHub 进度链接，也删掉“它会从……讲起”那段承诺。
   - tokenizer、embedding、attention、sampling 这四个基础零件，补一行“本站 12 个模型都有”。
2. **卡片和结构图上去掉“还在写”。** 写好的卡已经有墨绿边框和“读这一页 →”，区别足够明显。未写的卡只显示问题。结构图的悬停提示改成显示 `gist`。状态继续由内容集合算出来，不手工维护。
3. **首页问题列表**：删掉“目前写好 2 篇”这句。没写的问题链到速查页。MLA 那题可以先链到 KV 页计算器的 V3 预设，题干里的 8.6 GiB 和 488 GiB 本来就出自那里。GQA 写好后补一道 GQA 题。
4. **“接着看”优先放写好的页**，其余用速查卡补齐。改动只在 `Topic.astro` 里给 `next` 加一次排序。
5. **不建议只展示写好的页。** 图鉴和结构图是这个网站的地图，模型页的零件卡也依赖它们，而且速查内容来自 12 个模型的真实配置，本身就有用。工程实现那一墙最空，8 个零件没有模型数据，可以先把它压缩成首页上的流水线条带。

---

## 4. Hugging Face 趋势榜：和 11-25 相比的变化

数据来自 2026-11-26 抓取的 `sort=trendingScore`，前 30 条和前 1000 条。**本站 12 个模型都不需要换。** 名次基本不变：
- Inkling 第 1；Qwen3.8-27B 第 13（原第 14）；V4.1-Flash 两个仓库分别第 35 和第 79。
- Kimi K3.1 Pro 第 84；Flash-Next 第 88；GLM-5.3-Flash 第 172（原第 155）。
- V4-Pro 第 273；gpt-oss-120b 第 305；V3.2 第 535（原第 608）；V3 不在前 1000。

只列变化：
- **前 30 里有 6 个是 Inkling 2 Mini 的衍生版**（GGUF、去审查版、Strata 等）。unsloth 的 GGUF 排第 2，下载 245 万。结构上没有新东西。
- **新上榜 TML-d24-varloop-research**（第 28，README 写 11 月 20 日发布）：Inkling 2 Mini 的可变循环次数版本，config 里有 `loop_config.is_varloop: true`、`gate_rank: 64`，26.39B 参数。上一轮循环层页的迁移题“跑到 10 遍会怎样”说的就是它，在循环层页引用即可，不用加成第 13 个模型。
- **新上榜 Ternary-Bonsai-2.5-27B-GGUF**（第 6，11-24）：Qwen3.8-27B 的三值版本，每个权重 1.76 位，5.93 GB，FP16 版是 53.8 GB（README）。可以给量化页当例子。
- **其余新面孔不收录**：Sulphur-3 以 MiniMax-H3 为底座，h3 没有 config，MemT 是 Nemotron 的微调版，DaisyRose 和 clairic 是 Qwen3.8-27B 的微调版。
- **数据小订正**：`hf-models-2026-11.md` 写的“gemma-4-31B dl 5,431,138”，其实是 `google/gemma-4-31B-it` 仓库的下载量（第 321）。`models.ts` 的 configUrl 指向的 base 仓库只有 39,998 次下载（第 592）。页面没引用下载量，所以不影响内容。

---

## 没核实或有限制的地方

- 实测只跑了一次：8×1024 和 4×1024 个 token，没有误差范围。第 1 层为什么特别关键没查。
- H100 上的每词耗时只按读一遍字节估算，必须标“示意”。
- Shazeer 的解码加速 12 倍超过 8 倍，原因论文没说。
- GSMArena 没查到。HF Comparator 现在打不开，结论来自它的源码。
- 新模型用的 KV 组数（4、2）为什么比 8 少，没有找到出处。

**来源**：[GQA 2305.13245](https://arxiv.org/abs/2305.13245) · [MQA 1911.02150](https://arxiv.org/abs/1911.02150) · [Llama 2 2307.09288（附录 A.2.1、表 18、图 24）](https://arxiv.org/abs/2307.09288) · [DeepSeek-V2 2405.04434（表 1、表 8）](https://arxiv.org/abs/2405.04434) · [Qwen3-0.6B-Base config](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/main/config.json) · [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) · [vLLM model.py](https://github.com/vllm-project/vllm/blob/main/vllm/config/model.py) · [DeepSeek-V3 推理代码](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) · [Falcon-40B](https://huggingface.co/tiiuae/falcon-40b) · [SantaCoder](https://huggingface.co/bigcode/santacoder) · [HF 趋势 API](https://huggingface.co/api/models?sort=trendingScore&limit=30) · [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) · [Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) · [NN/g 对比表](https://www.nngroup.com/articles/comparison-tables/) · [Maggie Appleton](https://maggieappleton.com/garden-history) · 其余链接见正文。