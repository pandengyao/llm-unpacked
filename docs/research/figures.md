# 论文和专业博客怎么画机制图：配图调研

> 2026-11-25。看了 15 篇论文原图和 8 个专业博客，提炼本站插图的画法规则。原图下载在本机 /tmp/llmu-figref/（不进仓库）。线宽和字号是目测。


看图方式：有 HTML 版的 arXiv 论文直接下载 PNG；只有 PDF 矢量图的论文，用 PyMuPDF 渲染图所在区域；博客下载原图；Hugging Face 博客的 mp4 用 ffmpeg 抽帧。线宽和字号都是目测的。本站现状是在 1440 宽下截的首页（`dist/` 构建产物），截图在 `/tmp/llmu-figref/site/`。

## 1. 各来源记录

### 论文

**1.1 Attention Is All You Need，图 1、图 2**（https://arxiv.org/abs/1706.03762，`transformer/`）
- 画了什么：图 1 是编码器-解码器结构。重复的部分放在浅灰圆角底框里，旁边写 N×。残差从主干绕过子层，回到 Add & Norm。位置编码画成一个正弦波小图标加 ⊕。图 2 右边是多头：Linear 和注意力块后面叠几层半透明副本，再用大括号标 h。
- 省略了：张量形状和头数。
- 视觉做法：盒子按类型填浅色，一共 6 种（注意力橙、FFN 蓝、Add & Norm 黄绿、Embedding 粉、Linear 淡紫、Softmax 绿）。描边是黑色粗线，箭头是实心三角。
- 一眼能懂：子层的顺序、残差、重复 N 次、多头并行。
- 需要正文：这里是 Post-Norm；从编码器连到解码器的那条线代表 K、V。
- 后来的 GDN、Kimi Linear、Switch、Grootendorst、Raschka 都沿用了这套语法：灰底框、浅色类型盒、绕行残差、⊕。

**1.2 GQA 论文 图 2**（https://arxiv.org/abs/2305.13245，`gqa/`）
- 画了什么：Multi-head、Grouped-query、Multi-query 三栏并排。每栏三行，Values 橙、Keys 红、Queries 蓝，每个头是一根竖的圆角长条。8 个 Q 分别对应 8、4、1 对 K、V。
- 视觉做法：3 种颜色，浅色填充加同色描边。表示共用的连线是细虚线，不带箭头。行名只在左边写一次，本文方法的标题加粗。
- 一眼能懂：K、V 头变少，Q 头不变。
- 没画缓存，所以“为什么省内存”要靠正文。

**1.3 DeepSeek-V2 图 3、图 2**（https://arxiv.org/abs/2405.04434，`dsv2/`）
- 图 3 在 GQA 那张图的模板上加了第四栏 MLA，又加了“缓存”这一维：被缓存的长条画斜线阴影，右上角放图例“Cached During Inference”。MLA 栏里，每个头的 K、V 不带斜线，只有右边一根“Compressed Latent KV”带斜线，一个粗黑箭头“projection”从它指向各头。整张图几乎是单色的（深蓝描边、淡蓝填充），只用斜线这一种纹理，就讲清了“谁被缓存”。这是本次看到的缓存最好的画法。latent 有多小、解耦的 RoPE 部分，图上都没有。
- 图 2 用蓝色虚线框放大出 DeepSeekMoE 和 MLA 两部分。MoE 里共享专家是绿色 1…N_s，路由专家是蓝色 1…N_r；Router 旁有一个小柱状图写 Top-K_r，黄色虚线把门控值送到 ⊗。MLA 部分的向量画成“圆角条里一串小圆圈，中间用 … 省略”，多头画成层叠；变量用粗体加上下标（c_t^KV、q_{t,i}^R）；被缓存的 c_t^KV 和 k_t^R 用斜线圆点。这张图信息密度很高，没有正文读不懂 C、R 上标的意思。

**1.4 DeepSeek-V3 图 3（MTP）、图 7（FP8 分块量化）**（https://arxiv.org/abs/2412.19437，`dsv3/`）
- 图 3：主模型和两个 MTP 模块并排。每个模块的输入 token 行和目标 token 行都比前一个右移一格（t1…t4 → t2…t5），模块之间共享的部分用绿色点线标“Shared”。
- 图 7：输入按 1×N_C 分块，权重按 N_C×N_C 分块，每块配一个 scaling factor，用彩色小格表示。分区用青色虚线框。

**1.5 DeepSeek-V3.2 图 2（DSA）**（https://arxiv.org/abs/2512.02556，`dsv32/`）
- 在灰白色的 MLA 图上，新增的 Lightning Indexer 整条路径只用一种绿色。indexer 输出一个小柱状图，送进梯形“Top-k Selector”。图注直接写“绿色部分说明如何选 top-k”。
- 一眼能懂：多了一条旁路，给前文打分、挑出 k 个。
- 需要正文：indexer 为什么便宜。

**1.6 DeepSeek-V4 图 3（CSA）、图 4（HCA）**（https://arxiv.org/abs/2606.19348，`dsv4/`）
- CSA：底部是很多根黄色细竖条（KV token）；往上经过灰色梯形“Token-Level Compressor”变成更少的条，再经过梯形“Top-k Selector”只剩 3 根。左边一支把最近的 token 原样拿来，标“Sliding Window KV Entries”。右边虚线框里是 Lightning Indexer，输出绿色柱状图 Index Scores，指向 Top-k Selector。两支拼接后送进 Shared KV MQA。query 画成绿色层叠小条。
- HCA：同一模板，去掉 indexer 和 top-k，条数更少。
- 视觉做法：只用 3 色（KV 黄、query 绿、算子灰）。压缩画成“条变少 + 梯形”，选择画成“梯形 + 柱状图”。
- 压缩比 m、m′ 的具体值图上没有。

**1.7 RoFormer 图 1**（https://arxiv.org/abs/2104.09864，`roformer/`）
- 上半框：d=2 时，一对 (x1, x2) 在平面上转 mθ1。下半框：6 个 token 的向量，按 θ1…θ_{d/2} 着 4 种色，6 个位置再各用一种色，编码后的结果用渐变叠色表示。
- 上半框一眼能懂。下半框的渐变读不出“转了多少”，这是颜色用多了、意思就丢了的反例。可取的是结构：从整条向量里框出一对，放大成二维旋转。

**1.8 FlashAttention 图 1**（https://arxiv.org/abs/2205.14135，`flash/`）
- 分三栏，讲一个完整的故事。左栏是存储金字塔，写着带宽和容量：SRAM 19 TB/s（20 MB）、HBM 1.5 TB/s（40 GB）、DRAM 12.8 GB/s。中栏：K^T 标 d×N，Q、V 标 N×d，N×N 的 QK^T 只画一个虚线框；橙色小块被拷进 SRAM；红箭头是外循环，蓝箭头是内循环。右栏是 GPT-2 上注意力耗时的堆叠柱，对比 FlashAttention 一根矮柱“Fused Kernel”。
- 颜色含义固定，约 5 色。
- 图里没画 online softmax。
- 可取：没存下来的东西画成虚线框；形状标注直接写在矩阵旁边。

**1.9 Gated DeltaNet 图 1**（https://arxiv.org/abs/2412.06464，`gdn/`）
- H1、H2 两种层堆叠，加一张 Block Design 放大图：q、k 两路是 Linear → Conv → SiLU → L2，v 一路，α、β 各一个 Linear，再加输出门。q、k 两路画成层叠。整套是 TikZ：灰底框、浅色类型盒、梯形 Linear，SiLU 用一个画着曲线的小圆圈图标。
- 缺点：delta rule 本身只是一个写着名字的盒子，状态 S 怎么更新完全没画。论文里也没有其他机制图。

**1.10 Kimi Linear 图 3**（https://arxiv.org/abs/2510.26692，`kimilinear/`）
- 和 GDN 是同一套 TikZ 模板：1× 组是 MLA 层，N× 组是 KDA 层。MoE 放大图里有共享专家和路由专家，加 Router 柱状图。KDA 放大图里 α、β 用沙漏形或梯形表示。
- 图上没写“低秩”，“KDA 的门比 GDN 细”在图上也看不出来。报告正文的说法是：GDN 每个头用一个标量遗忘门，KDA 用逐通道的对角门 Diag(α_t)。

**1.11 Switch Transformer 图 2**（https://arxiv.org/abs/2101.03961，`switch/`）
- 两个真实 token “More”“Parameters”各自经过 Router（蓝色小柱状图），分别被送到 FFN 2 和 FFN 1；选中的专家只是描边加粗，概率 p = 0.65、p = 0.8 写在旁边，虚线把门控值送到 ⊗。token 画成一行 6 个空格子。
- 一眼能懂：每个 token 独立选专家。

**1.12 Mixtral 图 1**（https://arxiv.org/abs/2401.04088，`mixtral/`）
- router 后面接两个被选中的 expert，再 ⊕。其余专家画成一摞半透明、虚线描边的方块。用单一橙色系和等宽字体。8 选 2 这个数只写在图注里。

**1.13 投机解码**（Leviathan https://arxiv.org/abs/2211.17192；Chen https://arxiv.org/abs/2302.01318）
- Leviathan 图 1：每行是一轮迭代。被接受的 token 标绿，被拒绝的标红并划删除线，大模型给的修正标蓝。颜色含义只在图注里，第一次看要先读图注。
- Leviathan 图 5：时间线。紫色块是大模型调用，浅蓝细块是小模型调用，块宽就是耗时，能直接看出总时间变短。
- Chen 图 1 只有折线图，没有机制图。

**1.14 vLLM 图 3、5、6、7 和博客动画**（https://arxiv.org/abs/2309.06180；https://blog.vllm.ai/2023/06/20/vllm.html）
- 图 3：显存画成一排槽位，每格写一个词。请求 A 用黄色系，请求 B 用绿色系。大括号加计数标出浪费，例如“2038 slots never used (internal fragmentation)”，浪费类型用红色斜体。
- 图 5：query “forth”连到三块不连续的 KV 块。
- 图 6：逻辑块 → Block Table → 打散的物理块，箭头上带 ①②③ 步骤编号。
- 博客把图 6 做成 6 帧 GIF，每帧一句“5. Generated 4th token.”，改动的格子变色。
- 这是本次看到最“既通俗又专业”的一组系统图。

**1.15 SGLang 图 3 和 LMSYS 博客**（https://arxiv.org/abs/2312.07104；https://lmsys.org/blog/2024-01-17-sglang/）
- 九个时间点的基数树，每条边旁写真实文本。节点三种状态：绿是新加入，蓝是本次访问，橙色虚线加 × 是被驱逐。图注有十几行，单看一格看不出 LRU 是怎么选中要驱逐的节点的。
- LMSYS 博客先用横向分段图画四种前缀共享场景（蓝是可共享，绿是不可共享，黄是模型输出），再讲树。

### 博客

**2.1 Jay Alammar：Illustrated Transformer / GPT-2**（https://jalammar.github.io/illustrated-transformer/、/illustrated-gpt2/）
- 从“Thinking Machines”两个词开始。x 是一行 4 格，变成 q、k、v 各 3 格，打分写成 q1·k1 = 112；然后升级成矩阵 X × W^Q = Q。多头总结图分 5 步编号。GPT-2 篇里，掩码分数的上三角写 −inf，经过 Softmax (along rows) 得到具体概率。
- 颜色贯穿全文：x 绿、q 紫、k 橙、v 蓝、z 粉。
- 比论文易懂的地方：先画向量再画矩阵；用真实词和真实数；步骤编号。
- 不足：格子数随手定（W^Q 画成 4×3），也没有标注；颜色饱和度高。

**2.2 Lilian Weng：Transformer Family v2、Inference Optimization**
- 大部分图是论文原图，注明了来源，按主题排在一起，方便横向比较。
- 她自己画的两张：Q 与 K^T 同置换图（几列标 ×，弯箭头表示交换，边上标 L、d）；量化粒度图（权重画成立方体 {W}，三条边标 d、d/h、h，用绿色阴影表示共用一个缩放因子的范围，per-tensor、per-head、per-channel……一排 6 个）。这是“同模板只改高亮区域”的好例子。
- 收录的稀疏注意力连接矩阵（Child et al.）：深蓝是自己，浅蓝是能看到，灰是看不到。

**2.3 Sebastian Raschka：Big LLM Architecture Comparison**（https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison）
- 一个固定的“模型模板”在几十张图里重复出现，每张只把要讲的部件换成强调色，真实数字写在部件旁边（671B、只有 37B 激活、256 个专家、7,168、61×）。
- MHA/GQA 图：字母写在框里，底下写 Head 1…4。
- SWA 图：5×5 的 0/1 矩阵，行列是真实单词，红色区域标“Not attended”。
- Pre-Norm / Post-Norm / OLMo 2 三联图：只把 Norm 盒子高亮。
- 二次方成本图：用双向箭头标 n、d。
- 不足：手写体注释、水印、截图拼接、对齐不严。

**2.4 杨松琳：DeltaNet Explained 三篇**（https://sustcsonglin.github.io/blog/2024/deltanet-1/ 等）
- 分块并行图：状态 S 画成 3×3 的圆点方阵，向量是一行 3 个圆点的淡紫条，虚竖线分块。块内不需要存的中间状态画成浅灰。块内注意力画成一个小的下三角红色热力图。图上方公式的每一项，用和对应连线同色的底框框起来。
- 这是本次唯一画出状态矩阵本身的来源。
- delta rule 的单步更新没画图，用射箭的比喻和公式讲。

**2.5 Hugging Face（Christopher Fleetwood）位置编码博客**（https://huggingface.co/blog/designing-positional-encoding）
- 图都是 mp4 动画，黑底。抽帧看到：每个向量画成一列 4 格，每格里一根小箭头，箭头角度就是这一对被转过的角度，不同 token、不同格的箭头角度都不同。
- 比 RoFormer 的渐变清楚得多。正文从整数编码一路推到 RoPE。

**2.6 Maarten Grootendorst：MoE / Quantization / Mamba 图解**
- Substack 上的图没有图注，下面是看图本身得出的。
- MoE：Router 下画柱状图，柱最高的专家实色粗描边，其余半透明；一句话穿过 12 层，每层三个专家里选中的是紫色，折线把各层串起来；另有 First / Second / Third pass 三栏分镜。
- 量化 absmax 图：上方一行 7 个真实数，最大绝对值 10.8 标 α；两条数轴，FP32 [−10.8, 10.8] 用点线映射到 INT8 [−127, 127]；底下一行映射后的整数；公式里的 s、α、x 和图同色。
- 不足：插画感重，信息密度低。

**2.7 Distill / Chris Olah**
- Distill（Augmented RNNs）的正文图是 JS 交互，只看到一张预览 SVG：两种灰色加一种紫色，注意力权重用线的粗细和深浅表示。
- Olah 的 LSTM 文章：先给一张记号图例（层、逐点运算、传递、拼接、复制），再用同一张图逐个讲门，当前路径加粗，其余淡成浅绿，旁边配公式。

**2.8 3Blue1Brown：Attention 图文课**（https://www.3blue1brown.com/lessons/attention）
- 黑底表格，列是 8 个词 → E → Q，行是同样的词 → K。格子先显示原始分数，下一张变成 softmax 后的值（creature 那一列里 fluffy 0.42、blue 0.58）。
- 用真实维度（12,288 → 128），每个量旁边配一句自然语言的意思（“Any adjectives before position 4?”）。
- 黑底，不适合嵌进浅色正文页。

## 2. 共同规律

1. **一张图只有一个主角。** 其余部分退成灰色或半透明，但不删掉。（Olah、Grootendorst、DeepSeek-V3.2、Raschka、3B1B）
2. **同一族机制用同一个模板，只改差异处。**（GQA、DeepSeek-V2 图 3、DeepSeek-V4 CSA/HCA、Raschka、Weng 量化粒度图、GDN/Kimi/杨松琳）
3. **状态用纹理或固定颜色表示，图例画在图里。** 缓存画斜线阴影；新增、命中、驱逐三色，驱逐加虚线 ×；接受、拒绝、修正分别是绿、红删除线、蓝。（DeepSeek-V2、SGLang、Olah；Leviathan 是反例，图例只在图注里）
4. **向量画成带格子或圆点的圆角条，矩阵画成方阵。** 中间用 … 表示省略；多头、多专家画 2～3 层叠影，写 h 或 ×N。（DeepSeek-V2、Transformer、Mixtral、杨松琳、Alammar）
5. **形状标注写在张量旁边**（Q: N×d，或用双向箭头）。示意格数不能冒充真实维度。（FlashAttention、Raschka、Weng；Alammar 是反例）
6. **改变长度或维度的算子画成梯形。** 压缩画成“很多根条 → 梯形 → 更少的条”。（DeepSeek-V4、V3.2、GDN、Kimi）
7. **选择画成小柱状图加上被选中项的强调。** 没选中的褪色但保留；门控值用虚线回到 ⊗。（Switch、DeepSeek-V2、Kimi、V3.2、V4、Grootendorst）
8. **正文大图用真实单词、分数、维度、参数量。**（Alammar、vLLM、SGLang、3B1B、Grootendorst、Raschka、FlashAttention）
9. **内存画成一排槽位，每格写它装的 token。** 浪费和空闲用大括号加计数标出。（vLLM、LMSYS）
10. **没算、没存的东西用虚线框或很淡的颜色占位。**（FlashAttention、杨松琳、Raschka SWA、Alammar −inf、vLLM）
11. **放大细节用“虚线框 + 引导线”。** 重复的层放在浅灰底框里，写 ×N。（Transformer、DeepSeek-V2、Switch、GDN/Kimi、Raschka、Grootendorst）
12. **盒子按类型着色，3～5 种浅色。** 数据流连线保持黑或深灰。同一个量全站同一种颜色，公式也用这个颜色。（Transformer、GDN、Alammar、Grootendorst、杨松琳、Distill；RoFormer 是反例）
13. **过程画成编号分镜，每格只改一处并高亮改动。** 或者每行画一轮。（SGLang、vLLM GIF、Grootendorst、Leviathan、Alammar）
14. **两种连线：数据流用实心小箭头，“共用”“对应”用细虚线或点线，不带箭头。** 我看过的来源全部用实心三角箭头，没有看到不填充的折线箭头。（GQA、DeepSeek-V2 图 3；其余各图）
15. **标注贴着元素写，用短引线或大括号。** 论文把结论放在图注里，博客直接写在图上。（vLLM、Grootendorst、Raschka、Switch）

## 3. 论文图 vs 博客图

- **专业感来自论文**：结构准确完整，能对着代码看；同一系列用同一套视觉语法；数学斜体加上下标、形状标注、纹理配图例；克制（DeepSeek-V2 图 3 只用一种颜色加一种纹理）；线宽统一，箭头小而实心。
- **易懂来自博客**：先简后繁（Alammar、Olah、Raschka、Grootendorst、Fleetwood 都这样）；用具体的词和数；一图一主角；结论写在图上；颜色贯穿全文，并且和公式同色。
- **论文图晦涩在哪**：细节全塞进一张图，没有主次；图例只在图注里；机制本身常常只是一个写着名字的盒子；颜色太多反而丢了意思。
- **博客图业余在哪**：手写体、水印、截图拼接；示意格数不加说明；插画感重；黑底。
- **怎么兼顾**：骨架用论文的（固定模板、类型色、斜体变量、形状标注、实心小箭头、图例画在图里），讲法用博客的（一个主角、真实数字、一句正式字体的短结论、同族对比、编号分镜）。缩略图（240×150，在卡片里约缩一半显示）只留骨架和 1～3 个标签；正文大图在同一骨架上加数字和分镜，读者点进零件页后能认出缩略图里的形状。

## 4. 对本站逐个零件的建议

“现在”指 `dist/` 首页缩略图的样子。

- **首页结构总图**：参考 Transformer 图 1 和 Raschka 的模型模板。保留现在的紫色残差主干，重复的层用灰底框加 ×N。切换模型时只把变了的部件换强调色，旁边写这个模型的数字。
- **MHA / MQA / GQA**：参考 GQA 图 2 和 DeepSeek-V2 图 3。K、V 行画斜线表示被缓存，共用关系用无箭头的虚线，补上行名和“缓存 8 / 1 / 2 对”这样的计数。现在的结构是对的，缺“缓存”这一维。
- **MLA**：参考 DeepSeek-V2 图 3 第四栏和 Raschka 的 MLA 图。并进同一个模板：只有一根带斜线的 c^KV（DeepSeek-V2 里是 512 维）被缓存，再展开成各头的 K、V；另加一小根带斜线的 k^R，标“带 RoPE”。现在的沙漏形和 MHA/GQA 不是同一个模板，读者没法直接比。
- **RoPE**：参考 Fleetwood 动画和 RoFormer 图 1 上半。向量画成一列格子，每格一根小箭头，各格转的角度不同；画两个位置 m、n，标出两者的角度差只和 m − n 有关。正文大图放一个二维平面，放大其中一对的旋转。
- **SWA**：参考 Raschka 的 SWA 图和 Child et al. 的连接矩阵。在因果矩阵上标出行、列的含义，高亮一行，用括号标窗口宽 w；窗口外的格子画淡色，标“不看”。
- **DSA**：参考 V3.2 图 2。和 SWA 同一张矩阵，一行里只亮 k 个分散的格子，旁边一个小柱状图（indexer 打分）指向这一行。
- **CSA**：参考 V4 图 3。很多根条 → 梯形压缩器（标 1/m）→ 梯形 top-k；左边一支近处原样；两支拼接。现在的压缩块用了 K 橙，但压缩块里既有 K 也有 V，按本站的色规应改用中性色。
- **HCA**：参考 V4 图 4。和 CSA 同一个模板，不画 top-k，压缩后的条更少。
- **Gated DeltaNet**：参考杨松琳的状态方阵和 GDN 图 1。S 画成固定大小的方阵（d_k × d_v，和序列长度无关）；一步更新是：整块乘一个标量 α 均匀变淡，抹掉 k 方向上的旧记忆，写入新的 k vᵀ；q 从 S_t 读出 o。正文加一张“KV cache 随长度变长 vs 状态大小不变”的对比。
- **KDA**：和 GDN 用同一个模板，唯一的差别画在门上：KDA 是一列逐行深浅不同的 Diag(α)，方阵各行淡得不一样。这一点 Kimi 的图里没有，依据是报告正文。现在的 KDA 缩略图方向是对的；GDN 那张要明确画成“一个标量、整块均匀变淡”，两张并排时差别才看得出来。
- **MoE**：参考 Switch 图 2、DeepSeek-V2 图 2、Grootendorst。一排专家方块，中间用省略号，共享专家单独一组；Router 下画柱状图，top-k 实色，其余褪色；虚线把门控值送到 ⊗。正文写真实数字，例如 DeepSeek-V3 是 256 个路由专家选 8 个，加 1 个共享专家。
- **SwiGLU**：参考 Raschka 的 SwiGLU 模块图。用长条的宽度表现 d → d_ff → d，先变宽再变窄。
- **RMSNorm（残差与归一化）**：参考 Raschka 的 Pre/Post/OLMo 2 三联图。同一个层模板，只把 Norm 的位置高亮。
- **FlashAttention**：参考 FlashAttention 图 1。Q、K^T、V 画成带形状标注的长条；N×N 矩阵画成虚线框，标“不写回显存”；写两层存储的带宽（HBM 1.5 TB/s，SRAM 19 TB/s）。
- **KV cache**：参考 vLLM 图 3。一排槽位，每格写一个词，每生成一个词在末尾多一格。
- **PagedAttention**：参考 vLLM 图 6、7 和博客 GIF。逻辑块 → 块表 → 打散的物理块，箭头带编号。现在只有一片深浅不一的灰格，看不出“逻辑上连续、物理上不连续”。
- **RadixAttention**：参考 SGLang 图 3 和 LMSYS 博客。现在的树已经很接近，缺三种状态（命中、新加入、驱逐 ×）。
- **投机解码**：参考 Leviathan 图 1、图 5。在第一个被拒绝的 token 后面画出大模型给的修正 token，现在的 ✓✓✓✗ 没有画它。正文加一条时间线，对比大模型调用次数。
- **MTP**：参考 DeepSeek-V3 图 3。输入行和目标行逐模块右移一格，共享部分用点线标出。
- **量化**：参考 Grootendorst 的 absmax 图、Weng 的粒度图、DeepSeek-V3 图 7。缩略图画两条数轴的映射；正文用真实的数演示映射，再用“同一形状 + 阴影范围”讲 per-tensor / per-channel / per-block（DeepSeek-V3 是每 128 个元素共用一个缩放因子）。
- **注意力（基础）**：参考 Alammar 的打分图和 3B1B 的表格。一个 q 对一排 k 打出具体分数，softmax 后变成权重，再对 v 加权求和。
- 以下零件没找到专门的参考图，没给建议：分词、Embedding、ViT、YaRN、NoPE、√d 缩放、QK-Norm、采样、连续批处理、专家并行、HiCache。

## 5. 没查到的

- WebSearch 不能用，所有来源都是按已知网址直接打开的。
- Gated DeltaNet 论文里没有画 delta rule 更新本身的图；Chen et al. 只有折线图。
- Distill 的正文图是 JS 交互，只看到预览图；3B1B 只看了注意力一课的 4 张图；Hugging Face 博客只抽看了 RoPE 动画的两帧。
- Grootendorst 每篇约 60 张图，只看了约 15 张，而且没有图注。
- 杨松琳的 delta-chunk、projection、hybrid 三张图下载了但没细看。
- DeepSeek-V4 的图 6（KV cache 布局）、Raschka 文中 NoPE、Gemma 3、Kimi Linear 的几张标注图都没看；没查 Lilian Weng 是否有投机解码或 MoE 的专文。
- 线宽和字号都是目测，没有逐像素测量。