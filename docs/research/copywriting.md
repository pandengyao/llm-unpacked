# 专业博客的标题和开头怎么写：文案调研

> 2026-11-25。看了 17 个来源的首页标题和文章开头，给本站首页和零件卡片写候选文案。字号在 1440×900 下测得。


方法：用 curl 抓了 17 个站点、20 多个页面，用脚本抽出标题和开头几段原文。字号用无头 Chrome 在 1440×900 下读计算后的 `font-size`。英文引文都是原文，括号里是中文意思。

本站现状（同样方法测得）：首页 h1 是 44px、字重 700，两行共 19 个汉字。导语是 17.6px 宋体。

## 一、各来源记录

**1. Jay Alammar**（https://jalammar.github.io/illustrated-transformer/ ）
- 站点副标题："Visualizing machine learning one concept at a time."（一次把一个机器学习概念画清楚。）文章标题都是"The Illustrated + 对象名"。
- 第一段的结尾是 "So let's try to break the model apart and look at how it functions."（我们把它拆开，看它怎么运转。）
- 讲自注意力时用了一个具体句子："The animal didn't cross the street because it was too tired"，并问 "What does "it" in this sentence refer to?"
- GPT-2 那篇拿手机输入法作对照："SwiftKey, takes up 78MBs … The smallest variant of the trained GPT-2, takes up 500MBs"。
- 让人读下去的是：短标题、"拆开看"的承诺、一个人一读就懂但机器难处理的句子、拿读者手机里的东西作对照。
- 字号：h1 30px，正文 16px。

**2. Lilian Weng**（https://lilianweng.github.io/posts/2018-06-24-attention/ ）
- 首页只有一句："Hi, this is Lilian. I'm documenting my learning notes in this blog since 2017."
- 文章标题是 "Attention? Attention!"。第一段用一张柴犬照片举例：人盯着"pointy ear"（尖耳朵）看，周围的雪地和毛衣只是低分辨率背景。
- 第一个小节标题是 "What's Wrong with Seq2Seq Model?"，小节末尾点出毛病："Often it has forgotten the first part once it completes processing the whole input."（读完就忘了开头。）
- 标题下显示阅读时长。本站不学这一点。
- 字号：h1 36px，正文 16px。

**3. Sebastian Raschka**
- Gallery 页（https://sebastianraschka.com/llm-architecture-gallery/ ）导语："Compare architecture diagrams, implementation links, release dates, attention mechanisms … without digging through individual posts."，旁边放一个大数字 "132 models"。
- 文章（https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison ）第一段："It has been seven years since the original GPT architecture was developed. … one might be surprised at how structurally similar these models still are."
- 第二段列出具体变化："absolute to rotational (RoPE), Multi-Head Attention has largely given way to Grouped-Query Attention, … SwiGLU has replaced … GELU"。接着问："have we truly seen groundbreaking changes, or are we simply polishing the same architectural foundations?"
- 让人读下去的是：一个反常识的观察，紧接着是具体清单和读者自己也会问的问题。
- 字号：Gallery h1 40px、字重 400；文章 h1 38px，正文 19px。

**4. Bartosz Ciechanowski**（https://ciechanow.ski/moon/ 、/gears/ 、/mechanical-watch/ ）
- 标题只是名词（Moon、Gears、Mechanical Watch）。
- Moon 一篇第三段就让读者动手："You can drag it around to change your point of view, and you can also use the slider to control the date and time"。
- Gears 一篇的承诺是 "the shape of their teeth is way more sophisticated than it may initially seem"。
- 字号：h1 38.4px、字重 600，正文 19.2px。

**5. Sam Rose**（https://samwho.dev/ 、/hashing/ 、https://ngrok.com/blog/prompt-caching 、/quantization ）
- 首页："I write visual, interactive essays about software. Each post takes anywhere from one to three months … starting from the simplest example and working up."
- 文章标题 "Prompt caching: 10x cheaper LLM tokens, but how?"。第一段写的是账单上的数字："cached input tokens are 10x cheaper"。后面先排除一个错误猜想："It's not a case of saving the response and re-using it"。
- Quantization 一篇第一段："Qwen-3-Coder-Next is an 80 billion parameter model 159.4GB in size … at least 2TB of RAM. The last time I saw that much RAM in one machine was never." 第二段："4x smaller and 2x faster … losing only 5-10% accuracy."
- 字号：自己站上的文章 h1 48px；ngrok 模板 h1 60px。

**6. Red Blob Games**（https://www.redblobgames.com/pathfinding/a-star/introduction.html ）
- 首页："I make interactive visual explanations of math and algorithms, using motivating examples from computer games"。
- A* 一篇的第一句就是动作："Move the blob (start point) and cross (end point) to see the shortest path found by the A* Algorithm"。接着用三行对比同类算法（BFS、Dijkstra、A*）。
- 六边形网格一篇："I've been collecting hex grid resources for 35 years."
- 字号：h1 40px，正文 20px。

**7. Distill**（https://distill.pub/2017/momentum/ ）
- 首页每篇只有标题加一句话。About 页是口号："Machine Learning Research Should Be Clear, Dynamic and Vivid."（这是反例。）
- Momentum 一篇先讲常见说法："gradient descent is a man walking down a hill … Momentum is a heavy ball"。然后说："This standard story isn't wrong, but it fails to explain many important behaviors of momentum." 可调的交互图放在标题区。
- 字号：Momentum h1 56px、字重 400 衬线体；GNN 一篇 h1 50px。

**8. 3Blue1Brown**（https://www.3blue1brown.com/lessons/attention ）
- 首页没有标语，首屏是最新一期："How to compress text to 1 bit per character"。
- 讲注意力的动机时用了三句话："American shrew mole." "One mole of carbon dioxide." "Take a biopsy of the mole." 还承认 "Many people find the attention mechanism confusing"。
- 标题里带 "Chapter 6"，是课程编号，本站不用。
- 字号：h1 31.5px、字重 350，副标题 18.9px。

**9. Karpathy 博客**（https://karpathy.github.io/ ）
- 首页摘要："It takes 200 lines of pure, dependency-free Python to train and inference GPT. I cannot make this any shorter."
- RNN 一篇从作者自己的惊讶写起，并问 "how is that even possible?"。
- Recipe 一篇点出一个落差："the large gap between "here is how a convolutional layer works" and "our convnet achieves state of the art results"."
- 字号：h1 36px、字重 300，正文 16px。

**10. nanoGPT / llm.c 的 README**
- nanoGPT："The simplest, fastest repository for training/finetuning medium-sized GPTs."，后面跟着数字："8XA100 40GB node in about 4 days"，"~300-line"。
- llm.c："LLMs in simple, pure C/CUDA with no need for 245MB of PyTorch or 107MB of cPython."，还有 "faster than PyTorch Nightly (by about 7%)"。每个形容词后面都跟着一个数字。

**11. 苏剑林**（https://kexue.fm/archives/10091 、/8265 、/8823 ）
- 标题："缓存与效果的极限拉扯：从MHA、MQA、GQA到MLA"。第一段从价格写起："1块钱100万token的价格，普遍比现有的各种竞品API便宜了两个数量级"，还引了网友的调侃"哪怕它输出乱码，我也会认为这个乱码是一种艺术"。
- RoPE 一篇先立一个看似矛盾的目标："通过绝对位置编码的方式实现相对位置编码"。
- 字号：标题 15px 粗体，正文 14px（老博客模板）。

**12. 杨松琳**（https://sustcsonglin.github.io/blog/2024/deltanet-1/ ）
- 开头偏学术，直接进公式。最有力的是 "No Free Lunch" 一节："in a d-dimensional space, you can only have at most d orthogonal vectors"。还引了一句话："The enemy of memory is not time; it's other memories."
- 字号：h1 50px，正文 17px、字重 300。

**13. Hugging Face 博客**
- KV cache 一篇的 TL;DR 给出结果："This gave us a 38% speedup in generation."
- MoE 一篇的 TL;DR 把好处和代价并排列出（"pretrained much faster" / "Require high VRAM"）。
- Ultra-Scale Playbook 指出缺口："Yes, you can download the latest Llama … But the most challenging part … remains shrouded in complexity"。页面上写着 "Reading time: 2-4 days"，本站不学。
- 字号：h1 48 到 50px。

**14. Transformer Explainer**（https://poloclub.github.io/transformer-explainer/ ）
- 首屏是可以输入文字、调温度的 GPT-2 交互图。文字区第一句是百科腔，用了 "fundamentally changed" 这种夸大说法。
- 可学的是 README 里的承诺："runs a live GPT-2 model right in your browser … experiment with your own text"。
- 字号：h1 37.4px、字重 300。

**15. Brendan Bycroft**（https://bbycroft.net/llm ，导览文字取自源码 `Walkthrough00_Intro.tsx`）
- "Here we'll explore the model nano-gpt, with a mere 85,000 parameters. Its goal is a simple one: take a sequence of six letters … and sort them in alphabetical order, i.e. to "ABBBCC"."

**16. Seeing Theory**（https://seeing-theory.brown.edu/ ）
- 副标题："A visual introduction to probability and statistics."。第一章文字是教科书写法，但紧跟着两个按钮 "Flip the Coin" / "Flip 100 times"。有章节编号。
- 字号：h1 40px、字重 400。

**17. Setosa**（https://setosa.io/ev/ ）
- 每篇配一句双关副标题，比如 "Where do betas come from?"、"Axis of easy."。双关翻成中文就没了。
- Markov 一篇用婴儿的"playing, eating, sleeping, crying"四种状态举例。
- 字号：h1 96 到 110px，只用在两三个英文单词的标题上。

## 二、字号观察

- 标题长的站点，都把 h1 压在 30 到 38px，或者把字重降到 300 到 400（3B1B、Karpathy、Transformer Explainer）。用 48px 以上的，标题只有两三个英文词，或者用细字重。
- 本站是 44px、字重 700、两行中文。中文笔画密，同字号的粗体中文看起来比英文更重。"字号有点大"是字号、字重、行数三样叠在一起的感觉。
- 建议改为 32 到 36px、字重 600、一行放下。这条是从对照表推出来的，还没在本站上实际试过。

## 三、共同规律

**让人有感觉的写法：**
1. 给一个读者能感到的数字：10x、159.4GB、1 块钱 100 万 token、200 行、85,000 个参数。
2. 先复述常见说法，再说它哪里不够（Distill、Sam Rose、Raschka）。
3. 给一个具体的输入或画面：it 指谁、三个 mole、柴犬的耳朵、CBABBC。
4. 第一屏就让读者动手（Red Blob、Ciechanowski、Seeing Theory）。
5. 标题用对象名，或者对象名加一个问题（"Gears"，"…10x cheaper LLM tokens, but how?"）。
6. 说清这里替读者省了什么事（"without digging through individual posts"）。
7. 作者讲自己具体怎么做（一篇做一到三个月；收集资料 35 年）。

**"读了没感觉"的原因：**
1. 主语太大。"每个设计"在读者脑子里不对应任何具体的东西。
2. 像口号。"都是为了解决一个问题"是一条观点，放到任何工程领域都成立，所以没有信息量。
3. 全称判断没法检验，读者不会反对，也不会被触动。
4. 夸大的修饰（"fundamentally changed"、"a symphony of computing power"），读者会直接跳过。
5. 视觉太重：两行、粗体、44px，读起来像宣言，和平实的定位不符。

**卡片问题：** 好问题里有具体的模型或数字，或者有读者自己的误解。"X 怎么做到 Y，又不怎么掉"是在复述论文卖点。"几十分之一""好几倍""大多"这类模糊量词，应该换成真数字。

## 四、候选文案

### 首页标题

| # | 标题 | 汉字数 | 借鉴 |
|---|---|---|---|
| 1 | 大模型为什么长成现在这样 | 12 | Raschka 第一段的提问 |
| 2 | 从 GPT-2 到 DeepSeek-V3，大模型换掉了哪些零件 | 12（另有模型名） | Raschka 副标题 "From DeepSeek V3 to GLM-5" |
| 3 | 大模型里的设计，一页讲一个 | 12 | Alammar "one concept at a time" |
| 4 | 拆开大模型，一个零件一个零件地看 | 15 | Alammar "break the model apart" |
| 5 | 大模型零件图鉴 | 7 | Raschka Gallery、Ciechanowski 的名词标题；可以配一个数字，如"33 个零件，9 个模型" |
| 6 | 每个零件解决什么问题，去掉会怎样 | 15 | Lilian Weng "What's Wrong with…"、本站验收标准 |
| 7 | 改一个参数，看大模型里哪里跟着变 | 15 | Red Blob "Move the blob…"、Ciechanowski 的滑块 |
| 8 | 先看最直接的做法卡在哪，再看现在的做法 | 18 | Distill "standard story isn't wrong, but"、Sam Rose "bottom-up" |

我的排序是 1、5、4、2。6、7、8 更适合放进导语，不适合当标题。

### 导语

**A（数字开头，105 个汉字）**
> DeepSeek-V3 读完 128K 长的上下文，要在显存里留下约 8.6 GiB 的缓存；换成标准的多头注意力，大约要 488 GiB。这四百多 GiB，是一个叫 MLA 的设计省下来的。这里每页讲一个这样的设计：最直接的做法卡在哪里，现在的做法改了什么，代价是什么。关键处有能拖动的图，改一个参数，就能看到结果怎么变。

- 借鉴 Sam Rose 量化一篇的开头，以及苏剑林从价格切入的写法。
- 数字来源：DeepSeek-V3 的 config.json（61 层，`kv_lora_rank` 512 加 `qk_rope_head_dim` 64，每 token 每层存 576 个数，bf16）。和 `models.ts` 里写的 68.6 KiB/token 一致。
- 488 GiB 是假设的对照组：同样 61 层、128 个头、每头 128 维的 MHA。它不是一个真实存在的模型，正文必须说明。

**B（变化清单，79 个汉字）**
> 从 GPT-2 到 DeepSeek、Qwen、Kimi，大模型的骨架没怎么变，变的是里面的零件：位置编码换成了 RoPE，注意力有了分组、压缩、线性几种省显存的写法。这里一页讲一个零件，先看它要解决的麻烦，再看它怎么解决，又付出了什么代价。

- 借鉴 Raschka 的第一、二段。和下方的模型结构图直接呼应。

**C（先摆误解，95 个汉字）**
> 常有人以为 FlashAttention 快，是因为少算了东西。其实训练时它还多算了一些，省下的是读写显存的时间。这里每页讲一个大模型里的设计，先摆出常见的说法，再用能拖动的图看它哪里说对了、哪里没说到，最后讲清这个设计为什么是现在的样子。

- 借鉴 Distill Momentum 的开头。
- 依据是 FlashAttention 论文（arXiv 2205.14135）图 2：66.6 到 75.2 GFLOPs，40.3 到 4.4 GB HBM 读写，41.7 到 7.3 ms。论文原话是 "higher FLOP count … much fewer HBM accesses"。

导语的字数只算汉字，英文和数字另计。

### 零件卡片问题

**MLA**：原句是"MLA 怎么把 KV cache 压到 MHA 的几十分之一，效果又不怎么掉？" 问题在于一句问了两件事，"几十分之一""不怎么掉"是模糊量，整句在复述论文卖点。
- DeepSeek-V3 每层只给每个 token 存 576 个数，128 个头的 K、V 从哪里来？（读者会想到 K、V 是现算的，正好引出矩阵吸收。）
- 同样读 128K 上下文，MHA 要存约 488 GiB，MLA 只要 8.6 GiB。它存的是什么？（MHA 一侧是假设的对照组。）

**GQA**：原句是"为什么现在的模型大多把头分成几组，组内共用 K、V？" 句中有三个模糊词，而且答案已经写在问题里了。
- Qwen3-235B 的 64 个 query 头只配 4 组 K、V，每 16 个头共用一组。共用会丢掉什么？（数字来自 config.json。）
- 32K 的对话，每个头都配 K、V 要 94 GiB，Qwen3-235B 只要 5.9 GiB。分几组最合适？（94 层 × 4 组 × 128 维 × K、V 两份 × 2 字节，约 5.88 GiB。这个问题对应页面上的 KV 头数滑块。）

**RoPE**：原句是"为什么用旋转来表示位置？" 问题在于读者还不知道位置编码要满足什么要求，就被问"为什么是旋转"。
- 整句话往后挪 100 个位置，RoPE 下的注意力分数一个都不变。位置信息去哪了？（不计数值误差时成立。）
- 位置对注意力分数的影响，应该只看两个词隔多远。怎么编码位置才能做到？（先立要求，和苏剑林的写法一致。）

**Gated DeltaNet**：原句是"不存 KV cache，只用一个固定大小的矩阵记住上下文，行吗？" 方向是对的，但矩阵没有尺寸，"行吗"又太宽。
- 128×128 的表最多存 128 条互不干扰的键值。写第 129 条时，Gated DeltaNet 先擦掉什么？（依据杨松琳讲的"d 维最多 d 个正交向量"；128 是 Qwen3-Next 的 `linear_key_head_dim`。）
- Qwen3-Next 每 4 层有 3 层不存 KV cache，只留一块固定大小的记忆。读到第 10 万个 token，开头还记得吗？（依据 `full_attention_interval` 4。）

**FlashAttention**：原句是"计算量一点没少，为什么快了好几倍？" 方向很好，但"一点没少"不准确：训练时因为要重算，FLOPs 反而多了约 13%。"好几倍"也是模糊量。
- 论文里的一组测试：FlashAttention 多算了 13%，用时却从 41.7 ms 降到 7.3 ms。时间省在哪？（测试条件是 GPT-2 medium、序列长 1024、A100，前向加反向。）
- 注意力要算一张 N×N 的分数表。FlashAttention 从不把整张表写进显存，softmax 怎么还算得对？

**投机解码**：原句是"小模型先猜、大模型验证，为什么输出分布和大模型单独生成完全一样？" 句子太长，"输出分布"很抽象，也没有用上 PLAN.md 里记录的两个读者原话。
- 开了投机解码，温度 0.8 还算数吗？小模型猜错的词会不会混进输出？
- 大模型只跑一次前向，怎么一次检查完小模型猜的 5 个词？（5 是示意数字，要和交互里的草稿长度一致。）

## 五、没查到的或需要说明的

- Distill、3Blue1Brown、Hugging Face 博客和苏剑林的首页都没有站点导语。苏剑林首页的描述只有"渴望成为一个小飞侠"。
- Bycroft 的页面用 WebGL 渲染，导览文字是从 GitHub 源码读的，没有和页面上实际显示的内容核对。
- Transformer Explainer 的静态 HTML 和渲染后的第一句不一样，渲染版只拿到前约 90 个字符。
- 杨松琳只找到英文博客，知乎没查。
- 字号建议没有在本站上实际试过，需要在 1280 和 1440 宽、浅色和深色下截图确认。
- 488 GiB 是假设的对照组。DeepSeek-V2 论文表 1 只说 MLA 的缓存 "equal to GQA with only 2.25 groups"，没有给出 V3 对应的 MHA 数字。

---

