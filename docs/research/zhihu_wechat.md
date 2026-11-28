# 知乎与微信公众号上的 LLM 原理内容调研

调研日期：2026-11-24。范围只限知乎和微信公众号，B 站、英文作品、中文博客、GitHub 教程和苏剑林科学空间由其他调研覆盖，这里只在它们出现在知乎或公众号上时提及。

## 0. 方法

- 数据来源只有百度搜索（`site:zhihu.com` / `site:mp.weixin.qq.com`）。一共约 150 次查询，知乎和公众号大致各占一半，另有约 20 次补充查询用来查面试题合集和核实作者。主题清单里的每个主题在两个平台各搜一次，结果饱和的再翻第 2 页，零结果的换短关键词重搜。全程没有遇到“百度安全验证”拦截。
- 必应（web.py）不认 `site:` 语法，返回的是百科和字典页，没有用上。
- 有记录的 126 组查询去重后，得到知乎结果 714 条（专栏文章 571、问答 121、想法 5、其他 17），公众号结果 424 条。
- 每个主题的“相关条数”是指该主题查询结果里，标题或摘要命中主题关键词的去重条数。每个查询最多看 2 页（20 条），所以 15～19 条表示前两页几乎全部相关，实际数量更多，应当看作下限。
- “困惑信号”是指标题里出现“为什么、到底、终于、搞懂、看懂、说人话、通俗、直观、本质、理解、为何、彻底”等词。“面试高频”是指在搜索结果标题或摘要里出现过“面试、面经、八股、必考、高频、一面/三面”等字样，并且该问题被写进了面试题合集。
- 公众号结果里有 159 条的“来源”只显示“微信公众平台”。链接里同一个 `__biz` 参数代表同一个公众号，我用已知名称的条目反推了这些条目的公众号名（例如 `MzI4MDYzNzg4Mw==` 是“机器学习算法与自然语言处理”，`MzI1MjQ2OTQ3Ng==` 是“数据派THU”，`MzU0MDQ1NjAzNg==` 是“机器学习算法那些事”）。

## 1. 读者困惑清单

按困惑程度排序。排序依据依次是：困惑信号标题占相关条数的比例，同一个知乎问题是否跨年份被反复回答，是否面试高频，最后才看总条数。条数受百度排序和查询深度影响，只能用来比较量级。

| 排名 | 困惑 | 知乎相关条数（困惑信号标题数） | 知乎问题数及搜到的回答数 | 公众号相关条数 | 面试高频 | 代表链接 |
|---|---|---|---|---|---|---|
| 1 | KV cache 为什么只缓存 K、V，不缓存 Q | 18（16） | 1 个问题，前 20 条里有 11 条是它的不同回答，回答日期 2024-09 到 2026-08 | 7（标题命中 3） | 是：标题直接写“大模型面试题”；AI Infra 面试问答把它列为题目 | [知乎问题 653658936](https://www.zhihu.com/question/653658936)；[大模型面试题：为什么只有KV cache而没有Q cache呢？](https://zhuanlan.zhihu.com/p/22777356945)；[动图看懂什么是KV Cache](https://zhuanlan.zhihu.com/p/19489285169) |
| 2 | attention 为什么要除以 √d | 16（12） | 2 个问题；“transformer中的attention为什么scaled?”搜到 3 条回答，2023 到 2025 年 | 3（2） | 是：标题有“经典面试题”“频次★★★”，八股合集把它排在第 2 题 | [知乎问题 339723385](https://www.zhihu.com/question/339723385)；[大模型算法工程师经典面试题：为什么在softmax之前要对attention进行scaled](https://zhuanlan.zhihu.com/p/717645476)；[公众号转载：transformer中的attention为什么scaled?（机器学习算法与自然语言处理，2020）](https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247514105&idx=3&sn=2e6a0993b92bf7f8c7a10fb0193ae786) |
| 3 | Q 和 K 为什么不能用同一个矩阵 | 14（11） | 2 个问题：319339652（2020 年提出，搜到 6 条回答，2020 到 2025 年）；1934742507746464833（2025 年提出，“长得几乎一模一样,为什么还要分开?”，回答到 2026-10） | 4（1） | 是：《算法面经系列：TransFormer高频问题》《Transformer面试题知识点》都收录 | [知乎问题 319339652](https://www.zhihu.com/question/319339652)；[知乎问题 1934742507746464833](https://www.zhihu.com/question/1934742507746464833)；[transformer面试题的简单回答（机器学习算法与自然语言处理）](https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247532097&idx=3&sn=ced9900155701446e3c56bf4b9fc4af0) |
| 4 | 为什么要分 Q、K、V，QKV 到底是什么 | 17（12） | 6 个问题，最早是 2018 年的“如何理解attention中的Q,K,V?”，回答一直到 2026 年 | 10（3） | 部分：面试合集里常和第 3 条合并出题 | [知乎问题 298810062](https://www.zhihu.com/question/298810062)；[Q、K、V，为什么是你们三](https://zhuanlan.zhihu.com/p/2041180100511717176)；[公众号转载：如何理解attention中的Q,K,V?（机器学习算法那些事）](https://mp.weixin.qq.com/s?__biz=MzU0MDQ1NjAzNg==&mid=2247586699&idx=1&sn=4486d27e16fd224700d1496dc3c22fec) |
| 5 | 为什么现在的大模型都是 decoder-only | 17（14） | 2 个问题；588325646 搜到 4 条回答，2023 到 2025 年；另有文章专门“解疑答惑苏神博客” | 7（标题命中 0，全是顺带提及） | 是：《精选50个大模型高频面试题》《大模型算法工程师面试题整理》收录 | [知乎问题 588325646](https://www.zhihu.com/question/588325646)；[解疑答惑：苏神博客《为什么现在的LLM都是Decoder-only的架构?》](https://zhuanlan.zhihu.com/p/1123891282)；[精选50个大模型高频面试题](https://zhuanlan.zhihu.com/p/693695356) |
| 6 | RoPE 到底在干什么 | 17（5，另有多篇标题写“从数学原理到直觉理解”“理论解读（一个具体例子）”） | 0 个专门问题 | 17（5） | 是：面试题“实现 MHA 还得带 KV Cache，并说说 RoPE 应该加在哪” | [说人话理解 RoPE：从 sin/cos 位置编码到旋转矩阵](https://zhuanlan.zhihu.com/p/2032881588019663675)；[RoPE讲解：从数学原理到直觉理解](https://zhuanlan.zhihu.com/p/2070289199866056908)；[大语言模型中常用的旋转位置编码RoPE详解（数据派THU）](https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247634440&idx=2&sn=1d95200046ae9f887fdea0f5d02cd4b6) |
| 7 | MLA 为什么能省 KV cache；为什么要解耦 RoPE；矩阵吸收是什么 | 省 KV：17（2）；解耦 RoPE：7；“图解 MLA 矩阵吸收”另有 6 条 | 4 个问题，包括“Deepseek-V2 如何实现 MLA?”和“在MLA中,为什么要解耦分量才能与RoPE兼容?”（2026-05） | 省 KV：15（4）；矩阵吸收：9（5） | 是：《DeepSeek面试通关(1)｜MLA》《【面试】你真的懂大模型推理?》 | [知乎问题 13625169843](https://www.zhihu.com/question/13625169843)；[图解·彻底理解MLA的计算过程](https://zhuanlan.zhihu.com/p/1941992212989732340)；[一文通透DeepSeek V2：通俗理解MLA（数据派THU）](https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247654056&idx=1&sn=ee937077184a42e3e3509541bec12a31) |
| 8 | FlashAttention 为什么快 | 19（7，含“我终于看动了Flash Attention”） | 2 个问题，611236756“FlashAttention 的速度优化原理是怎样的?” | 18（6） | 是：《多模态面试：Flash Attention》；面试题合集常把它和 KV Cache 一起问 | [知乎问题 611236756](https://www.zhihu.com/question/611236756)；[图解大模型计算加速系列：FlashAttention V1（猛猿）](https://zhuanlan.zhihu.com/p/669926191)；[FlashAttention图解（机器学习算法那些事）](https://mp.weixin.qq.com/s?__biz=MzU0MDQ1NjAzNg==&mid=2247576335&idx=3&sn=d1108e1ac2be1d2cb1c5d4d3ed8b389a) |
| 9 | 为什么用 RMSNorm 不用 LayerNorm | 16（6） | 3 个问题，多数在问“为什么用 LayerNorm 不用 BatchNorm” | 8（1） | 是：知乎想法标题“【面试必考】LayerNorm为什么被RMSNorm全面取代”；《快手三面：讲一下 RMSNorm》 | [RMSNorm vs LayerNorm：为什么现代LLM都抛弃LayerNorm?](https://zhuanlan.zhihu.com/p/1980328020188357069)；[快手三面：讲一下 RMSNorm，和 LayerNorm 什么区别?](https://zhuanlan.zhihu.com/p/1971023476602148189)；[知乎问题 583794354](https://www.zhihu.com/question/583794354) |
| 10 | Pre-Norm 和 Post-Norm 区别，为什么“Pre-Norm 效果不如 Post-Norm” | 15（4） | 0 个专门问题 | 5（0） | 是：《大模型面试题：为何理论上Post-Norm比用Pre-Norm好?》 | [为什么Pre Norm的效果不如Post Norm?](https://zhuanlan.zhihu.com/p/494661681)；[大模型面试题：为何理论上Post-Norm比用Pre-Norm好?](https://zhuanlan.zhihu.com/p/22779820515) |
| 11 | MHA、MQA、GQA 的区别 | 16（5） | 0 个 | 9（1） | 是：多份面试合集收录 | [最通俗的方法把MHA, MQA, GQA一次讲清楚](https://zhuanlan.zhihu.com/p/702208324)；[为什么大模型都在用GQA而不是MHA?](https://zhuanlan.zhihu.com/p/1959726190362367258)；[GQA详解以及Pytorch代码实现（数据派THU）](https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247635390&idx=2&sn=789c4b50721fdff4d9a61453925a2da2) |
| 12 | 为什么需要位置编码 | 18（5） | 1 个问题：“词向量的排列本身就包含了位置信息，为什么还需要位置编码?” | 12（6） | 是：《面经：什么是Transformer位置编码?》在知乎和公众号（小白学视觉）都有 | [知乎问题 647150549](https://www.zhihu.com/question/647150549)；[面经：什么是Transformer位置编码?](https://zhuanlan.zhihu.com/p/398943357)；[深入理解Transformer中的位置编码（数据派THU）](https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247654590&idx=1&sn=c72021968471804c4559e85be9b47492) |
| 13 | MoE 为什么要负载均衡 | 13（1） | 1 个问题“moe使用负载均衡的意义仅仅是为了方便训练吗?”，搜到 3 条回答 | 5（1） | 是：《蚂蚁算法一面：DeepSeek为何要做MoE负载均衡?》 | [知乎问题 649722371](https://www.zhihu.com/question/649722371)；[蚂蚁算法一面：DeepSeek为何要做MoE负载均衡?](https://zhuanlan.zhihu.com/p/1916074038012380710)；[大模型 MoE 负载均衡的 N 种方法（机器学习算法与自然语言处理）](https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247580217&idx=4&sn=e274fe2e099d7129f6af917f254c94f4) |
| 14 | 投机解码为什么能保证输出分布不变 | 投机解码相关 15 条，摘要里明确讨论“分布不变/无损证明”的约 6 条 | 0 个 | 原理文 0；换短词后 16 条全是新闻 | 未见 | [5 投机解码：三、数学严密性：为什么输出分布不变?](https://zhuanlan.zhihu.com/p/2028530795283760881)；[推理系统笔记02：投机解码（含无损证明）](https://zhuanlan.zhihu.com/p/2054506660664701816) |
| 15 | 线性注意力为什么效果差；Gated DeltaNet 是什么 | 线性注意力 13（2）；GDN 18（2） | 1 个问题（Lightning Attention 如何克服累加求和） | 线性注意力 5；GDN 10，几乎全是新闻和论文转述 | 未见 | [线性注意力也有“无限内存”，为什么还是打不过Transformer?](https://zhuanlan.zhihu.com/p/2019719209668583577)；[从加法记忆到逐通道遗忘：理解 DeltaNet、GDN 与 KDA](https://zhuanlan.zhihu.com/p/2105414999539823265) |
| 16 | 为什么要多头 | 7（5） | 2 个问题 | 9（3） | 部分：公众号面试题合集收录 | [知乎问题 341222779](https://www.zhihu.com/question/341222779)；[为什么需要多头注意力机制](https://zhuanlan.zhihu.com/p/1982751685689509471) |
| 17 | FFN 为什么是 4 倍，为什么先升维再降维 | 6（4） | 2 个问题，其中 665731716 的一条回答指出流行的“补偿 ReLU 信息损失”说法是错的 | 直接相关 0 | 未见 | [知乎问题 665731716](https://www.zhihu.com/question/665731716)；[FFN 架构原理：为什么先升维再降维?](https://zhuanlan.zhihu.com/p/2066824648654854074) |
| 18 | 为什么用 SwiGLU | 18（1） | 3 个问题，多为“SwiGLU 是如何改善效果的” | 8（1） | 未见 | [知乎问题 649291879](https://www.zhihu.com/question/649291879)；[为什么 Llama 和 GPT-4 都爱用 SwiGLU?](https://zhuanlan.zhihu.com/p/1945987918066845629)；[为什么大型语言模型都在使用 SwiGLU?（数据派THU）](https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247634320&idx=2&sn=82398296e57470eb7abc9061724c5d71) |
| 19 | 为什么要残差连接 | 6（2） | 1 个问题 | 6（多为 ResNet 泛论或新闻） | 部分：面试题“把 Transformer 训练得更深会有什么问题” | [知乎问题 2070227295638381732](https://www.zhihu.com/question/2070227295638381732)；[第15课：残差连接的作用](https://zhuanlan.zhihu.com/p/1934278932137501856) |
| 20 | online softmax 原理 | 9（0） | 0 个 | 1 | 未见 | [一心二用的Online Softmax](https://zhuanlan.zhihu.com/p/638788074)；[Flash Attention (零) - Online Softmax](https://zhuanlan.zhihu.com/p/672664395) |
| 补充 | Prefill 和 Decode 为什么差这么多 | 8（2） | 1 个问题 | 未搜 | 部分 | [震惊，大模型推理的两个阶段速度相差140倍](https://zhuanlan.zhihu.com/p/1906392814327148652) |
| 补充 | embedding 到底是什么 | 8（3） | 4 个问题，最早 2015 年的“怎么形象理解embedding这个概念?” | 未搜 | 未见 | [知乎问题 38002635](https://www.zhihu.com/question/38002635) |

### 摘要里直接说明“现有讲解不够”的证据

这几条摘要说明读者已经看过不少讲解，但仍然没懂：

- RoPE：“RoPE 的解析文章，每篇都说 RoPE 利用了旋转矩阵来编码相对位置，然后给你……”（[说人话理解 RoPE](https://zhuanlan.zhihu.com/p/2032881588019663675)）
- MLA：“一说 MLA，都能说出矩阵吸收，什么 prefill 模式和 decode 模式，但是具体的 prefill……”（[图解·彻底理解MLA的计算过程](https://zhuanlan.zhihu.com/p/1941992212989732340)，公众号“机器学习算法与自然语言处理”转载时摘要相同）
- MLA：“如果你仔细想，MLA 到目前为止只是省了存储，KV Cache 存的是 512 维的 c_KV 而……”（[知乎问题 13625169843 的回答](https://www.zhihu.com/question/13625169843/answer/2040162604023273031)）
- FFN：“‘FFN 扩 4 倍是为了补偿 ReLU 和后续降维各损失一部分信息’这个解释就是错的”（[知乎问题 665731716 的回答](https://www.zhihu.com/question/665731716/answer/2074059772924523818)）
- FlashAttention：多篇摘要都在纠正“FlashAttention 减少了计算量”的误解，例如“FlashAttention 不是优化计算，而是优化……”“没有魔法般消除标准稠密……”
- GDN：“Gated DeltaNet 真正难优化的，不是 FLOPs，而是状态”（[链接](https://zhuanlan.zhihu.com/p/2021561700151768840)）

## 2. 作品表

“讲法”是根据标题和百度摘要（约 100 字）判断的，没有看到正文。知乎专栏的作者名百度摘要里通常不显示，标“未查到”。日期是百度显示的日期，可能是更新或收录时间。

### 知乎（36 条）

| 平台 | 标题 | 作者 | 日期 | 网址 | 主题 | 讲法 |
|---|---|---|---|---|---|---|
| 知乎 | 保姆级分析self Attention为何除根号d，看不懂算我的 | 未查到 | 2022-04-23 | https://zhuanlan.zhihu.com/p/503321685 | √d | 公式推导 |
| 知乎 | transformer中的attention为什么scaled?（问题） | 多人回答 | 回答 2023–2025 | https://www.zhihu.com/question/339723385 | √d | 公式推导（方差为 d） |
| 知乎 | transformer中为什么使用不同的K和Q，为什么不能使用同一个值?（问题） | 多人回答 | 回答 2020–2025 | https://www.zhihu.com/question/319339652 | QK 分离 | 类比 + 推导（对称性） |
| 知乎 | Query 和 Key 在注意力机制中长得几乎一模一样，为什么还要分开?（问题） | 多人回答 | 回答 2025–2026 | https://www.zhihu.com/question/1934742507746464833 | QK 分离 | 类比（可微字典查询）+ 推导 |
| 知乎 | 说人话理解 RoPE：从 sin/cos 位置编码到旋转矩阵，一次讲清楚 | 未查到 | 2026-04-29 | https://zhuanlan.zhihu.com/p/2032881588019663675 | RoPE | 公式推导（从 2 维推到 d 维） |
| 知乎 | RoPE（旋转位置编码）讲解：从数学原理到直觉理解 | 未查到 | 2026-08-10 | https://zhuanlan.zhihu.com/p/2070289199866056908 | RoPE | 类比（每个位置是一根旋转的指针） |
| 知乎 | 图解RoPE旋转位置编码及其特性 | 未查到 | 2023-12-07 | https://zhuanlan.zhihu.com/p/667864459 | RoPE | 图解 |
| 知乎 | RMSNorm vs LayerNorm：为什么现代LLM都抛弃 LayerNorm? | 未查到 | 2025-12-05 | https://zhuanlan.zhihu.com/p/1980328020188357069 | RMSNorm | 对比 + 类比 |
| 知乎 | 为什么Pre Norm的效果不如Post Norm? | 未查到 | 2022-04-07 | https://zhuanlan.zhihu.com/p/494661681 | Pre/Post-Norm | 公式推导 |
| 知乎 | 为什么transformer的FFN需要先升维再降维?（问题） | 多人回答 | 回答 2026-08 | https://www.zhihu.com/question/665731716 | FFN | 辨析（纠正流行说法） |
| 知乎 | 为什么 Llama 和 GPT-4 都爱用 SwiGLU? 一个从第一性原理出发的深度剖析 | 未查到 | 2025-09-01 | https://zhuanlan.zhihu.com/p/1945987918066845629 | SwiGLU | 类比（水管与阀门） |
| 知乎 | 为什么现在的LLM都是Decoder only的架构?（问题） | 多人回答 | 回答 2023–2025 | https://www.zhihu.com/question/588325646 | decoder-only | 理论分析（低秩、训练效率） |
| 知乎 | 为什么加速LLM推断有KV Cache而没有Q Cache?（问题） | 多人回答 | 回答 2024–2026 | https://www.zhihu.com/question/653658936 | KV cache | 公式推导（causal mask） |
| 知乎 | 动图看懂什么是KV Cache | 未查到 | 2025-01-20 | https://zhuanlan.zhihu.com/p/19489285169 | KV cache | 动图 |
| 知乎 | 最通俗的方法把MHA, MQA, GQA一次讲清楚 | 未查到 | 2024-06-07 | https://zhuanlan.zhihu.com/p/702208324 | MHA/MQA/GQA | 类比（推荐系统） |
| 知乎 | 苏剑林的想法：《缓存与效果的极限拉扯：从MHA、MQA、GQA到MLA》 | 苏剑林 | 2024-05-13 | https://www.zhihu.com/pin/1773315295744028672 | MLA | 公式推导（想法导流到科学空间） |
| 知乎 | 在MLA中，为什么要解耦分量才能与RoPE兼容?（问题） | 多人回答 | 回答 2026-05 | https://www.zhihu.com/question/13625169843 | MLA 解耦 RoPE | 公式推导 |
| 知乎 | 图解·彻底理解MLA的计算过程 | 未查到 | 2025-10-14 | https://zhuanlan.zhihu.com/p/1941992212989732340 | MLA | 图解（prefill/decode 计算流） |
| 知乎 | 从零理解 MLA：低秩压缩、矩阵吸收与解耦 RoPE | 未查到 | 2026-11-01 | https://zhuanlan.zhihu.com/p/2100189261236540211 | MLA | 图解 + 推导 |
| 知乎 | 图解大模型计算加速系列：FlashAttention V1，从硬件到计算逻辑 | 猛猿 | 2024-09-09 | https://zhuanlan.zhihu.com/p/669926191 | FlashAttention | 图解（硬件存储层级 + 分块） |
| 知乎 | 我终于看动了Flash Attention！原来大模型提速的秘密这么简单 | 未查到 | 2025-10-31 | https://zhuanlan.zhihu.com/p/1967194891885982635 | FlashAttention | 通俗图解 |
| 知乎 | 一心二用的Online Softmax | 未查到 | 2023-06-21 | https://zhuanlan.zhihu.com/p/638788074 | online softmax | 公式推导 |
| 知乎 | 蚂蚁算法一面：DeepSeek为何要做MoE负载均衡? | 未查到 | 2025-06-11 | https://zhuanlan.zhihu.com/p/1916074038012380710 | MoE 负载均衡 | 面试题 + 类比（分布式服务） |
| 知乎 | 5 投机解码（Speculative Decoding） | 未查到 | 2026-04-17 | https://zhuanlan.zhihu.com/p/2028530795283760881 | 投机解码 | 公式推导（分布不变证明） |
| 知乎 | 线性注意力也有“无限内存”，为什么还是打不过Transformer? 答案藏在梯度的“独立性”里 | 未查到 | 2026-03-24 | https://zhuanlan.zhihu.com/p/2019719209668583577 | 线性注意力 | 公式推导 |
| 知乎 | 从加法记忆到逐通道遗忘：理解 DeltaNet、GDN 与 KDA | 未查到 | 2026-11-15 | https://zhuanlan.zhihu.com/p/2105414999539823265 | GDN/KDA | 公式推导（按演进顺序） |
| 知乎 | 大白话解释两种稀疏注意力Deepseek-v3.2的DSA和ACL2025最佳论文的NSA区别 | 未查到 | 2025-09-29 | https://zhuanlan.zhihu.com/p/1956069025739171563 | DSA/NSA | 类比（“给老电脑装新插件”） |
| 知乎 | DeepSeek-V4 强在哪? 图解CSA + HCA混合注意力！ | 未查到 | 2026-04-30 | https://zhuanlan.zhihu.com/p/2032929113527336980 | CSA/HCA | 图解 |
| 知乎 | 图解Kimi Delta Attention | 未查到 | 2026-08-12 | https://zhuanlan.zhihu.com/p/2069361821924975331 | KDA | 图解 |
| 知乎 | 图解大模型计算加速系列之：vLLM核心技术PagedAttention原理 | 猛猿 | 百度显示 2025-08-06 | https://zhuanlan.zhihu.com/p/691038809 | PagedAttention | 图解 + 类比（操作系统虚拟内存） |
| 知乎 | SGlang 源码解读：Prefix Cache 的 Radix Tree 实现，与 RadixCache 的三级缓存架构 | 未查到 | 2026-08-10 | https://zhuanlan.zhihu.com/p/1932812233219502671 | RadixAttention | 代码 |
| 知乎 | SGLang学习：HiCache（一）数据结构和调用关系 | 未查到 | 2026-01-13 | https://zhuanlan.zhihu.com/p/1993783072198509431 | HiCache | 代码 |
| 知乎 | Qwen3.5 混合注意力架构全解析：Gated DeltaNet + MoE 的技术内幕与硬核实践 | 未查到 | 2026-03-07 | https://zhuanlan.zhihu.com/p/2013625870263273172 | Qwen3.5 | 架构解读 |
| 知乎 | 深度解析 Kimi K2：激活参数仅 32B 的国产万亿模型 | 未查到 | 2025-07-16 | https://zhuanlan.zhihu.com/p/1928854555782788488 | Kimi K2 | 架构对比（与 DeepSeek V3） |
| 知乎 | 震惊，大模型推理的两个阶段，速度竟然相差140倍！一个实验告诉你为什么需要PD分离? | 未查到 | 2025-05-19 | https://zhuanlan.zhihu.com/p/1906392814327148652 | Prefill/Decode | 实验 |
| 知乎 | DeepSeek-V4.1-Flash 图解：Layer 2，从局部注意力到压缩稀疏注意力与 MoE | 未查到 | 2026-11-13 | https://zhuanlan.zhihu.com/p/2103161210623505174 | DeepSeek V4 | 图解（逐层跟踪张量） |

### 微信公众号（34 条）

公众号名带 * 的，是百度“来源”只显示“微信公众平台”，我按链接里的 `__biz` 反推出的名称。

| 平台 | 标题 | 公众号 | 日期 | 网址 | 主题 | 讲法 |
|---|---|---|---|---|---|---|
| 公众号 | transformer中的attention为什么scaled? | 机器学习算法与自然语言处理 | 2020-10-18 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247514105&idx=3&sn=2e6a0993b92bf7f8c7a10fb0193ae786 | √d | 公式推导（转载知乎回答） |
| 公众号 | 如何理解attention中的Q,K,V? | 机器学习算法那些事* | 2024-10-31 | https://mp.weixin.qq.com/s?__biz=MzU0MDQ1NjAzNg==&mid=2247586699&idx=1&sn=4486d27e16fd224700d1496dc3c22fec | QKV | 类比（转载知乎问答） |
| 公众号 | 超详细图解Self-Attention的那些事儿 | 机器学习算法与自然语言处理 | 2021-10-16 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247544527&idx=5&sn=9e86a01ec5e8f4f4e45258bb336aca37 | self-attention | 图解 + 公式 |
| 公众号 | Transformer的细节到底是怎么样的? Transformer 18问！ | 数据派THU | 2023-07-19 | https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247610252&idx=2&sn=68d6d91ff9242005432217b65d4cfa7e | Transformer 综合 | 问答 + 类比（“大脑发出口渴信号”） |
| 公众号 | transformer面试题的简单回答 | 机器学习算法与自然语言处理 | 2021-04-14 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247532097&idx=3&sn=ced9900155701446e3c56bf4b9fc4af0 | 面试题合集 | 问答 |
| 公众号 | 面经：什么是Transformer位置编码? | 小白学视觉 | 2023-09-28 | https://mp.weixin.qq.com/s?__biz=MzU0NjgzMDIxMQ==&mid=2247611288&idx=3&sn=f5988ee2c8a523f3fef28136bc48b8a5 | 位置编码 | 面试题（转载知乎） |
| 公众号 | 大语言模型中常用的旋转位置编码RoPE详解：为什么它比绝对或相对位置编码更好? | 数据派THU | 2024-04-13 | https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247634440&idx=2&sn=1d95200046ae9f887fdea0f5d02cd4b6 | RoPE | 翻译 + 推导 |
| 公众号 | 两万字长文解读！RoPE如何让大模型拥有超长记忆 | 机器学习算法与自然语言处理 | 2026-01-20 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247576078&idx=4&sn=d50638e0624af0ab413d5dddefc55ed0 | RoPE、长度外推 | 长文推导 |
| 公众号 | 独家｜深入理解Transformer中的位置编码：从绝对位置编码到旋转位置编码 | 数据派THU* | 2025-03-26 | https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247654590&idx=1&sn=c72021968471804c4559e85be9b47492 | 位置编码 | 翻译 + 通俗解释 |
| 公众号 | 为什么大型语言模型都在使用 SwiGLU 作为激活函数? | 数据派THU | 2024-04-11 | https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247634320&idx=2&sn=82398296e57470eb7abc9061724c5d71 | SwiGLU | 翻译 + 公式 |
| 公众号 | 一文通透DeepSeek V2：通俗理解多头潜在注意力MLA | 数据派THU* | 2025-03-16 | https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247654056&idx=1&sn=ee937077184a42e3e3509541bec12a31 | MLA | 公式与代码逐一对应 |
| 公众号 | deepseek技术解读(1)：彻底理解MLA | 机器学习算法那些事* | 2025-03-18 | https://mp.weixin.qq.com/s?__biz=MzU0MDQ1NjAzNg==&mid=2247587790&idx=1&sn=bba1f7b1ab1a385bddca8d054affe410 | MLA | 推导（从 MHA、GQA 推到 MLA） |
| 公众号 | Transformer升级之路：多头潜在注意力机制（MLA）究竟好在哪里? | 机器学习算法与自然语言处理*（标题是苏剑林的系列名，判断为转载） | 2025-05-23 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247571648&idx=4&sn=58196a3411fbcc2b959e407e9641012b | MLA | 实验 + 推导 |
| 公众号 | 深度干货！一图彻底理解MLA的计算过程 | 机器学习算法与自然语言处理（摘要与知乎同名图解文相同，判断为转载） | 2025-08-30 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247573572&idx=4&sn=9e81756651e21a877a1f10b096245518 | MLA | 图解（计算流） |
| 公众号 | 2万字长文！一文了解Attention，从MHA到DeepSeek MLA，大量图解 | 人机与认知实验室* | 2025-04-30 | https://mp.weixin.qq.com/s?__biz=MzA4OTYwNzk0NA==&mid=2649737052&idx=1&sn=17e860dfb89b70027fd12a32f2704df1 | MHA 到 MLA | 图解 + 演进史 |
| 公众号 | 大模型中常用的注意力机制GQA详解以及Pytorch代码实现 | 数据派THU | 2024-04-23 | https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247635390&idx=2&sn=789c4b50721fdff4d9a61453925a2da2 | GQA | 代码 |
| 公众号 | FlashAttention图解（如何加速Attention） | 机器学习算法那些事 | 2024-01-11 | https://mp.weixin.qq.com/s?__biz=MzU0MDQ1NjAzNg==&mid=2247576335&idx=3&sn=d1108e1ac2be1d2cb1c5d4d3ed8b389a | FlashAttention | 图解 |
| 公众号 | FlashAttention算法详解 | 数据派THU* | 2023-08-29 | https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247614058&idx=2&sn=b29366f3fb51844e9d6b062bed429cef | FlashAttention | 翻译 + 推导 |
| 公众号 | 加速LLM大模型推理，KV缓存技术详解与PyTorch实现 | 数据派THU* | 2025-05-26 | https://mp.weixin.qq.com/s?__biz=MzI1MjQ2OTQ3Ng==&mid=2247657231&idx=2&sn=21386f658bf588bc8adb5babec7d9ba1 | KV cache | 代码 + 计时对比 |
| 公众号 | 大模型 MoE 负载均衡的 N 种方法 | 机器学习算法与自然语言处理 | 2026-08-17 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247580217&idx=4&sn=e274fe2e099d7129f6af917f254c94f4 | MoE 负载均衡 | 公式推导 |
| 公众号 | 图解Transformer 和 MoE 的差别 | 机器学习算法那些事* | 2025-06-25 | https://mp.weixin.qq.com/s?__biz=MzU0MDQ1NjAzNg==&mid=2247588131&idx=1&sn=204007a1ecf603200ad454c2b3050363 | MoE | 图解 |
| 公众号 | 为什么需要新的Attention架构? 理解KimiLinear的设计理念 | 机器学习算法与自然语言处理 | 2025-11-22 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247575021&idx=4&sn=0b050de3625fb95d5865152484cefc4b | Kimi Linear/KDA | 论文解读 |
| 公众号 | 刚刚，Kimi开源新架构，开始押注线性注意力 | 机器学习算法与自然语言处理 | 2025-11-02 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247574682&idx=2&sn=83b0781cbdba1a48185a5f4a785cc0bb | KDA | 新闻稿 |
| 公众号 | 必看！SebastianRaschka新博客盘点了所有主要注意力机制 | 机器学习算法与自然语言处理 | 2026-03-24 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247577222&idx=2&sn=b7c41ef35723e4430ffc5a2125d914b0 | 注意力变体（含 GDN） | 编译英文博客 + 架构图 |
| 公众号 | 硬核拆解大模型，从DeepSeek-V3到KimiK2，一文看懂LLM主流架构 | 机器学习算法与自然语言处理* | 2025-08-09 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247573212&idx=2&sn=47b46543348c57269126a5f0e6486d2e | 主流模型架构对比 | 架构图对比 |
| 公众号 | DeepSeek-V3技术报告解读 | 机器学习算法那些事* | 2025-01-07 | https://mp.weixin.qq.com/s?__biz=MzU0MDQ1NjAzNg==&mid=2247587521&idx=2&sn=3fe8e2e206dd8cf497c0f15b64cb3ad1 | DeepSeek V3 | 论文解读 |
| 公众号 | 创新不朽！DeepSeek‑V4技术亮点解析！ | 杭州浙江大学校友会 | 2026-05-04 | https://mp.weixin.qq.com/s?__biz=MjM5MjA1MjcwMA==&mid=2660198155&idx=1&sn=78a5bc17a2bbf1b19338abca6cbd01a6 | DeepSeek V4（CSA） | 技术报告转述 |
| 公众号 | 从DeepSeek V3 到 GLM-5：现代大型语言模型架构设计解析 | 古月居 | 2026-06-16 | https://mp.weixin.qq.com/s?__biz=MzU1NjEwMTY0Mw==&mid=2247619285&idx=1&sn=b768e36020825e7155c61954d74ea69d | 架构对比（含 GDN、KDA） | 综述 |
| 公众号 | 大型语言模型架构的最新发展：KV共享、mHC与压缩注意力 | 古月居 | 2026-07-03 | https://mp.weixin.qq.com/s?__biz=MzU1NjEwMTY0Mw==&mid=2247619771&idx=1&sn=38557e02bd4adc6aa9102c07d1902c04 | 新结构（CSA 等） | 综述 |
| 公众号 | 深度剖析！大模型推理系统的关键技术与架构演进 | 机器学习算法与自然语言处理 | 2026-01-22 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247576114&idx=4&sn=fd2538f94932cfd3e3b826b0567acf8f | 推理系统（RadixAttention、EAGLE） | 综述 |
| 公众号 | 万字技术干货！LLM工程师必读量化指南，可视化图解揭秘大模型如何压缩 | 机器学习算法与自然语言处理* | 2024-08-02 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247564586&idx=3&sn=61d66d2fb298dbbadb5782e77d68fa88 | 量化 | 图解 |
| 公众号 | 地表开源最强模型：Mistral | 深蓝AI | 2024-04-22 | https://mp.weixin.qq.com/s?__biz=MzU2NjU3OTc5NA==&mid=2247584230&idx=1&sn=1b621f10041d3622803a2bbb25956811 | SWA | 机理图 |
| 公众号 | 终于有人将 Transformer 可视化了！ | 机器学习算法那些事* | 2024-10-08 | https://mp.weixin.qq.com/s?__biz=MzU0MDQ1NjAzNg==&mid=2247586321&idx=2&sn=c98e59d81022595df55c4e61cf609b8b | 可视化工具 | 介绍 Transformer Explainer |
| 公众号 | 用最直观的动画，讲解LLM如何存储事实，3Blue1Brown的这个视频又火了 | 机器学习算法与自然语言处理* | 2024-09-03 | https://mp.weixin.qq.com/s?__biz=MzI4MDYzNzg4Mw==&mid=2247565383&idx=2&sn=ed418167ee8e9fc6d24651a672d29c46 | MLP 存储事实 | 转述 3Blue1Brown 动画 |

合计 36 条知乎、34 条公众号。

## 3. 反复出现的作者和公众号

### 知乎

- **猛猿**：“图解大模型训练/计算加速”系列，包括 FlashAttention V1/V2、PagedAttention、vLLM 源码、Megatron 张量并行、Ring Attention、LoRA。它是唯一一个在别人文章摘要里被反复引用的系列：至少 4 篇他人文章（《大模型推理加速泛谈》《Flash Attention演化小记》《vllm源码理解》等）和多个用户主页把它列为参考。讲法是自绘大图 + 硬件存储层级 + 源码，篇幅长。
- **苏剑林**：主要以知乎“想法”发科学空间链接（如 MHA→MLA、MLA 好在哪里）。他的观点被大量二次解读：《解疑答惑：苏神博客——为什么现在的LLM都是Decoder-only的架构?》、多篇“为什么 Pre Norm 不如 Post Norm”、“MoE环游记”同名转载、“苏神复盘 Kimi K3”。公众号“机器学习算法与自然语言处理”也转载“Transformer升级之路”系列。
- **方佳瑞**：FlashAttention、FlashDecoding、Infra 演进。他的文章被其他人的摘要引用，但这批结果里没能确认哪几篇是他本人发的。
- **罗西的思考**：“探秘Transformer系列”有 30 多篇，从注意力讲到 MQA/GQA、FFN、位置编码、Lookahead Decoding。知乎上多为他人转引，原发在博客园。
- **李rumor、包包算法笔记（包包大人）**：两人在知乎都有主页和专栏，但这批结果里没有出现他们写的结构原理讲解。李rumor 的内容主要以转载形式出现在公众号上，话题是多模态、对齐、合成数据。
- **编号课程式系列很常见**：《Transformer入门教程（简单易懂教学第二版）》第 5、12、15 课；“23｜归一化篇 / 26｜位置编码篇 / 28｜注意力篇 / 42｜缓存复用篇”；“Transformer 15 / Transformer 26”；“大模型推理加速与KV Cache（六）（七）”；“大模型推理之投机推理--mtp / vllm-eagle3.1”。这正是用户想避免的“第几章”式组织。
- **面试八股作者群**：标题常见“大模型面试题：……”“快手三面”“蚂蚁算法一面”“30 秒答法”“频次★★★”。八股合集如《大模型-Transformer 面试八股文，核心30题》《精选50个大模型高频面试题》被反复转引。

### 公众号

- **机器学习算法与自然语言处理**：去重后 424 条公众号结果里有 95 条（22%）来自这个号。它主要是聚合转载：摘要里能看到“来源｜量子位”“转载自｜李rumor”，也转载知乎图解文（MLA 计算流）和苏剑林文章。机器之心、量子位、新智元的内容在百度里大多通过它出现，原号本身很少被直接检索到。
- **数据派THU**：41 条。以翻译为主（“独家｜”前缀），标题常是“为什么……?”的问句，配 PyTorch 代码实现（GQA、KV 缓存、SwiGLU、RoPE）。
- **机器学习算法那些事**：17 条。转载知乎高赞问答（“如何理解attention中的Q,K,V?”、“深度学习attention机制中的Q,K,V分别是从哪来的?”）、“FlashAttention图解”、“Jay Alammar：图解DeepSeek-R1”、“终于有人将 Transformer 可视化了！”。
- **小白学视觉**：22 条，多为面经和“图解Attention（完整版）”这类转载。
- **深蓝AI**：LLaMA、Mistral 架构解读，每篇配“机理图解”（RoPE、GQA、SWA）。
- **古月居**：2026 年翻译、综述 Raschka 式的架构对比（DeepSeek V3 到 GLM-5、KV 共享、mHC、压缩注意力）。
- **机器之心、量子位、新智元**：没有搜到这三个号自己的原理讲解文，只看到通过转载出现的新闻稿。
- **Datawhale**：只搜到它的出书（“蝴蝶书”、《从零开始构建大模型》）和训练营新闻，没搜到它在公众号发的结构原理文章。
- **李rumor、包包算法笔记**：公众号直搜时，李rumor 的结果都来自转载，包包算法笔记没有结构讲解类结果。

### 讲法的共同点

1. **类比先行**：Q/K/V 是“查询、标签、内容”或“相亲需求与条件”或“搜索引擎倒排索引”；RoPE 是“时钟指针”；SwiGLU 是“水管阀门”；PagedAttention 是“操作系统虚拟内存”；投机解码是“小模型猜、大模型验”；MoE 负载均衡是“不患寡而患不均”；DSA 是“给老电脑装新插件”。
2. **只推一步公式**：√d 只讲“点积方差为 d，除以 √d 后方差为 1”；KV cache 只讲 causal mask 下历史 Q 不再被用到。推导通常停在结论，不展示改变 d 或去掉缩放后 softmax 分布会怎样变化。
3. **静态大图和计算流图**：猛猿系列、“MLA 计算流全图解”、“算子级图解 DeepSeek MLA”、“DeepSeek-V4.1-Flash 逐层图解”。图很多，但读者只能看，不能改参数。
4. **面试化包装**：同一个知识点被写成“面试题 + 标准答案”，强调能背出来，例如“30 秒答法”“简单背一背”。
5. **代码对照**：“手撕”“PyTorch 实现”“源码解读”，工程主题（RadixAttention、HiCache）几乎只有这种讲法。
6. **可视化主要靠引进**：可视化类内容多是翻译或转述 Jay Alammar（图解 GPT-2、图解 DeepSeek-R1）、3Blue1Brown 视频、Transformer Explainer（poloclub）。公众号上“终于有人将 Transformer 可视化了！”搜到 3 篇（2 个号，其中“数学中国”发了两次），另有“终于有人将大模型可视化了！”1 篇，说明读者想要可视化。两个平台上都没有找到中文原创的交互式讲解。
7. **流行的讲解在平台间转载**：知乎问答和图解文会被公众号聚合号转载，例如 √d 的回答 2020 年就被转载，MLA 图解文 2025 年被转载。被转载可以当作受欢迎的旁证。

## 4. 内容空白

下面的主题在两个平台上基本只有论文转述、技术报告解读、源码阅读或新闻稿。“图解类”指标题里有“图解/动图/动画/可视化/一图”的条目。

| 主题 | 知乎相关条数 | 其中图解或直观类 | 公众号相关条数 | 公众号内容类型 |
|---|---|---|---|---|
| Gated DeltaNet / DeltaNet | 18 | 搜“图解 DeltaNet”0 条；直观讲解只有 1 篇《从加法记忆到逐通道遗忘》 | 10 | 新闻（Kimi 开源、Qwen 发布）、编译的 Raschka 博客 |
| KDA（Kimi Delta Attention） | 9 | 1 篇《图解Kimi Delta Attention》 | 8 | 新闻、一作访谈、论文解读 |
| 线性注意力为什么效果差 | 13 | 2 篇从原理上解释原因 | 5 | 新闻（RWKV-7、Mamba 作者观点） |
| DSA / NSA 稀疏注意力 | 17 | 2 篇图解（GLM5 的 DSA、V4.1-Flash）、1 篇“大白话” | 5 | 新闻（北大学生年度人物、InfLLM-V2） |
| CSA / HCA（DeepSeek V4） | 18 | 1～2 篇图解，其余是技术报告解读 | 15 | 多为新闻和机构号（校友会、商学院、地方政府号、手机行业协会） |
| 滑动窗口注意力 SWA | 9 | 0 | 4 | 模型综述里的一段（Mistral、Qwen2 源码） |
| 投机解码为什么分布不变 | 投机解码 15，讲正确性的约 6 | 搜“图解 投机解码”0 条 | 原理 0，新闻 16 | 新闻（AngelSpec、DeepSpec/DSpark 开源） |
| EAGLE | 8 | 0 | 2 | 只在推理系统综述里顺带提到 |
| MTP 多 token 预测 | 8 | 0 | 7 | 新闻、降本论文报道 |
| online softmax | 9 | 搜“图解 online softmax”0 条 | 1 | 只在稀疏注意力新闻里提到 |
| RadixAttention / 前缀缓存 | 18 | 2（《[图解sgl系列]KV Cache、RadixAttention》等） | 5 | 新闻（RadixArk 融资） |
| HiCache 分层 KV cache | 8 | 0，全是源码、部署、厂商合作稿 | 6 | 新闻（小米 API 降价提到 HiCache） |
| MLA 解耦 RoPE、矩阵吸收 | 7，另有图解 MLA 6 | 有，但集中在少数几篇 | 9 | 多为转载 |
| Qwen3-Next / Qwen3.5 架构 | 18，其中 6 个知乎问题多为“如何评价、亮点” | 0 | 8 | 新闻、部署通告 |
| Kimi K2 架构 | 9 | 0 | 9 | 新闻、实测 |
| Pre-Norm vs Post-Norm | 15 | 搜“图解 Pre-Norm Post-Norm”0 条 | 5 | 顺带提及 |
| FFN 为什么 4 倍 | 6 | 0 | 0 | 无 |

已经饱和的主题：√d、QKV、KV cache 为什么不存 Q、decoder-only、MHA/MQA/GQA、FlashAttention、PagedAttention、MoE 结构（知乎“图解 MoE”有 7 篇）。这些主题的讲解数量足够，缺的是能让读者动手验证结论的讲法。例如改变 d，看 softmax 分布如何变尖；拖动位置差，看 RoPE 内积如何变化；逐 token 走一遍 KV cache，看哪些 Q 再也用不到。

对选题的含义：数量多、困惑信号强的主题（KV cache、√d、QK 分离、RoPE、MLA）有现成读者，适合用交互讲法做出区别。新结构（GDN、KDA、DSA、CSA）和工程主题（投机解码的正确性、online softmax、RadixAttention、HiCache）在中文平台上几乎没有直观讲解，是空白。

## 5. 访问限制与结论的局限

- **拿不到的数据**：赞数、收藏数、阅读数、在看数、知乎问题的总回答数和关注数都拿不到。知乎页面和接口对未登录程序返回 403，公众号正文返回“环境异常”，按要求没有尝试绕过。
- **只看到标题和摘要**：讲法是根据标题和约 100 字的摘要判断的。标题写“图解”不代表图画得好；也无法判断图是不是动图。
- **计数是下限，并且受百度排序影响**：每个查询最多看 20 条，15～19 条表示前两页已饱和。知乎问题的“回答数”只是前 20 条结果里出现的该问题回答数，不是真实回答总数。条数适合比较量级，不适合比较精确热度。
- **百度对公众号的收录偏向少数聚合号**：“机器学习算法与自然语言处理”占公众号结果的 22%，“数据派THU”约 10%，机器之心、量子位、新智元的原号很少直接出现。所以“哪个号出现得多”反映的是百度收录，不等于这个号在读者中更受欢迎。公众号结果里有 159 条没有显示公众号名，部分通过 `__biz` 反推，其余仍未知。
- **知乎作者大多未查到**：百度摘要不显示专栏作者。作品表里能写出作者的，只有作者名出现在标题或摘要中，或者被其他文章摘要引用的情况。
- **日期不可靠**：百度显示的日期可能是更新或收录时间。例如猛猿的 PagedAttention 文章 ID 较早，百度却显示 2025-08-06。
- **“空白”的意思是“在百度可检索的部分里没找到”**：搜索结果依赖关键词，例如公众号上“投机解码 为什么 分布不变 无损”返回 0 条，换成短词后只剩新闻。这不能证明两个平台上一篇都没有，只能说明在百度上很难被找到。
- **必应不可用**：web.py 不支持 `site:`，返回的是无关页面，所以知乎专栏没能通过必应补充。
- **没有覆盖**：知乎视频、知乎 Live、付费专栏和公众号付费文章；B 站、英文作品、中文博客、GitHub 和科学空间由其他调研负责。
