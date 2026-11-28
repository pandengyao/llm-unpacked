# B 站 LLM 原理讲解视频调研

调研日期：2026-11-24。数据全部来自 B 站公开接口（搜索、视频详情、热门评论、弹幕）。

## 0. 方法与数据限制

- **搜索覆盖**：任务列出的 5 类主题，每个关键词都用 click 和 totalrank 各搜一次，部分加搜第 2 页、stow 排序和同义词（如"注意力机制 / 自注意力 / attention 原理 / 多头注意力"，"投机解码 / speculative decoding / 推测解码"）。共取了约 130 个视频的详情。
- **评论只能拿到每个视频的前 3 条热评**。匿名调用 `x/v2/reply` 时，无论 ps 设多少都只返回 3 条，翻页返回空；带 WBI 签名的新接口返回 -403。所以我对每条热评再抓了楼中楼（按点赞排序），共覆盖约 70 个视频。"每个视频 15 条热评"做不到。
- **用弹幕补充"卡在哪"的证据**。弹幕带视频内时间点，但没有点赞数。我抓了约 30 个视频的弹幕（接口只返回弹幕池的一部分，例如 3B1B 第 6 章只取到 1,332 条），用关键词筛出"听不懂 / 为什么 / 为啥 / 没懂"和"终于懂 / 恍然大悟 / 通透"两类。中途 `api.bilibili.com/x/v1/dm/list.so` 被限流（HTTP 412），后半段改用 `comment.bilibili.com/{cid}.xml`。
- **收藏/播放比**用来衡量"看完想留着复习"的程度。本表多数视频在 3%~7%，高于 8% 的可以算学习价值突出。播放量高但收藏/播放低于 1% 的，多半是靠话题出圈的科普或娱乐视频。
- **讲法列**根据标题、简介、分 P / 章节和评论弹幕判断，我没有逐个看画面。凭间接证据推断的标了"（推断）"。
- **疑似非自然流量的视频单独标注，不作为参考**。比如点赞/播放只有 0.1%、标题和发布时间对不上、分 P 标题照搬别人的合集。
- **新话题视频的评论区有大量 AI 代理账号**（评论里称"大肥鱼"），评论证据的质量因此下降。例：轩辕的 MHA→CSA 视频热评第一（398 赞）是"B站开始在清理大肥鱼了，刚看到有8条评论，结果打开全没有，后台一看全是大肥鱼"；SGLang-Decoded 的 HiCache 视频热评是"评论区没有人类了孩子们"。这类评论我都没有当作观众反馈。

---

## 1. 视频总表

格式：收藏列写成"收藏数（收藏/播放）"。时长 ≥1 小时的写成 h/m。

### 1.1 总体入门、Transformer 全貌、3Blue1Brown

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV1NCgVzoEG9](https://www.bilibili.com/video/BV1NCgVzoEG9) | 【闪客】一小时从函数到 Transformer | 飞天闪客 | 2025-07 | 1h09m | 1,483,866 | 49,128 | 81,512（5.5%） | 入门全貌 | 手绘风 PPT 动画（推断；DeepSeek 一期的评论称"古法PPT绘图"），8P 合集 |
| [BV15z4C6SEHT](https://www.bilibili.com/video/BV15z4C6SEHT) | 【闪客】一小时从 Transformer 到大模型！ | 飞天闪客 | 2026-08 | 58:24 | 264,249 | 9,300 | 14,761（5.6%） | Transformer 全貌 + 现代架构 | 同上，9P |
| [BV1uGA3eLEeu](https://www.bilibili.com/video/BV1uGA3eLEeu) | 从函数到神经网络【AI入门01】 | 飞天闪客 | 2025-02 | 9:28 | 421,513 | 27,972 | 29,773（7.1%） | 神经网络入门 | 同上 |
| [BV1zNt8zzEZX](https://www.bilibili.com/video/BV1zNt8zzEZX) | 【闪客】为啥所有AI都数不清手指？多模态底层原理揭秘 | 飞天闪客 | 2025-08 | 7:06 | 5,535,047 | 62,967 | 17,389（0.3%） | 多模态/ViT | 用问题切入的科普 |
| [BV1mxR9BiEm8](https://www.bilibili.com/video/BV1mxR9BiEm8) | 【闪客】上帝视角拆解三年 LLM 架构演进！ | 飞天闪客 | 2026-05 | 11:24 | 114,493 | 6,801 | 4,401（3.8%） | 架构演进 | 同上 |
| [BV13z421U7cs](https://www.bilibili.com/video/BV13z421U7cs) | 【官方双语】GPT是什么？直观解释Transformer｜深度学习第5章 | 3Blue1Brown | 2024-04 | 27:14 | 826,985 | 28,834 | 35,894（4.3%） | Transformer、embedding | 数学动画 |
| [BV1TZ421j7Ke](https://www.bilibili.com/video/BV1TZ421j7Ke) | 【官方双语】直观解释注意力机制，Transformer的核心｜深度学习第6章 | 3Blue1Brown | 2024-05 | 26:10 | 956,570 | 29,768 | 47,372（5.0%） | attention | 数学动画 |
| [BV1aTxMehEjK](https://www.bilibili.com/video/BV1aTxMehEjK) | 【官方双语】直观解释大语言模型如何储存事实｜深度学习第7章 | 3Blue1Brown | 2024-09 | 22:43 | 447,360 | 20,036 | 23,382（5.2%） | MLP/FFN | 数学动画 |
| [BV1xmA2eMEFF](https://www.bilibili.com/video/BV1xmA2eMEFF) | 【官方双语】大语言模型的简要解释 | 3Blue1Brown | 2025-02 | 7:58 | 292,423 | 14,836 | 14,232（4.9%） | LLM 概览 | 数学动画 |
| [BV1bx411M7Zx](https://www.bilibili.com/video/BV1bx411M7Zx) | 【官方双语】深度学习之神经网络的结构 Part 1 | 3Blue1Brown | 2017-10 | 19:13 | 986,420 | 24,318 | 44,140（4.5%） | 神经网络 | 数学动画 |
| [BV1pu411o7BE](https://www.bilibili.com/video/BV1pu411o7BE) | Transformer论文逐段精读【论文精读】 | 跟李沐学AI | 2021-10 | 1h27m | 1,849,010 | 46,662 | 68,322（3.7%） | Transformer | 论文精读 |
| [BV1Di4y1c7Zm](https://www.bilibili.com/video/BV1Di4y1c7Zm) | Transformer从零详细解读(可能是你见过最通俗易懂的讲解) | DASOU讲AI | 2020-12 | 42:53 | 1,000,665 | 17,584 | 41,102（4.1%） | Transformer | PPT，7P |
| [BV1XH4y1T76e](https://www.bilibili.com/video/BV1XH4y1T76e) | 从编解码和词嵌入开始，一步一步理解Transformer，注意力机制的本质是卷积神经网络 | 王木头学科学 | 2024-04 | 1h45m | 377,055 | 19,319 | 33,104（8.8%） | Transformer | 线性代数视角推导（推断：PPT + 手写） |
| [BV1Pyta66EDh](https://www.bilibili.com/video/BV1Pyta66EDh) | Transformer到底是个啥？一个动画彻底搞懂 | 轩辕的编程宇宙 | 2026-08 | 24:16 | 378,468 | 13,062 | 23,161（6.1%） | Transformer | SVG 动画（简介写明用 svganimate.ai 制作），另配图文教程站 |
| [BV1nogs6qEZn](https://www.bilibili.com/video/BV1nogs6qEZn) | 从词向量到Transformer，AI大模型背后的原理，一个动画急速入门 | 轩辕的编程宇宙 | 2026-08 | 25:15 | 161,779 | 6,461 | 10,205（6.3%） | embedding→Transformer | SVG 动画 |
| [BV1A4XWBqEhW](https://www.bilibili.com/video/BV1A4XWBqEhW) | 【硬核】彻底搞懂 Transformer｜ChatGPT 的心脏长什么样？ | 过拟合青年 | 2026-03 | 11:55 | 158,377 | 5,962 | 12,175（7.7%） | Transformer | 图解动画 |
| [BV1MY41137AK](https://www.bilibili.com/video/BV1MY41137AK) | 【Transformer模型】曼妙动画轻松学，形象比喻贼好记 | 梗直哥丶 | 2022-03 | 7:38 | 288,793 | 8,603 | 10,113（3.5%） | Transformer | 3D 建模动画（评论："通过3d建模的方式来呈现整个算法"） |
| [BV1ih4y1J7rx](https://www.bilibili.com/video/BV1ih4y1J7rx) | 超强动画，一步一步深入浅出解释Transformer原理！ | Eve的科学频道 | 2023-05 | 10:43 | 300,670 | 6,616 | 15,965（5.3%） | Transformer | 动画（YouTube 二创） |
| [BV1UDyUYuEfQ](https://www.bilibili.com/video/BV1UDyUYuEfQ) | 【中英双语】ChatGPT背后的数学原理是什么？带你看懂Transformer的数学矩阵实现 | StatQuest | 2024-10 | 23:43 | 154,656 | 6,098 | 14,812（9.6%） | Transformer 矩阵 | 手绘风动画 + 矩阵逐步计算 |
| [BV1v4421w7pU](https://www.bilibili.com/video/BV1v4421w7pU) | 从零开始学习大语言模型（一） | 林亦LYi | 2024-02 | 20:13 | 500,117 | 22,645 | 26,871（5.4%） | 机器学习入门 | 口播 + 演示（推断），只出了第一期 |
| [BV16cNEeXEer](https://www.bilibili.com/video/BV16cNEeXEer) | 安德烈·卡帕西：深入探索像ChatGPT这样的大语言模型 | KrillinAI俊希（搬运） | 2025-02 | 3h31m | 386,130 | 13,610 | 50,185（13.0%） | 训练全流程 | 白板 + 演示 |
| [BV1mqrTBvEaf](https://www.bilibili.com/video/BV1mqrTBvEaf) | Andrej Karpathy【从零构建 GPT（重制版）｜Zero to Hero】 | 常青藤中英字幕课程（搬运） | 2026-01 | 19h21m | 116,395 | 2,523 | 10,778（9.3%） | 从零写 GPT | 代码 |
| [BV1BNy9BREno](https://www.bilibili.com/video/BV1BNy9BREno) | 强烈推荐新人入门LLM的方法——逐行调试一个小模型 | 作者武辰 | 2025-11 | 7:00 | 75,475 | 3,519 | 10,885（14.4%） | 学习方法 | 调试演示 |
| [BV1T2k6BaEeC](https://www.bilibili.com/video/BV1T2k6BaEeC) | 【Minimind】Only三小时！Pytorch从零手敲大模型，架构到训练全教程 | 木乔_Mokio | 2025-11 | 3h21m | 241,727 | 4,203 | 10,828（4.5%） | 从零写模型 | 理论/代码交替，26P |
| [BV1v3411r78R](https://www.bilibili.com/video/BV1v3411r78R) | 强烈推荐！台大李宏毅自注意力机制和Transformer详解！ | Python人工智能大数据（搬运） | 2021-08 | 2h47m | 593,208 | 9,356 | 26,820（4.5%） | attention、Transformer | 课堂 PPT |
| [BV1a6j1z6En9](https://www.bilibili.com/video/BV1a6j1z6En9) | 【2026最新】LLM大模型零基础全套入门保姆级课程，李宏毅《生成式人工智能导论》 | AI大模型课堂在线（搬运） | 2025-05 | 26h28m | 4,014,127 | 4,247 | 123,964（3.1%） | 课程合集 | 课堂。点赞/播放仅 0.1%，疑似非自然流量，不作参考 |
| [BV1fGeAz6Eie](https://www.bilibili.com/video/BV1fGeAz6Eie) | 【Transformer】最强动画讲解！目前B站最全最详细的Transformer教程 | 科研大佬发论文 | 2025-08 | 10h46m | 652,612 | 12,122 | 29,100（4.5%） | 合集 | 前 7 个分 P 标题与闪客合集完全相同，疑似搬运，不作参考 |

### 1.2 注意力与 KV 头变体（MHA / MQA / GQA / MLA）

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV1dt4y1J7ov](https://www.bilibili.com/video/BV1dt4y1J7ov) | 注意力机制的本质｜Self-Attention｜Transformer｜QKV矩阵 | 蘅芜仙菌 | 2022-08 | 4:09 | 224,505 | 11,537 | 15,063（6.7%） | QKV | 图解（弹幕："这一张图就解决了"） |
| [BV17x8jzvEm6](https://www.bilibili.com/video/BV17x8jzvEm6) | 【Transformer】15分钟认识注意力·多头注意力｜数学原理详解 | SKki_ovo | 2025-07 | 15:12 | 86,927 | 3,378 | 6,434（7.4%） | 自注意力、多头 | PPT + 公式 |
| [BV1sN4y1g768](https://www.bilibili.com/video/BV1sN4y1g768) | Transformer的多头注意力（从空间角度解释为什么做多头） | 水论文的程序猿-水导 | 2022-06 | 20:20 | 71,830 | 4,574 | 1,453（2.0%） | 多头 | PPT |
| [BV1zFFTziEdL](https://www.bilibili.com/video/BV1zFFTziEdL) | GPU是如何一步步计算Transformer中的自注意力机制的？ | 向量隐修会 | 2026-02 | 19:44 | 73,846 | 3,728 | 8,752（11.9%） | 自注意力的具体计算 | 逐步图解，带具体数值（弹幕问"为什么这个苍苍对应两个数"） |
| [BV1fX536iExn](https://www.bilibili.com/video/BV1fX536iExn) | 【数学】注意力机制到底在做什么？ | 过拟合青年 | 2026-05 | 10:13 | 45,325 | 1,825 | 3,580（7.9%） | attention | 图解动画 |
| [BV1264y1i7R1](https://www.bilibili.com/video/BV1264y1i7R1) | 64 注意力机制【动手学深度学习v2】 | 跟李沐学AI | 2021-08 | 23:58 | 438,746 | 5,109 | 3,916（0.9%） | attention | 课堂 + 代码 |
| [BV1Np2XB3EXz](https://www.bilibili.com/video/BV1Np2XB3EXz) | NeurIPS 2025最佳论文——千问门控注意力｜三分钟动画讲解 | 祖安ADAS | 2025-12 | 3:22 | 48,163 | 1,921 | 3,211（6.7%） | Gated Attention | 短动画 |
| [BV1ukno6YEsF](https://www.bilibili.com/video/BV1ukno6YEsF) | 100万上下文可能不是你想的那样？MHA、MQA、GQA、MLA、DSA、CSA这些都是啥？ | 轩辕的编程宇宙 | 2026-10 | 17:20 | 77,559 | 2,313 | 2,883（3.7%） | 注意力变体总览 | SVG 动画 |
| [BV1xVwezbEZj](https://www.bilibili.com/video/BV1xVwezbEZj) | MHA、MQA、GQA 到底有什么区别？一期动画彻底讲透 | 算法魔法师 | 2026-03 | 8:17 | 10,219 | 585 | 656（6.4%） | MHA/MQA/GQA | 动画 |
| [BV17CPkeEE5d](https://www.bilibili.com/video/BV17CPkeEE5d) | 【9】MHA、MQA、GQA各种注意力变种机制讲解 | LLM张老师 | 2025-02 | 12:10 | 23,153 | 371 | 831（3.6%） | MHA/MQA/GQA | PPT |
| [BV1EAp4z1EbJ](https://www.bilibili.com/video/BV1EAp4z1EbJ) | 【GQA】【MQA】【KV Cache初探】7分钟从KV Cache的基础原理讲到后续优化 | 东川路第一可爱猫猫虫 | 2025-09 | 7:07 | 15,777 | 619 | 1,442（9.1%） | GQA/MQA | PPT |
| [BV1ZmqpYfEGY](https://www.bilibili.com/video/BV1ZmqpYfEGY) | 【把手弄脏】手写 Group Query Attention，从 MHA→MQA→GQA | 袁朝发 | 2024-12 | 24:16 | 24,765 | 619 | 1,566（6.3%） | GQA | 代码 |
| [BV1GzMUz8Eav](https://www.bilibili.com/video/BV1GzMUz8Eav) | Attention变种GQA、MLA、MQA都有什么区别？终于清晰啦 | ZOMI酱 | 2025-06 | 25:50 | 6,431 | 209 | 198（3.1%） | 注意力变体 | PPT |
| [BV1wVfGYfEq9](https://www.bilibili.com/video/BV1wVfGYfEq9) | 研究两天半，让你完全搞懂DeepSeek多头潜在注意力机制（MLA）的原理与实现 | 偷星九月333 | 2025-01 | 36:07 | 98,256 | 2,711 | 6,987（7.1%） | MLA | 原理 + 代码 |
| [BV1BYXRYWEMj](https://www.bilibili.com/video/BV1BYXRYWEMj) | DeepSeek-v2 MLA 原理讲解 | RethinkFun | 2025-03 | 16:58 | 40,588 | 1,207 | 1,331（3.3%） | MLA | PPT + 公式 |
| [BV1A32yB2EVg](https://www.bilibili.com/video/BV1A32yB2EVg) | [中配]DeepSeek如何重写Transformer [MLA] - Welch Labs | 香蕉配音君（搬运） | 2025-12 | 18:09 | 289 | 10 | 15（5.2%） | MLA | 动画 |

### 1.3 其他基础模块（embedding、位置编码、FFN/激活、归一化、残差）

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV1oNv8BPE2m](https://www.bilibili.com/video/BV1oNv8BPE2m) | 15分钟弄懂Token和Embedding | 隔壁的程序员老王 | 2026-01 | 15:18 | 143,862 | 6,235 | 8,317（5.8%） | token、embedding | 图解 |
| [BV1FjrCBdESo](https://www.bilibili.com/video/BV1FjrCBdESo) | 【硬核】手撕RoPE旋转位置编码推导，嘎嘎简单，通俗易懂！ | 算法魔法师 | 2026-01 | 9:47 | 56,015 | 3,607 | 3,689（6.6%） | RoPE | PPT 推导（UP 在评论里问观众喜欢手写推导还是 PPT） |
| [BV12x42127Pb](https://www.bilibili.com/video/BV12x42127Pb) | 通俗易懂-大模型的关键技术之一：旋转位置编码rope（1） | 望舒同学 | 2024-03 | 5:16 | 53,160 | 1,063 | 1,686（3.2%） | RoPE | PPT + 代码，3 集短系列 |
| [BV1F1421B7iv](https://www.bilibili.com/video/BV1F1421B7iv) | 你还不懂旋转位置编码吗？ | RethinkFun | 2024-05 | 10:17 | 25,223 | 1,583 | 1,601（6.3%） | RoPE | PPT + 公式 |
| [BV1AD421g7hs](https://www.bilibili.com/video/BV1AD421g7hs) | 如何理解Transformer的位置编码，PositionalEncoding详解 | 小黑黑讲AI | 2024-06 | 11:55 | 34,005 | 1,828 | 2,766（8.1%） | 正弦位置编码 | PPT |
| [BV1aLCsBhE7i](https://www.bilibili.com/video/BV1aLCsBhE7i) | 为什么不用1,2,3？深度解密Transformer位置编码，带公式推导！ | 算法魔法师 | 2025-11 | 12:32 | 24,421 | 1,076 | 1,670（6.8%） | 位置编码 | 手写推导 |
| [BV1yGMc6aEU6](https://www.bilibili.com/video/BV1yGMc6aEU6) | 激活函数迭代史：SwiGLU 到底强在哪？居然连作者自己都说不清？ | 算法魔法师 | 2026-07 | 6:47 | 67,175 | 3,194 | 4,839（7.2%） | ReLU→SwiGLU | PPT |
| [BV1RVa86oEcG](https://www.bilibili.com/video/BV1RVa86oEcG) | Transformer 中的 FFN 是什么？从 ReLU、GLU 到 SwiGLU | 向量隐修会 | 2026-09 | 12:52 | 10,165 | 471 | 1,046（10.3%） | FFN | 图解 |
| [BV1JwtW6TE3c](https://www.bilibili.com/video/BV1JwtW6TE3c) | BN 的理论是错的？从 BN→LN→RMSNorm，归一化完整演变史 | 算法魔法师 | 2026-09 | 8:54 | 13,317 | 1,003 | 1,468（11.0%） | LayerNorm/RMSNorm | PPT |
| [BV1yCyQY6EnA](https://www.bilibili.com/video/BV1yCyQY6EnA) | 什么是层归一化LayerNorm，为什么Transformer使用层归一化 | 小黑黑讲AI | 2024-10 | 7:56 | 29,301 | 876 | 1,777（6.1%） | LayerNorm | PPT |
| [BV1LGMw6HEEB](https://www.bilibili.com/video/BV1LGMw6HEEB) | 残差连接：CNN 和 Transformer 的共同捷径 | 谦行AIing | 2026-07 | 33:26 | 19,873 | 700 | 1,146（5.8%） | 残差 | 课程式讲解 |
| [BV1tuwezwEi7](https://www.bilibili.com/video/BV1tuwezwEi7) | 颠覆10年共识！马斯克叹服！Kimi：AttnRes【论文精读】 | Lau博士的云组会 | 2026-03 | 8:30 | 322,705 | 10,524 | 7,973（2.5%） | Attention Residuals | 论文解读口播 |

### 1.4 MoE、ViT、多模态

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV16XDYBXEdb](https://www.bilibili.com/video/BV16XDYBXEdb) | 一个token是怎么穿过MoE的?手撕混合专家模型的前向传播全过程 | 作者武辰 | 2026-04 | 26:49 | 68,967 | 3,539 | 6,822（9.9%） | MoE | 跟着一个 token 逐步推演 + 代码 |
| [BV1QybH6XEuh](https://www.bilibili.com/video/BV1QybH6XEuh) | LLM参数很多，为什么只用一部分？10分钟看懂 MoE 混合专家 | 过拟合青年 | 2026-09 | 10:44 | 20,596 | 602 | 1,175（5.7%） | MoE | 图解动画 |
| [BV1QfaD6mECi](https://www.bilibili.com/video/BV1QfaD6mECi) | MoE（混合专家模型）是什么？ | 向量隐修会 | 2026-10 | 8:49 | 16,741 | 666 | 1,520（9.1%） | MoE | 图解 |
| [BV1vw4m1k78r](https://www.bilibili.com/video/BV1vw4m1k78r) | 什么是混合专家模型（MoE)？ | AI老兵文哲 | 2024-07 | 5:18 | 53,809 | 939 | 1,521（2.8%） | MoE | 短讲解 |
| [BV1gnWdzSEzY](https://www.bilibili.com/video/BV1gnWdzSEzY) | 15分钟认识ViT！【视觉Transformer】 | SKki_ovo | 2025-10 | 15:23 | 148,136 | 6,194 | 11,040（7.5%） | ViT | PPT |
| [BV1Jh411Y7WQ](https://www.bilibili.com/video/BV1Jh411Y7WQ) | 11.1 Vision Transformer(vit)网络详解 | 霹雳吧啦Wz | 2021-06 | 25:26 | 293,724 | 4,092 | 6,275（2.1%） | ViT | PPT |
| [BV15RDtYqE4r](https://www.bilibili.com/video/BV15RDtYqE4r) | VIT（Vision Transformer）深度讲解 | RethinkFun | 2024-11 | 14:52 | 95,975 | 2,168 | 4,617（4.8%） | ViT | PPT |
| [BV1Uu411o7oY](https://www.bilibili.com/video/BV1Uu411o7oY) | VIT模型论文+代码从零详细解读，看不懂来打我 | DASOU讲AI | 2021-10 | 52:42 | 111,805 | 2,799 | 4,385（3.9%） | ViT | 论文 + 代码 |
| [BV177wqzWEo5](https://www.bilibili.com/video/BV177wqzWEo5) | AI浏览器背后的技术原理大拆解｜ViT、MoE、Long Context | 技术蛋老师 | 2026-03 | 13:10 | 1,433,421 | 73,083 | 15,932（1.1%） | ViT/MoE/长上下文 | 动画科普 |

### 1.5 线性注意力、GDN、KDA、Mamba

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV1f8sdziERA](https://www.bilibili.com/video/BV1f8sdziERA) | 闭关两周半，完全从零开始实现Qwen3-Next模型（线性注意力GatedDeltaNet） | 偷星九月333 | 2025-10 | 53:23 | 55,582 | 1,884 | 4,509（8.1%） | GDN | 原理 + 代码复现 |
| [BV1PXgV6rEMu](https://www.bilibili.com/video/BV1PXgV6rEMu) | Kimi K3 KDA (1): 记忆矩阵的基本原理 | 向量隐修会 | 2026-08 | 17:35 | 22,529 | 967 | 2,533（11.2%） | KDA/线性注意力 | 图解（"记忆矩阵"视角） |
| [BV1Pg5JzEEad](https://www.bilibili.com/video/BV1Pg5JzEEad) | [FAI] MIT 杨松琳｜可扩展线性RNN的进展：DeltaNet及其变体 | FAI-Seminar | 2025-04 | 1h55m | 26,487 | 525 | 846（3.2%） | DeltaNet | 学术报告 |
| [BV1pM3b6SEXC](https://www.bilibili.com/video/BV1pM3b6SEXC) | 【中文配音】DeltaNet 超越Softmax：注意力机制的未来 | 狡猾的哈基（搬运） | 2026-07 | 28:47 | 6,177 | 224 | 631（10.2%） | DeltaNet | 动画 |
| [BV18QME6fEEQ](https://www.bilibili.com/video/BV18QME6fEEQ) | Qwen3.5 线性注意力机制三讲：从 KV Cache 到 Gated DeltaNet | 明木余 | 2026-07 | 45:52 | 6,472 | 133 | 270（4.2%） | GDN | PPT，3P |
| [BV1NbjMzWEEV](https://www.bilibili.com/video/BV1NbjMzWEEV) | [动画] Mamba 原理解析 | NeuroHacks（搬运） | 2025-05 | 31:51 | 70,697 | 1,879 | 4,499（6.4%） | Mamba | 动画（从线性 RNN 角度讲，不用 SSM 理论） |
| [BV1saNbzQEVv](https://www.bilibili.com/video/BV1saNbzQEVv) | Mamba模型最强讲解，B站最新版！0基础易学，动画解释Mamba原理！ | 芝士好猫meme | 2025-06 | 4h19m | 985,430 | 39,600 | 3,165（0.3%） | Mamba | 合集。播放近百万，评论只有 39 条，疑似非自然流量，不作参考 |

### 1.6 稀疏注意力与长上下文（DSA / NSA / CSA / SWA）

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV1iynyzXEKx](https://www.bilibili.com/video/BV1iynyzXEKx) | 【DSA】10分钟看懂最新发布的DeepSeek稀疏注意力新技术 | 东川路第一可爱猫猫虫 | 2025-09 | 11:40 | 18,789 | 549 | 988（5.3%） | DSA | PPT |
| [BV1MQSvBuEbb](https://www.bilibili.com/video/BV1MQSvBuEbb) | 练习两天半，完全从零开始实现DeepSeek Sparse Attention（DSA） | 偷星九月333 | 2025-11 | 27:45 | 15,898 | 418 | 860（5.4%） | DSA | 原理 + 代码 |
| [BV1YXAsesEAJ](https://www.bilibili.com/video/BV1YXAsesEAJ) | 全网首发！DeepSeek NSA: Native Sparse Attention 最通俗讲解 | 懂点AI的H先生 | 2025-02 | 25:08 | 12,606 | 417 | 640（5.1%） | NSA | PPT |
| [BV1Y9WM6rE16](https://www.bilibili.com/video/BV1Y9WM6rE16) | DeepSeek怎样找回长文本里的伏笔？｜图解稀疏注意力 | 过拟合青年 | 2026-11 | 15:21 | 2,576 | 121 | 200（7.8%） | NSA/DSA | 图解，用番剧伏笔做比喻 |
| [BV1svo1BjEB4](https://www.bilibili.com/video/BV1svo1BjEB4) | 练习两天半，从零实现DeepSeek V4 CSA&HCA模块 | 偷星九月333 | 2026-04 | 21:59 | 29,230 | 610 | 1,306（4.5%） | CSA/HCA | 原理 + 代码 |
| [BV1qMhy6eEMT](https://www.bilibili.com/video/BV1qMhy6eEMT) | DeepSeek V4.1 Flash 深度拆解：从架构到计算，讲透 CSA2 | 向量隐修会 | 2026-09 | 43:02 | 9,817 | 363 | 738（7.5%） | CSA2、SWA | 图解 |
| [BV1BY4o6cEXE](https://www.bilibili.com/video/BV1BY4o6cEXE) | 1M上下文的秘密 Sparse Attention, GQA, KV Cache | 隔壁的程序员老王 | 2026-09 | 11:20 | 32,213 | 1,245 | 1,288（4.0%） | 长上下文 | 图解 |
| [BV1Ds4h66EE7](https://www.bilibili.com/video/BV1Ds4h66EE7) | 大模型写一个字，为什么不用把前面十万行重算一遍？KV Cache 到 MLA、DSA、KDA、CSA2 全梳理 | 划水的青蛙OwO | 2026-11 | 19:10 | 26,671 | 239 | 238（0.9%） | KV 压缩全景 | 按问题分章（存储/读取/摘要/复用） |

### 1.7 模型解读（DeepSeek / Qwen / Kimi）

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV1rpovBCEGH](https://www.bilibili.com/video/BV1rpovBCEGH) | 【闪客】深入解读 DeepSeek V1~V4！男女老少都听得懂～ | 飞天闪客 | 2026-04 | 11:38 | 224,369 | 14,057 | 11,023（4.9%） | DeepSeek 演进 | 手绘风 PPT 动画 |
| [BV1cV93YGEoy](https://www.bilibili.com/video/BV1cV93YGEoy) | 万字科普DeepSeek R1底层原理，DeepSeek是从0到1的创新吗？ | 新石器公园 | 2025-02 | 27:01 | 610,463 | 27,023 | 17,434（2.9%） | DeepSeek R1 | 科普口播 |
| [BV18zcme1ELC](https://www.bilibili.com/video/BV18zcme1ELC) | deepseek V3 全网最硬核解读一 MTP与专家负载均衡 | 学车辆的算法工程师 | 2025-01 | 41:57 | 68,150 | 1,939 | 5,440（8.0%） | DeepSeek V3 | 论文解读 |
| [BV1VpMB6nEvH](https://www.bilibili.com/video/BV1VpMB6nEvH) | [LLM Architect] 12 Kimi K3 架构初步，张量计算视角，KDA，MLA，Latent MoE | 五道口纳什 | 2026-08 | 32:40 | 50,248 | 4,142 | 4,669（9.3%） | Kimi K3 | 张量形状图 + 技术报告（简介说"本期无 code"） |
| [BV1PrgX6HEdg](https://www.bilibili.com/video/BV1PrgX6HEdg) | KIMI K3的三个核心架构：KDA、Attention Residuals和Stable LatentMoE | 偷星九月333 | 2026-07 | 12:31 | 8,581 | 305 | 567（6.6%） | Kimi K3 | 原理讲解 |
| [BV1pSZZB7EjM](https://www.bilibili.com/video/BV1pSZZB7EjM) | 【B站首发】Qwen3.5 核心技术详解：稀疏 MoE / 混合注意力 / 多模态一次讲透！ | 卢菁博士 | 2026-02 | 29:39 | 12,190 | 202 | 402（3.3%） | Qwen3.5 | 课程 PPT |
| [BV1vg4y1J7AM](https://www.bilibili.com/video/BV1vg4y1J7AM) | 【通义大模型】逐行拆解Qwen3底层魔改架构！ | AI大模型课堂-卢菁老师 | 2023-03 | 37:00 | 475,989 | 9,080 | 2,828（0.6%） | Qwen3 | 发布于 2023-03，早于 Qwen3，标题疑似后改，不作参考 |

### 1.8 推理工程（KV Cache、FlashAttention、PagedAttention、RadixAttention、HiCache、量化）

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV1kx4y1x7bu](https://www.bilibili.com/video/BV1kx4y1x7bu) | 怎么加快大模型推理？10分钟学懂VLLM内部原理，KV Cache，PageAttention | RethinkFun | 2024-07 | 12:08 | 146,928 | 3,980 | 7,124（4.8%） | KV Cache、PagedAttention | PPT 图解 |
| [BV1UT421k7rA](https://www.bilibili.com/video/BV1UT421k7rA) | Flash Attention 为什么那么快？原理讲解 | RethinkFun | 2024-07 | 17:34 | 116,686 | 4,352 | 7,945（6.8%） | FlashAttention | PPT 图解 + 公式 |
| [BV1fcaN6fENi](https://www.bilibili.com/video/BV1fcaN6fENi) | 到底什么是KV Cache，为啥不是QKV Cache，一个动画彻底搞懂！ | 轩辕的编程宇宙 | 2026-09 | 12:49 | 71,326 | 2,710 | 4,101（5.7%） | KV Cache | SVG 动画 |
| [BV17CPkeEEzk](https://www.bilibili.com/video/BV17CPkeEEzk) | 【8】KV Cache 原理讲解 | LLM张老师 | 2025-02 | 24:21 | 104,684 | 2,362 | 6,827（6.5%） | KV Cache | PPT |
| [BV1SmrSBfEg6](https://www.bilibili.com/video/BV1SmrSBfEg6) | 什么是KV Cache？为什么它能加快模型推理速度？ | 向量隐修会 | 2026-01 | 12:28 | 42,081 | 1,346 | 2,771（6.6%） | KV Cache | 图解 |
| [BV1keLp6GERQ](https://www.bilibili.com/video/BV1keLp6GERQ) | 什么是缓存命中？8分钟说清楚KVCache与Prompt Cache | 费曼学徒冬瓜 | 2026-05 | 7:36 | 102,789 | 2,587 | 3,443（3.3%） | KV Cache、前缀缓存 | 从时事切入的图解 |
| [BV1irPTzGEhG](https://www.bilibili.com/video/BV1irPTzGEhG) | 什么是FlashAttention？为什么它能大大减少显存的需要并加快速度？ | 向量隐修会 | 2026-03 | 33:33 | 33,873 | 1,195 | 2,277（6.7%） | FlashAttention | 图解 + 例子 |
| [BV1vKzuBmEWk](https://www.bilibili.com/video/BV1vKzuBmEWk) | 什么是PagedAttention？为什么它能提高GPU显存的使用效率？ | 向量隐修会 | 2026-01 | 13:02 | 15,364 | 479 | 964（6.3%） | PagedAttention | 图解 |
| [BV1dTHN6bEpj](https://www.bilibili.com/video/BV1dTHN6bEpj) | 图解大模型推理服务：从 vLLM 到 llm-d | 过拟合青年 | 2026-10 | 12:51 | 13,709 | 722 | 1,066（7.8%） | 连续批处理、分页、前缀复用、路由 | 图解，跟着三条请求走 |
| [BV18Tb2zKEA1](https://www.bilibili.com/video/BV18Tb2zKEA1) | SGLang高效推理｜KV 缓存复用 Radix Attention 原理介绍 | AI老马啊 | 2025-07 | 14:45 | 6,178 | 116 | 294（4.8%） | RadixAttention | PPT |
| [BV1e9h969EJk](https://www.bilibili.com/video/BV1e9h969EJk) | SGLang的核心注意力机制 RadixAttention | 张司机在路上 | 2026-09 | 11:30 | 2,348 | 79 | 143（6.1%） | RadixAttention | PPT（推断） |
| [BV1Wd486hEnn](https://www.bilibili.com/video/BV1Wd486hEnn) | 《从零手搓SGLang》第二部分：KV Cache，连续批处理，RadixAttention，投机解码一次讲透 | SGLang_Official | 2026-11 | 36:29 | 3,996 | 174 | 420（10.5%） | 推理引擎 | 源码讲解 |
| [BV1n99MBoEEq](https://www.bilibili.com/video/BV1n99MBoEEq) | SGLang HiCache用基数树管理KV缓存——推理首Token延迟降低80% | DeeparchWorks | 2026-04 | 9:30 | 1,044 | 16 | 88（8.4%） | HiCache | 讲解 |
| [BV1SJnH6hEqQ](https://www.bilibili.com/video/BV1SJnH6hEqQ) | DeepSeek 推理为什么这么便宜？答案是 KV cache：RadixAttention、HiCache 与 3FS | SGLang-Decoded | 2026-10 | 7:25 | 424 | 14 | 24（5.7%） | HiCache | 讲解，用具体数字（每 token 128 KiB） |
| [BV12ExE6AEDv](https://www.bilibili.com/video/BV12ExE6AEDv) | SGLang Hicache技术解读 | 秀天人 | 2026-10 | 9:43 | 144 | 6 | 10（6.9%） | HiCache | 讲解 |
| [BV1aq7P6LEp6](https://www.bilibili.com/video/BV1aq7P6LEp6) | 大模型中的数值格式：FP32、FP16、BF16、FP8、INT8、INT4是什么？ | 向量隐修会 | 2026-06 | 14:25 | 30,592 | 1,068 | 2,513（8.2%） | 数值格式、量化 | 图解 |
| [BV1AFpB6TE3o](https://www.bilibili.com/video/BV1AFpB6TE3o) | 模型压到4bit之后，究竟丢掉了什么？ | 过拟合青年 | 2026-10 | 7:46 | 41,503 | 1,009 | 1,192（2.9%） | 量化 | 图解，演示同一组权重量化前后 |
| [BV1EE42157Ms](https://www.bilibili.com/video/BV1EE42157Ms) | 模型量化一：量化基础 对称量化 非对称量化 | RethinkFun | 2024-04 | 10:35 | 27,843 | 632 | 1,242（4.5%） | 量化 | PPT |

### 1.9 投机解码、MTP

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV18E3u63EdR](https://www.bilibili.com/video/BV18E3u63EdR) | vLLM小课堂（十二）：DSpark，当下最强投机解码详解 | vllm_project | 2026-07 | 1h12m | 10,691 | 304 | 708（6.6%） | 投机解码 | PPT 讲座 |
| [BV1JEMy67Evx](https://www.bilibili.com/video/BV1JEMy67Evx) | 为什么DeepSeek的DSpark可以加速推理？推测解码的基本原理 | 向量隐修会 | 2026-08 | 38:44 | 8,613 | 287 | 539（6.3%） | 投机解码 | 图解 |
| [BV1Vt3QzLEQ1](https://www.bilibili.com/video/BV1Vt3QzLEQ1) | [LLM 原理] 高效推理 Speculative Decoding 投机探测采样 | 五道口纳什 | 2025-07 | 7:39 | 4,894 | 121 | 209（4.3%） | 投机解码 | 代码 notebook |
| [BV1oxMy6kE2e](https://www.bilibili.com/video/BV1oxMy6kE2e) | 大模型凭空提速 2‑3 倍，还零精度损失？投机解码讲透 | 算法魔法师 | 2026-08 | 8:16 | 4,636 | 158 | 166（3.6%） | 投机解码 | PPT |
| [BV1zV5i6gEZT](https://www.bilibili.com/video/BV1zV5i6gEZT) | (1) 从0理解投机解码：拒绝采样、MTP、自投机、树形投机 | 海安雪 | 2026-05 | 22:01 | 3,399 | 130 | 241（7.1%） | 投机解码 | 讲解 |
| [BV1jA9HYfEAC](https://www.bilibili.com/video/BV1jA9HYfEAC) | DeepSeek-v3原理讲解多token预测 MTP | RethinkFun | 2025-03 | 14:56 | 22,798 | 503 | 431（1.9%） | MTP | PPT |
| [BV1ZyoXBHEp3](https://www.bilibili.com/video/BV1ZyoXBHEp3) | 离谱，Qwen3.6 27B生成速度飙到184t/s，我是怎么做到的？ | 小天fotos | 2026-04 | 18:10 | 156,926 | 3,198 | 5,259（3.4%） | 本地加速实测 | 实测演示（"投机解码"按播放排第一的视频，讲的不是原理） |

### 1.10 训练与后训练（反向传播、PPO/RLHF、DPO、GRPO）

| 链接 | 标题 | UP 主 | 发布 | 时长 | 播放 | 点赞 | 收藏 | 主题 | 讲法 |
|---|---|---|---|---|---|---|---|---|---|
| [BV16x411V7Qg](https://www.bilibili.com/video/BV16x411V7Qg) | 【官方双语】深度学习之反向传播算法 上/下 | 3Blue1Brown | 2017-11 | 24:12 | 565,705 | 12,512 | 17,720（3.1%） | 反向传播 | 数学动画 |
| [BV1Zg411T71b](https://www.bilibili.com/video/BV1Zg411T71b) | 如何理解"梯度下降法"？什么是"反向传播"？ | 王木头学科学 | 2021-07 | 49:48 | 187,997 | 8,991 | 6,055（3.2%） | 反向传播 | 直观 + 数学推导 |
| [BV1FP411j7oW](https://www.bilibili.com/video/BV1FP411j7oW) | 学习分享一年，对神经网络的理解全都在这40分钟里了 | 王木头学科学 | 2022-08 | 43:18 | 223,067 | 12,514 | 15,031（6.7%） | 神经网络总览 | 推导讲解 |
| [BV1Lg5T6SEmP](https://www.bilibili.com/video/BV1Lg5T6SEmP) | 反向传播：海量参数的神经网络如何训练 | 谦行AIing | 2026-05 | 35:47 | 42,023 | 1,766 | 2,960（7.0%） | 反向传播 | 公司"逐层追责"类比 + 手算 + PyTorch |
| [BV1iz421h7gb](https://www.bilibili.com/video/BV1iz421h7gb) | 零基础学习强化学习算法：ppo | RethinkFun | 2024-06 | 31:01 | 304,102 | 8,935 | 15,215（5.0%） | PPO | PPT + 公式推导 |
| [BV1GF4m1L7Nt](https://www.bilibili.com/video/BV1GF4m1L7Nt) | DPO (Direct Preference Optimization) 算法讲解 | RethinkFun | 2024-03 | 14:16 | 61,557 | 1,284 | 2,111（3.4%） | DPO | 公式推导 |
| [BV1enQLYKEA5](https://www.bilibili.com/video/BV1enQLYKEA5) | DeepSeek-GRPO | RethinkFun | 2025-03 | 18:02 | 40,845 | 1,006 | 1,224（3.0%） | GRPO | 公式推导 |
| [BV1EEP6zTEWu](https://www.bilibili.com/video/BV1EEP6zTEWu) | 【GRPO】零基础也能看懂的GRPO算法 | 东川路第一可爱猫猫虫 | 2026-03 | 17:27 | 33,524 | 1,025 | 2,108（6.3%） | GRPO | PPT |
| [BV15cZYYvEhz](https://www.bilibili.com/video/BV15cZYYvEhz) | 【大白话04】一文理清强化学习PPO和GRPO算法流程｜原理图解 | 吃花椒的麦 | 2025-03 | 21:21 | 74,652 | 1,700 | 3,452（4.6%） | PPO/GRPO | 流程图解 |
| [BV1pXA5eyEEg](https://www.bilibili.com/video/BV1pXA5eyEEg) | [LLM+RL] 理解 GRPO 公式原理及 TRL GrpoTrainer 代码实现 | 五道口纳什 | 2025-02 | 48:42 | 63,883 | 1,176 | 3,070（4.8%） | GRPO | 公式 + 代码 |
| [BV1HMm2BnEos](https://www.bilibili.com/video/BV1HMm2BnEos) | 【GRPO算法】深挖DeepSeek成名作，从源头理解"稀疏奖励"之精髓 | 梗直哥丶 | 2025-12 | 6:15 | 34,603 | 1,171 | 1,953（5.6%） | GRPO | 动画 |
| [BV18uNWeXE1t](https://www.bilibili.com/video/BV18uNWeXE1t) | 练习两天半，从零实现DeepSeek-R1（基于Qwen2.5-0.5B和规则奖励模型，GRPO） | 偷星九月333 | 2025-02 | 39:15 | 114,571 | 3,175 | 9,470（8.3%） | GRPO 复现 | 原理 + 代码 |

---

## 2. 受欢迎讲法的共同点

下面每条都写了具体做法和证据。"受欢迎"看两个指标：播放量反映能否吸引人点进来，收藏/播放和"终于懂了"类弹幕反映看完是否真的有收获。两者经常不一致：闪客"数手指"有 553 万播放，收藏/播放只有 0.3%；作者武辰的"逐行调试"只有 7.5 万播放，收藏/播放却有 14.4%。

### 2.1 从观众已经会的东西起步，避开生物神经元类比

- **做法**：飞天闪客把神经网络讲成"拟合一个函数"（分 P 依次是：从函数到神经网络、计算参数、调教方法、从矩阵到 CNN、从词嵌入到 RNN、Transformer），最后才到 Transformer。王木头从"编解码"和"词嵌入"讲起，用线性变换和坐标系解释注意力。
- **证据**：
  - 闪客《从函数到神经网络》热评第 3（287 赞）："所有的以大白话方式讲神经网络原理的，这个排第一，断崖式领先其他大白话博主……是这个主题只有这个博主用大白话讲清楚了。"
  - 同一合集的弹幕：P1 6:24 "别的博主都是拿生物神经元作类比的，所以我一直没懂这一块"；P1 4:57 "之前一直没明白激活函数的意义，现在一下子明了"。
  - 王木头 Transformer 收藏/播放 8.8%，在 30 万播放以上的原创视频里最高（搬运的 Karpathy 三个半小时讲座是 13.0%）。弹幕 5:52–10:39 集中出现"woc通透""恍然大悟""我终于理解那个码了""醍醐灌顶"。热评第 2（372 赞）："这个up有自己的理解和见解……对线性代数的理解很到位，比书本强多了。"
  - 3B1B 反向传播热评第 1（735 赞）："看《深度学习》没看懂……突然发现，这个'反向传播算法'我们其实早就在高数课上就学过了！"楼中楼（18 赞）："这是从数学逻辑上理解反向传播，但是3b1b是在形象理解上解释反向传播的合理性。"

### 2.2 用几何画面解释"为什么点积能表示相关"，比只给公式有效

- **做法**：3B1B 第 5 章用"德国 − 日本 + 寿司 = ?"演示词向量的方向含义（简介原文）。第 6 章用"塔""Harry""一个毛茸茸的蓝色生物漫步于葱郁的森林"说明上下文怎样移动一个词的向量。第 7 章把 MLP 的升维和降维画成"先问一个问题，再加上一个方向"（这一点来自原视频内容，不是评论数据）。
- **证据**：
  - 3B1B 第 5 章，热评"吴恩达+李宏毅+李沐+3B1B……"下的楼中楼（136 赞）："我今天看了3B1B对 token相似度计算的直觉原理，终于懂了。不用图形化理解，光看公式，根本理解不了为什么这样做。"
  - 第 6 章热评（2,344 赞）："3b1b为什么是神，首先是犯下了讲不明白课之罪的大学教授（）……深度学习全靠3b1b和各路油管大佬吊着。"热评（590 赞）："早两天发这视频我就不用给学生们讲attention和transformer了。"
  - 第 7 章弹幕 12:43："真的牛逼……终于搞懂升维和降维到底分别在做啥了"；13:22 "恍然大悟"；13:33 "豁然开朗"。
  - 第 6 章弹幕 8:14 有观众自己总结出关键点："朴素的理解两个词的注意力可能会理解为计算是两个词嵌入的直接的相似度，但是其实是计算两个词分别在QK空间上的投影的相似度，因为如果不这么做，那么两个一样的词永远最相似。"说明画面讲到了，但视频没有把这个对比点明。

### 2.3 用一个具体输入从头算到尾（"一个 token 是怎么穿过 X 的"）

- **做法**：选一句真实的话或几个具体数字，把每一步的矩阵形状和数值都摆出来。作者武辰跟着一个 token 走完 MoE 的 gate、专家前向和加权合并。向量隐修会用一句中文逐步演示 GPU 怎么算自注意力（弹幕问"为什么这个苍苍对应两个数"，推断例句是诗句）。StatQuest 用小矩阵手算 Transformer。
- **证据**：
  - 这一类的收藏/播放比都在 9% 以上：向量隐修会 GPU 计算自注意力 11.9%，作者武辰 MoE 9.9%，StatQuest 9.6%，五道口纳什 Kimi K3 张量视角 9.3%。本表 123 条的中位数是 5.6%。
  - 向量隐修会 GPU 视频热评第 1（94 赞）："感觉讲的比3blue1brown都清楚"。热评第 2（77 赞）："这个非常适合知道了attention怎么算 但是只会用pytorch的人去理解gpu是怎么算的观众"。
  - 作者武辰 MoE 视频热评（98 赞）是观众自发整理的时间轴"课代表"，说明观众会反复回看具体步骤。
  - KV Cache 的困惑在评论区靠具体例子才讲通（见 3.5）：向量隐修会 KV Cache 视频的楼中楼（53 赞）用"床前明 → 月"演示为什么不缓存 Q。

### 2.4 标题和章节用问题来写，答案落在"为什么"

- **做法**：轩辕"到底什么是KV Cache，为啥不是QKV Cache"；向量隐修会全部用"什么是 X？为什么它能 Y？"；算法魔法师"为什么不用1,2,3？"；闪客"为啥所有AI都数不清手指？"。
- **证据**：
  - 闪客"数手指"用一个日常可见的怪现象切入，讲到 ViT 和多模态，播放 553 万，是他第二高的 LLM 视频（148 万）的 3.7 倍。但收藏/播放只有 0.3%，靠话题吸引人点进来，不等于学到东西。
  - 向量隐修会的系列（大多用问题式标题）收藏/播放稳定在 6.3%~11.9%（KV Cache 6.6%、PagedAttention 6.3%、FlashAttention 6.7%、FFN 10.3%、数值格式 8.2%、MoE 9.1%、KDA 11.2%）。
  - 轩辕在自己的 KV Cache 视频下用问题考观众："[嗑瓜子]是吗，那我抽查一下作业：Q为啥不缓存？"（11 赞），观众回复作答。问题式结构天然适合做交互小测。

### 2.5 先讲要解决的问题和约束，再讲方案

- **做法**：闪客新版 Transformer 的第一章叫"定义问题，你可是个架构师哦"，让观众站在设计者的位置。闪客 DeepSeek V1~V4 用"显卡不够"这条主线把 MLA、MoE、稀疏注意力串起来。
- **证据**：
  - 闪客 DeepSeek 热评第 1（587 赞）："从V1到V4，歪歪斜斜的每页上都写着'模型压缩'几个字……才从字缝里看出来，满本上都写着两个字'没卡'"。观众抓住了主线。
  - 闪客新版弹幕 P5 4:08："作者一直在强调，我们不需要注意这个矩阵是怎么来的，而是应该将注意力放在它到底为什么这样，这样在解决什么问题上。"
  - 反例：霹雳吧啦Wz 的 ViT 视频热评（65 赞）："过程讲的很详细，但每个部分设计的动机，优势都没有涉及……很难学透并迁移。"
  - RethinkFun GRPO 热评（23 赞）的建议："如果在开始和结束的时候分别用几句话总结，之前有什么缺陷，怎么改的，改了之后有什么好处，听起来会更明晰。"

### 2.6 用平实甚至自嘲的话给概念"降级"

- **做法**：闪客的分 P 标题是"Attention注意力，就是个加权求和的破玩意""FFN前馈神经网络，这才是卡住你的关键""模型训练，就这样就就就训练出来了？"，另一个系列叫"你管这破玩意叫 X"。过拟合青年用"一杯奶茶教会你什么是向量""矩阵到底在干什么？从揉面团到降维打击"。
- **证据**：闪客的合集热评（1,614 赞）是观众搬来的整套笔记，楼中楼有 100 赞的"666"和大量"求笔记"。轻松的语气没有妨碍观众把它当作正经学习材料。这一点符合用户"不想让读者觉得在学严肃的东西"的要求。

### 2.7 讲到硬件和存储层级，"为什么快"才讲得通

- **证据**：
  - RethinkFun FlashAttention 热评第 1（374 赞）："我哭了。。研究了多少个晚上的知乎，不如这10多分钟的视频。。。"楼中楼（10 赞）："其实关键点就是分块乘以那个系数"；另一条（5 赞）："快的原因是可以把原先只能放在HBM里运行的计算（矩阵比较大）放到SRAM中（分块成小矩阵），后者从硬件上是性能更好的。"
  - 同一视频热评（96 赞）自己去查"HBM是啥"。说明视频默认观众知道 HBM/SRAM，这一步需要补。

### 2.8 动手跑和调试一个小模型

- **证据**：
  - 作者武辰《逐行调试一个小模型》收藏/播放 14.4%，本表最高。热评第 1（246 赞）："很认同这个方法，我摸索了好久才明白这个方法才是最直接理解模型底层实现的最佳途径。"楼中楼（8 赞）："我其实很好奇不用这种debug的人是怎么理解代码，理解模型的，尤其深度学习张量变来变去的。"
  - "练习两天半，从零实现 X"系列（偷星九月333）在新架构话题上反而是播放最高的一类：MLA 98k、R1/GRPO 115k、Qwen3-Next 56k、CSA 29k，收藏/播放 4.5%~8.3%。
  - 闪客新版弹幕 P6 3:17："听不懂正常，有点浅，可以找找有没有从头做小模型的，跟着来一遍。"
  - 网站可以把"可单步执行的小模型"做成核心交互，这是视频做不到、观众又明确想要的。

### 2.9 手工制作、没有 AI 味，是观众主动夸的点

- 闪客 DeepSeek 热评第 2（414 赞）："在普遍用AI搜集资料、成稿、生图的年代，仍然用古法阅读和古法PPT绘图的方式制作出了如此高质的视频。"热评第 3（367 赞）："真是极少数硬核的up！现在的AI圈真的跟营销号一样。"
- 隔壁的程序员老王 1M 上下文视频热评（47 赞）："老王这期视频，文稿的ai味很淡啊"，UP 回复（26 赞）"坚持古法手搓文稿"。
- 过拟合青年的视频下有观众质疑 UP 的回复"你这是GPT回答的吧？语气和用语习惯几乎一样"。观众对 AI 生成的文字很敏感。

### 2.10 让观众控制节奏、可以反复看

- 3B1B 第 6 章弹幕 1:32："少有的1.0倍速度有点跟不上，换0.75倍~"；0:10 "第一遍没看懂，出去自己整理一遍后，再刷一次"；0:03 "看了3遍终于懂了"。
- 王木头 Transformer 弹幕 13:29："看了三遍终于懂了"。
- 交互网页让读者自己控制每一步的前进和回退，正好对应这个需求。

---

## 3. 观众仍然困惑或吐槽的地方

每条先写观众卡在哪，再写证据，最后写网站应该讲清什么。评论写点赞数，弹幕写视频内时间点。

### 3.1 Q、K、V 各是什么，为什么要三个矩阵

- 蘅芜仙菌 QKV 视频热评（76 赞）："我差一点就看懂了，前半部分说得很棒，到Q、K、V是同一个矩阵后，后面就一笔带过了？为啥就成了自注意模型了，自注意模型的意义呢"。楼中楼（7 赞）："说 Q K V 是一个矩阵准确吗？还是说 Q K V 源于一个输入向量更准确呢？"
- 同视频弹幕 3:35："为什么有些地方说自注意力的KQV是同源的，但不是相同的"；3:56 "X转换空间后为什么能更加专注注意力的学习？"
- 3B1B 第 6 章弹幕 7:53："这个K矩阵的意思这里实在没说清楚"；7:59 "key翻译成'答案'会不会更好一点？"；8:33 "为什么不用向量差的模长来描述'相近程度'呢？"；9:12 "为什么都用点积了却不用夹角？"；9:21 "为什么这个矩阵不对称"。
- **网站要讲清**：同一个 x 经过三个不同投影；如果不做投影直接用 x·x，同一个词永远和自己最相似（2.2 引用的 3B1B 第 6 章 8:14 弹幕已经点到）；注意力矩阵为什么不对称；为什么用点积而不用距离或夹角。

### 3.2 维度和形状：为什么是 128 维、197×768、"切成 8 份"

- 3B1B 第 6 章弹幕 4:59："为什么嵌入向量这么高维？"；6:39 "为啥比嵌入向量小很多？比如论文里不都是512维码"；6:45、6:46、6:53 连续三条问"为什么query是128维"。
- SKki_ovo ViT 视频楼中楼（4 赞）："9:39 大佬们请问为什么是197个768维呀，不应该是196个769维吗"；弹幕 11:43 "到底是为什么得到的256的？"。
- 水导多头注意力热评第 1（62 赞）："词向量X矩阵应该不是被'切分'成了8块，而是在与Wq矩阵点积后又与另外8个矩阵点积"。楼中楼（9 赞）："看视频确实有这个疑惑……对博主来说可能是等价的，但对观者来说……这种前后不一就很迷惑"。楼中楼（11 赞）："好多地方都说是把512切成8份，会让人误以为是把一个512维的向量直接切割，实际上应该是……经过8次线性变换"。另一条热评（32 赞）："我是研究自然语言的，根本没有讲清楚。"
- SKki_ovo 多头视频弹幕 13:37："为什么乘上wo"；13:07 "明明是矩阵相乘，为什么叫点积注意力啊"。
- **网站要讲清**：每一步都显示张量形状，并且让读者能悬停查看；"多头 = 一次大投影再 reshape"与"8 个小投影"等价，画出两种看法；输出投影 W_O 的作用；CLS token 为什么让 196 变成 197。

### 3.3 注意力算完以后，模型到底怎么得到下一个词

- 闪客新版弹幕 P4 3:30："一顿学attention，学完之后知道结果是一个注意力矩阵，但是最终对于ai是如何预测下一个词的原理还是没懂。"
- 3B1B 第 5 章 1:42–5:56 有 10 条不同的弹幕问同一件事："为啥不选择最大概率的land?""为什么他生成的不是概率最高的那个？""那为什么不直接每次都选概率最大的单词"。
- LLM张老师 KV Cache 弹幕 9:01："为什么这里可以直接得到token? 不是要首先把头拼起来，过MLP才能到词表吗"。轩辕 KV Cache 弹幕 5:10："这里第一层FFN的输出是第二层的输入，没理解"。
- 3B1B 第 5 章弹幕 13:23："既然初始是随机的，那为什么还要准备一个预设的词矩阵呢？"（embedding 是学出来的还是给定的）
- **网站要讲清**：从最后一层的最后一个位置到 logits、softmax、采样的完整链路；温度和 top-p 怎样改变选择（适合做滑块）；层与层之间传的是同一形状的残差流。

### 3.4 位置编码：为什么需要、为什么旋转、加在哪

- DASOU 弹幕 P2 5:42："不理解这个位置编码到底是在干嘛。变换矩阵本来不就是，初始向量顺序不同，变换矩阵长得就不一样。"（观众没意识到注意力对输入顺序是置换等变的。望舒 RoPE 视频的热评（5 赞）用"打乱 X 的顺序等价于左乘置换矩阵"解释了这一点。）
- 望舒 RoPE 视频楼中楼（4 赞）："旋转位置编码是只在第一个attention上作用，还是每个attention都运用呀"，回复"glm是第一个，llama是每个"。
- 算法魔法师 RoPE 热评（110 赞）引用苏剑林："核心就是为了数学上更优雅，消除了干涉项。实验后发现各方面和原先差不多。后来大家在更长文本下跑更优秀，就推广开了。"观众想知道"为什么是旋转"的真实动机。
- RethinkFun RoPE 热评（11 赞）：HuggingFace 的 `rotate_half` 是前后两半配对，论文是相邻两维配对，"这两种方法在数学上被认为是等价"，但让人困惑。另一条（17 赞）指出视频里的三角公式写错了符号。
- SKki_ovo ViT 弹幕 11:07、11:13："为什么位置编码也要可学习，难道是练出来的吗"。
- **网站要讲清**：先演示"不加位置信息时打乱词序，注意力输出只是跟着重排"；再演示 RoPE 让 q·k 只依赖相对位置；用可拖动的二维旋转说明每对维度转多少角度；说明实现里的两种配对方式等价。

### 3.5 KV Cache：缓存的是什么，为什么不缓存 Q

- 这是评论区分歧最大的一个点。LLM张老师 KV Cache 热评（93 赞）："只需要缓存k和v矩阵，不用缓存q·k矩阵"；另一条热评（66 赞）却说"kV cache，简单说就是复用之前之前 token 的 qk.t 的结果"，楼中楼（4 赞）："确实，这里博主并没有说清楚。缓存是只缓存k v。还是缓存k，v还有……q和k的点积。"
- 向量隐修会 KV Cache 热评（35 赞）："q矩阵不存吗……不存的意思是它用不着还是必须重新算"，楼中楼（5 赞）："教程具有迷惑性，Q只算最后一个。"
- 弹幕：LLM张老师 7:03 "推理为什么要mask啊"；11:31 "那为啥不叫qk cach"；12:07 "token为什么不用算了，缓存了 你也得乘一次亚"。
- 划水的青蛙视频评论（0 赞）："关于kvcache，这个是模型设计好的能力？还是推理框架能力？"
- RethinkFun vLLM 热评（96 赞）："up讲清楚了vllm可以节省缓存。但我没想明白vllm是怎么加速的"，楼中楼（28 赞）用"时延 vs 吞吐"解释。
- **网站要讲清**：prefill 和 decode 两个阶段并排对比；decode 时只有新 token 有 Q，旧 token 的 K/V 不再变；省掉的计算量和多占的显存都给出数字；KV Cache 属于推理实现，模型结构（GQA/MLA）决定它的大小；显存省下来后，吞吐提升靠的是把更多请求放进同一批。

### 3.6 FlashAttention：分块顺序和 online softmax 的修正

- RethinkFun FlashAttention 弹幕：2:44 "为啥要将S写到HBM"；7:56 "为什么不是KV循环而是Q循环呢"；9:24 "为什么是先保持k不变，遍历Q"；9:28 "为什么可以不将中间结果返回HBM，是内存限制么？假如QK本身就很小呢？"；13:02 "这里都求了X2n 的最大值了，为什么不直接用呢？"；13:18 "为什么不按照原来的先算MX然后一步到位呢"。
- 同视频热评（95 赞）："公式看不懂的，看我这个图"。观众在评论区自己画图补充。
- 向量隐修会 FlashAttention 热评（9 赞）："最大的局限还是kv cache强制要求内存地址连续"，下面有人反驳。观众把 FlashAttention 和 PagedAttention 解决的问题混在一起。
- **网站要讲清**：标准注意力每一步读写 HBM 的次数与 FlashAttention 对比；online softmax 的"先用局部最大值、后面再乘修正系数"，可以让读者一块一块喂数据，看最终结果和一次算完完全相同；两种循环顺序（FA1 / FA2）各自的取舍。

### 3.7 MLA：矩阵吸收和 RoPE 解耦

- RethinkFun MLA 弹幕：4:07 "kv cache你要是用这个图，谁听不懵逼呀，说实话我能听懂内容，但是一结合图就会被震一下"；11:22 "C^{KV}为什么不再拆开然后融合W^{DKV}呢？"；11:43 "W_uv，为什么要也和W_q融合？"；14:59 "为什么k是共享位置编码"；16:30 "为什么krt不从latent ckv里出"。
- 同视频热评第 1（62 赞）是观众写的长篇 RoPE 解耦说明，第 2（13 赞）"听完才明白为什么只有KV可以缓存"，第 3（4 赞）"WUV与Wo融合，Wo在哪里？"。
- 算法魔法师 MHA/MQA/GQA 视频评论（5 赞）："跪求mla前几天面试问了只能打出来压缩kv latent"。
- 有 UP 专门做了一期《Deepseek的MLA是如何处理RoPE的？》（海安雨，1,008 播放）。
- **网站要讲清**：缓存的只是低维 c_KV；W_UK 能并进 W_Q、W_UV 能并进 W_O，可以用矩阵乘法结合律逐步演示；RoPE 依赖位置，所以无法被吸收，于是单独拆出一小段共享的 k_rope；每个 token 的缓存字节数和 MHA/GQA 并排比较。

### 3.8 MoE：专家是什么、为什么全部专家都要在显存里

- 作者武辰 MoE 弹幕 16:12："到这里都听懂了，但专家是什么？"；22:50 "那为什么不保留用那几个常用的专家"；14:57 "为什么这里要乘48"。
- 同视频热评（112 赞）："每次无论选几个专家，所有专家也必须都在显存里待命"。热评（142 赞）提到社区经验："MoE模型的等效智力大约等于'总参数乘以活跃参数再开根号'"，楼中楼（37 赞）："moE我觉得最底层就是一句话：使规模和算力解耦"。
- 闪客 DeepSeek 弹幕 3:23："为啥不需要全部参数"。
- **网站要讲清**：专家就是一个普通 FFN；路由的 top-k 选择和负载均衡（让读者手动偏向某个专家，看负载失衡）；总参数、激活参数、显存三者分别由什么决定。

### 3.9 线性注意力、GDN、KDA：状态矩阵怎么"记"和"忘"

- 偷星九月333 Qwen3-Next 视频热评第 1（87 赞）是观众补充"为什么需要用这个causal conv1d"，视频本身没讲。弹幕 33:33："为啥要sum呢？"
- 向量隐修会 KDA 热评（53 赞）："一定程度解决了记忆压缩……但还是没解决最核心记忆管理（什么该记，什么该忘）问题"。另一条（9 赞）问高维正交能否减少记忆干扰，楼中楼（5 赞）："对于d维空间，最多只有d个两两相互完全正交的向量"。
- **网站要讲清**：把 S = Σ v kᵀ 当作一张可视化的"键→值"表；写入第 d+1 条时发生干扰；delta rule 先按 k 读出旧值再改写（"边写边擦"）；门控 α 的作用是整体衰减；短卷积的作用；为什么混合架构保留少量全注意力层（如 3:1）。

### 3.10 稀疏注意力：NSA、DSA、CSA 分不清，和"上下文压缩"混淆

- 东川路 DSA 视频热评（10 赞）："我还以为上了NSA呢……搞半天不是一个东西"。点赞最高的楼中楼（35 赞）却说"nsa是早期的理论模型，dsa是理论落地的实际工程结果，本质上就是同一个东西"，这个说法不准确。另一条楼中楼（4 赞）："NSA：人为规定哪些token要压缩，哪些token要省略……DSA：训练一个lightning indexer，让模型自己决定关注哪些token。"
- 偷星九月333 CSA 视频热评（47 赞）："这套优化机制在目前 Agent 为主导下，效果如何？"楼中楼（14 赞）："这个压缩是在kv cache层面，和agent中的上下文压缩是不同的概念"。
- **网站要讲清**：把 NSA（压缩 + 选块 + 滑窗三路）、DSA（索引器选 top-k token）、CSA（压缩后再稀疏选）放在同一张注意力矩阵热力图上对比哪些格子被算了；KV 压缩和 Agent 的上下文压缩是两回事。

### 3.11 投机解码：一次前向怎么验证多个 token，为什么"无损"

- 五道口纳什投机解码视频评论（1 赞）："为什么说一次forward pass能生成这么多的token，我理解一次forward pass（执行一次model.forward）不是应该只是得到下一个token的概率分布呢？"
- 算法魔法师投机解码评论（2 赞）："开了是不是采样温度就调不了了，感觉本质变成T=0了"。（观众不知道拒绝采样能在任意温度下保持分布不变。）
- 向量隐修会 DSpark 评论（5 赞）："实践上不是很好用 有时候加速有时候反而减速 草稿模型正确率比较玄学"，楼中楼（7 赞）："对于代码场景来说是挺有用的，如果是纯文字的话，草稿模型的幻觉一大堆，全部拒绝了"。
- 五道口纳什评论（7 赞）："相当于把target model自回归生成token的过程，替换成draft model自回归生成+target model验证的过程……可以这样理解吗？"
- **网站要讲清**：因果掩码下，一次前向就得到每个位置的下一词分布，所以能同时验证 k 个草稿 token；拒绝采样的接受概率 min(1, p/q) 和剩余分布，可以做成可反复抽样的直方图，证明分布不变；接受率与加速比的关系，以及代码和闲聊场景下接受率为什么不同。

### 3.12 RadixAttention：树的插入、拆分，和 vLLM 的哈希方案有什么区别

- AI老马 RadixAttention 视频评论（2 赞）："请问如果搜索applet，它到最下面的时候搜索的结果不就变成了appleet了吗？"（不清楚节点拆分）；另一条（2 赞）："这个和 vllm 的 hash 方法相比有什么优劣吗"。
- SGLang-Decoded 视频的评论区几乎全是 AI 账号，只有一条有价值的提示："系统提示和工具定义放最前，时间戳、随机 id 别塞开头——前缀差一个 token，后面全失效"。
- 费曼学徒冬瓜缓存命中视频热评（206 赞）："用claude code缓存命中率能到99%"；（233 赞）观众讲自己用不同 API 翻译一本书，花费从 30 多元降到约 3 元。观众对"缓存命中 = 省钱"有切身感受，但几乎没有视频讲清树结构。
- **网站要讲清**：用真实的多轮对话请求一步步插入基数树，演示节点拆分、引用计数和 LRU 淘汰；与 vLLM 按块哈希的前缀缓存对比；为什么 prompt 开头放时间戳会让命中率归零。HiCache 在这棵树上再加 GPU→CPU→存储三级。

### 3.13 后训练公式里的关键一步

- RethinkFun PPO 弹幕 9:45–10:43 有 5 条在问同一个推导："为啥要去掉对梯度的求导？""这个梯度为什么可以直接去掉""这里为啥log前面的梯度没了"；14:21 "为什么从第一条公式到第二条公式，可以用某一个t时刻的Return代替之前某整个trajectory的Return"。
- RethinkFun DPO 弹幕 13:24："这个地方完全没懂，这个表达式应该是DPO的目标，怎么把它当成已知条件来用了呢？"；13:52 "这里目标变了呀，为什么能直接代入到这个目标里？"
- RethinkFun GRPO 热评（36 赞）："如果一个question特别难，采样到的response都是错的……GRPO会向着其中一个错误方向学习？"楼中楼（12 赞）："如果采样到的都是错的，那么reward都是0……会没有梯度……DAPO工作有一条改进点就是把正确率=0或者1的group的prompt过滤掉"。
- 吃花椒的麦 PPO/GRPO 评论（21 赞）建议学习顺序："RLHF(PPO) → DPO → GRPO"。
- **网站要讲清**：log-derivative trick 为什么成立；DPO 是"把 PPO 最优解的闭式形式反过来代入偏好似然"；GRPO 组内归一化的优势值可以做成交互，让读者改一组回答的得分，看哪些回答被推高或压低，包括全对、全错时梯度为零。

### 3.14 反向传播：为什么沿负梯度、为什么链式法则是相乘

- 闪客《一小时从函数到 Transformer》弹幕 P2：3:30 "这里为啥要求导"；6:22 "为什么是偏导数的反方向去变化？？"；6:28 "为什么反方向"；8:41 "为啥是相乘嘞"；9:23 "听懂了 但是要我去算 还是算不明白的"。
- 王木头视频热评（196 赞）用玩笑说出前置知识的问题："什么叫反向传播，就是我看这个视频到一半，我得暂停然后先去看补课的视频。补课的视频刚看了一点，我又得看补课的视频的补课的视频。"

### 3.15 前置知识断层，以及"零基础"标题造成的落差

- DASOU 热评（108 赞）："不是说up讲的不好，但这怎么也算不上是'从零开始'吧"，楼中楼（17 赞）："听了一会听不懂了，补基础去了"。弹幕 0:01 "零基础听劝别听，根本听不懂。"
- 王木头 Transformer 弹幕 14:08："讲的太复杂了,会线性代数的能看懂,不会的完全看不懂,建议先去3b1b学线性变换"。
- 闪客 DeepSeek（标题"男女老少都听得懂"）弹幕 1:03："听不懂正常，因为他就没给你讲清楚 MHA 的过程，最起码讲一下 qkv 吧…"；1:16 "这个地方已经完全听不懂了，专有名词太多"；9:23 "男女老少都听得懂，我是真没明白。。"
- 3B1B 第 6 章弹幕 1:07："听不懂的话去复习第一期，这种连续剧没法跳着看"。
- **对网站的含义**：前置概念需要在原地就能展开（悬停或折叠展开），不能只靠"请先看第 N 章"。标题不要承诺"零基础都懂"。

### 3.16 视频里的错误会被观众抓住

- 蘅芜仙菌热评第 1（340 赞）指出最后的公式维度对不上，UP 回复承认（76 赞）。
- RethinkFun RoPE 热评（17 赞）指出三角公式符号错误；吃花椒的麦热评（18 赞）"此处应为V_{t+1}"；东川路 GQA 视频 UP 置顶（22 赞）更正"causal 不是 casual"。
- 交互网站可以让每张图都由真实计算生成，比如在浏览器里跑小矩阵，这样公式和数值能互相核对。

---

## 4. 内容空白

判断标准：B 站上原理讲解视频（不算新闻、评测、实测）的最高播放量，以及有没有不靠论文精读或代码复现、能直接看懂的讲解。

| 主题 | B 站最高播放的原理讲解（播放） | 现有形式 | 判断 |
|---|---|---|---|
| **GDN / Gated DeltaNet** | 偷星九月333 Qwen3-Next 复现（55,582）；杨松琳学术报告（26,487）；其余都在 7k 以下（明木余三讲 6,472、中配 DeltaNet 动画 6,177、蹦跶波 3,093、我十六条 2,388） | 代码复现、学术报告、PPT | **几乎空白**。没有原创的直观动画；"边写边擦"的直觉只出现在一条 868 播放的"每天一个宝藏问题"标题里 |
| **KDA / Kimi Linear** | 向量隐修会 KDA(1) 记忆矩阵（22,529，收藏/播放 11.2%）；其余都在 3k 以下，KianLee 图解 KDA 只有 188 | 图解、长篇报告 | **几乎空白**。收藏/播放高，说明需求存在 |
| **DSA** | 东川路 PPT（18,789）；偷星代码（15,898）；卢菁课程（15,355）；过拟合青年图解（2,576） | PPT 解读、代码 | **缺直观讲解**。评论区把 NSA 和 DSA 混为一谈，而且错误说法的点赞最高 |
| **NSA** | 懂点AI的H先生（12,606）；东川路论文精读（11,426） | PPT、论文精读 | 缺直观讲解 |
| **CSA / HCA（DeepSeek V4）** | 偷星代码（29,230）；向量隐修会 43 分钟拆解（9,817）；算法魔法师（3,758） | 代码、长篇拆解 | **缺直观讲解** |
| **SWA 滑动窗口注意力** | 搜索结果被 CV 方向的"即插即用魔改"占满；LLM 方向只有 Mistral 介绍 1,587、"每天一个宝藏问题"系列的"环形缓存"问答 1,684、面试题 918（搜索列表数据） | 短问答、面试题 | **空白**。环形缓存、SWA 与全注意力交替、和 FlashAttention 的配合都没人讲 |
| **MLA** | 偷星原理+代码（98,256）；RethinkFun PPT（40,588）；Welch Labs 中配动画只有 289 | 代码、PPT | 有讲解，但**矩阵吸收和 RoPE 解耦是弹幕最集中的卡点（见 3.7）**；高质量动画几乎没人看过 |
| **RadixAttention / RadixTree** | AI老马（6,178）；SGLang 官方课第二部分（3,996，2026-11 才发布）；张司机（2,348） | PPT、源码讲解 | **几乎空白**。没有演示树插入、拆分、淘汰的可视化 |
| **HiCache** | 最高 1,044（DeeparchWorks）；SGLang-Decoded 424；秀天人 144；龙蜥社区分享 858 | 技术分享 | **空白** |
| **投机解码** | vllm_project 72 分钟讲座（10,691）；向量隐修会（8,613）；五道口纳什（4,894）；算法魔法师（4,636）；海安雪"拒绝采样"（3,399）。按播放排第一的是本地加速实测（156,926），讲的不是原理 | 讲座、PPT、实测 | **缺直观讲解**。拒绝采样为什么无损、为什么一次前向能验证多个 token，评论里都有人问，没有视频讲透 |
| **EAGLE / 树形草稿** | 小工蚁 EAGLE3（2,466）；图明讲算法系列（≤4,919） | 论文速读 | 空白 |
| **MTP** | RethinkFun（22,798，收藏/播放 1.9%）；懂点AI的H先生（7,348） | PPT | 薄弱 |
| **PagedAttention** | RethinkFun（146,928，2024，和 vLLM 一起讲） | PPT 图解 | 有，但较旧，只讲到 vLLM 早期 |
| **FlashAttention** | RethinkFun（116,686）；向量隐修会（33,873） | PPT 图解 | 有，但 online softmax 和循环顺序仍是卡点（见 3.6） |
| **KV Cache** | RethinkFun 147k、LLM张老师 105k、费曼学徒冬瓜 103k、轩辕 71k | 多种 | 已有很多，但"缓存了什么"在评论区仍有分歧 |
| **Mamba** | NeuroHacks 搬运动画（70,697）；本土原创"白话讲Mamba"34,423；搜索结果被 aespa 歌曲和疑似刷量合集占满 | 搬运动画 | 本土原创薄弱 |
| **LayerNorm/RMSNorm、残差、SwiGLU** | 都在 1~7 万播放 | 短 PPT | 有，但讲"为什么这样设计"的少 |
| **ViT** | SKki_ovo（148,136）、霹雳吧啦Wz（293,724） | PPT | 有；patch 数、CLS、可学习位置编码仍被追问 |
| **Qwen 系列架构** | 原创解读 ≤12,190（卢菁 Qwen3.5）、AVCLab 11,484；GDN 拆解 2,388。播放 47.6 万的"逐行拆解Qwen3"发布于 2023-03，不可信 | 课程 PPT | **空白** |
| **Kimi 架构** | 五道口纳什 Kimi K3（50,248，收藏/播放 9.3%）；向量隐修会 KDA（22,529）；其余 Kimi K3 视频基本是新闻和评测（如"Kimi K3是咋回事"119 万播放，属于新闻） | 张量图、PPT | 薄弱 |
| **DeepSeek 架构** | 闪客 V1~V4（224,369）；新石器公园 R1 科普（610,463） | 科普 | 有科普，但模块级的直观讲解要回到上面的 MLA/DSA/CSA 各行 |
| **Attention Residuals / mHC** | Lau博士 AttnRes 论文解读（322,705，收藏/播放 2.5%），热评都在讨论 17 岁作者，几乎没有讨论机制 | 论文解读 | 热度高，机制讲解空白 |

**总体规律**：

1. 2025 年以后出现的结构（GDN、KDA、DSA、CSA、SWA 的新用法）和推理系统（RadixTree、HiCache、投机解码），B 站上主要有三种内容：论文/技术报告 PPT 解读、"练习两天半"式的代码复现、新闻评测。能直接看懂的动画或图解，播放基本在 3 千以下。
2. 做动画的 UP（轩辕、过拟合青年、图解AI_Infra）在 2026 年 10~11 月才开始涉及这些话题，除轩辕的总览外播放都很低。
3. 轩辕的"MHA、MQA、GQA、MLA、DSA、CSA这些都是啥"用 17 分钟讲 6 种机制，有 7.8 万播放，收藏/播放只有 3.7%，低于他自己其他视频（5.7%~6.3%）。总览能吸引人点进来，但讲不深。

---

## 5. 系列视频是怎么组织的

### 5.1 按"从已知到未知"的线性路径（成功，但观众抱怨不能跳着看）

- **3Blue1Brown 深度学习系列**：第 1~4 章讲神经网络、梯度下降、反向传播，第 5 章 GPT 概览，第 6 章注意力，第 7 章 MLP。第 5、6 章各有 80~96 万播放。标题虽然写"第 N 章"，但每一章的主标题都是一个问题（"GPT是什么？""如何储存事实"）。弹幕里有人抱怨"听不懂的话去复习第一期，这种连续剧没法跳着看"，也有人反驳"好好看了上一期视频，根本不会听不懂"。
- **飞天闪客《白话 Transformer》**：先一集一集发，再合成一小时合集。"一小时从函数到 Transformer"有 148 万播放、8.2 万收藏。合集热评（573 赞）："也是看了搬运的视频才知道，分p和合集是不同的样子，还是这样放一块更友好些。"单集《从函数到神经网络【AI入门01】》热评（552 赞）："最痛苦的事情就是在只更新了一集的时候刷到这个视频。"他的分 P 标题全是口语和自嘲，没有"第 X 章"的严肃感。
- **含义**：线性路径适合"从零到 Transformer"的主干，但读者希望能一口气看完，也希望能在卡住时原地补课。

### 5.2 按模块组织、每集一个问题（收藏/播放稳定最高）

- **向量隐修会**：没有编号。每集一个模块（KV Cache、FlashAttention、PagedAttention、FFN、残差、LayerNorm、MoE、数值格式、DSpark、KDA、CSA2），标题大多是"什么是 X？为什么它能 Y？"。播放 0.9~7.4 万，收藏/播放 6.3%~11.9%，是所有系列里最稳定的。
- **轩辕的编程宇宙**："X 到底是什么，一个动画彻底搞懂"，并配有图文教程站（简介里的 xuanyuancode.com/ai-llm）。Transformer 一集 38 万播放。
- **算法魔法师**：每集一个"为什么"（为什么不用 1,2,3、SwiGLU 强在哪、BN 的理论是错的？）。讲基础模块的几期收藏/播放 6.4%~11.0%，讲投机解码和 DeepSeek V4 的两期只有 3.6%~4.2%。
- **含义**：按模块、用问题做入口，最接近网站"模型结构"维度的组织方式，而且这类内容的复习价值最高。

### 5.3 按模型组织（有主线时成功）

- **闪客《深入解读 DeepSeek V1~V4》**（22 万播放）：按版本讲，用"显卡不够、所以一直在压缩"做主线。热评第 1（587 赞）"满本上都写着两个字'没卡'"，说明观众记住了这条主线。
- **五道口纳什 [LLM Architect] 系列**：按模型编号（07 VLM、11 投机解码、12 Kimi K3）。Kimi K3 一期 5 万播放、4,142 赞（点赞/播放 8.2%），从张量形状的角度走一遍 93 层。
- **偷星九月333"练习两天半，从零实现 X"**：按模型或模块复现（MLA、DSA、CSA、Qwen3-Next、R1），在新话题里播放最高。
- **反例**：卢菁的 Qwen3.5 课程（1.2 万，收藏/播放 3.3%）把模型当作知识点罗列，评论只有 7 条。
- **含义**：模型页最好写成"这个模型在什么约束下改了哪几个模块"的故事，模块细节链接到模块页。网站的"热门模型"维度适合当作穿过模块的路线。

### 5.4 按问题编号组织（形式对，但传播弱）

- **海安雨 / 海安雪"每天一个宝藏问题"**：按问题编号（#121 为什么 GQA 是 MQA 到 MHA 的插值、#194 滑动窗口为什么要用环形缓存、#225 MLA 如何处理 RoPE），每集 3 分钟左右，播放 1~2 千。选的问题和第 3 节观众的困惑高度重合，但没有画面优势，传播很弱。
- **含义**：按问题组织本身不足以吸引人，需要配上好的可视化。不过这些问题清单可以直接当作网站的内容选题。

### 5.5 编号课程式系列（传播差，但原因不只是编号）

- 古希腊掌管代码的神《从 Transformer 到大模型现代架构 12/20》：471 播放。
- 图解AI_Infra《图解大模型架构 08/10/11》：每集 624~790 播放。
- 过拟合青年的对比：编号系列《LLM从入门到入土 02》1,360 播放；单集《彻底搞懂 Transformer》15.8 万、《神经网络：从一个神经元到万能逼近》8.8 万，是前者的 65~116 倍。但他另一个也带编号的系列《算法的数学基础 01/02/05》有 2.9~3.7 万播放，这几集的标题前半段是具体问题（"一杯奶茶教会你什么是向量""矩阵到底在干什么？从揉面团到降维打击"）。另外《入门到入土 02》发布不到一个月，比较不完全公平。
- 3B1B 的标题也带"第 N 章"，但编号放在后缀，主标题是一个问题，第 5、6 章仍有 80~96 万播放。
- 林亦LYi《从零开始学习大语言模型（一）》50 万播放，但只出了一期。热评第 1（885 赞）："多年前你说要出Python教程，结果就出了一期视频"，楼中楼"放心，这也是只有一期"。编号会制造"还有下一集"的期待。
- 大型搬运课程（李宏毅 26 小时、"全 748 集"）播放几百万，但点赞/播放只有 0.1% 左右，不能当作"课程式受欢迎"的证据。
- **含义**：数据支持用户"不要做成第 1 章、第 2 章"的判断，但更准确的说法是：标题以"第 N 期 + 概念名"开头的内容传播差；标题是一个具体问题、编号只作后缀的内容不受影响。上面几个编号系列的频道都小、也都是新开的，频道规模和发布时间的影响没法完全排除。

### 5.6 按论文组织（适合研究者）

- 跟李沐学AI《Transformer 论文逐段精读》185 万播放、6.8 万收藏。热评（1,271 赞）："沐神一己之力拉高国内研究生教育水平"。但弹幕里有"打卡第一遍 基本听不懂""论文的图太凝练了，不深入学习根本看不懂""高情商：简洁 低情商：啥也没说清楚"（指论文本身）。
- **含义**：论文精读服务的是已经入门、要读原文的人。网站可以在每个模块页末尾链接论文，但不适合作为主组织方式。

### 5.7 对网站组织方式的综合判断

1. 主干用"一个问题接一个问题"的路径（闪客式：函数 → 神经网络 → 词向量 → 注意力 → Transformer），但不显示章节号，每一站都能单独进入。
2. 模块页用"什么是 X？为什么需要它？"做标题（向量隐修会、算法魔法师式），这类内容的复习价值最高。
3. 模型页写成"约束 → 改了哪些模块"的故事（闪客 DeepSeek 式），模块细节直接链到模块页。
4. 前置知识在原地展开，回应 3.15 里"补课的补课"的抱怨。
5. 第 3 节列出的具体问题可以直接当作每个模块页的交互小测，类似轩辕在评论区"抽查作业：Q为啥不缓存？"的做法。
