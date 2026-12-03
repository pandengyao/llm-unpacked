# 首页与知识页设计走查

## 选择的 skill

[Anthropic Frontend Design](https://github.com/anthropics/skills/blob/main/skills/frontend-design/SKILL.md) 用来决定页面视觉重点、标题与图解的关系，以及哪些编号和入口可以省去。首页使用本站 Transformer 结构图作为主要视觉，而不是另画一张封面。参考 [Distill 的图解文章](https://distill.pub/2019/visual-exploration-gaussian-processes/) 中短导语和正文图解的分工。

[Apple Design Skill](https://github.com/dickwu/apple-design-skill/blob/main/SKILL.md) 用来复核视觉层级、颜色语义、深浅主题和可操作性。布局和排版参照 [Apple HIG 布局](https://developer.apple.com/design/human-interface-guidelines/layout) 与 [字体排版](https://developer.apple.com/design/human-interface-guidelines/typography)。网页点击区域按 [WCAG 2.2](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html) 核对，首页主入口、触屏图解控件和图鉴条目以 44 CSS px 为目标。

Impeccable 的审查和打磨指令也适合已有网站。本轮用前两套 skill 即可覆盖视觉方案和验收，没有安装新的工具链。[Impeccable](https://github.com/pbakaus/impeccable)

## 从问题到决策

| 审查点 | 决策 |
| --- | --- |
| 首页标题、三条带序号的入口和多层控件让结构图出现偏晚。 | 左边排标题与定位，右边安排短导语和一个生成实验入口。图下放模型选择器，窄屏保留图前的阶段按钮。 |
| 图鉴以不代表阅读顺序的编号开头，缩略图过小，较长的问题被截断。 | 家族名直接对齐条目名称，缩略图扩大，问题可换行读完。保留分组和模型页的跳转锚点。 |
| 分词页先堆导语和技术解释，切分结果在首屏下。 | 题目后先展示同一句话的 11 个真实 token，本质句紧接图解。目录依旧可跳到首图。 |
| 实验入口列表里的端到端入口缺乏可扫视的内容线索。 | 用分词、Transformer、采样三块标出实验覆盖范围，下方保留四个专项实验。 |

沿用现有系统无衬线和思源宋体。浅色用纸面 `#f7f8f5`、表面 `#ffffff`、墨色 `#192522` 与品牌墨绿 `#176959`。深色使用现有配对变量。概念色继续标识图中的数据和机制。

Chrome 固定 900px 高度测量，1440px 宽时首页结构图起点从约 621px 移到 355px，390px 宽时从约 781px 移到 541px。主入口文字与按钮底色对比度在深浅主题下分别为 9.48:1 和 6.56:1。Chrome 视口复核涵盖 1440、1280、768、390、360px。
