# 视觉大改调研报告（2026-12-03）

两个调研 agent 实测了主要编辑型站点并给出具体数值，完整结果在 agent 输出里。这里记录落地决策。

## 核心判断：编辑型 vs 产品型的结构差异

调研脚本统计"圆角 ≥4px 且有底色/边框/阴影"的元素数：
- Distill、The Pudding、Nicky Case：0 个
- Vercel 文档、Stripe 文档、Linear：20–35 个

LLM Unpacked 是编辑型知识站，不是 SaaS 产品站。**结构性改动：图鉴从卡片墙改成带编号和细线的索引列表。**

## 落地的改动

### 首屏
- 超大标题（7.4rem，收紧字距 −0.045em 只对拉丁字体）
- 三条带等宽编号的入口（01/02/03 + 细线分隔），不用按钮、不用卡片

### 正文排版（来自中文排版调研的实测值）
- 栏宽 38rem（608px = 36 字/行，优于旧版 44rem = 41 字）
- 行高 1.8（和少数派一致；中文需要比拉丁更大的行距）
- `letter-spacing: 0` 在中文标题（原 −0.034em 对汉字有害）
- `text-autospace: normal`（中英边界自动加 1/8 em，Chrome 140+/Safari 18.4+）
- `line-break: strict`（行首/行尾禁则更严格）
- `font-synthesis: none`（防假粗体）
- `font-weight: 600`（原 650/680，PingFang 只有 600 Semibold，650/700 在 macOS 上等于 600 但在 Windows 上不一致）

### 层级重新建立
- h2：28px（`--t-section`），比正文 1.65× 而不是原来的 1.1×
- h3：20px（`--t-sub`），比正文 1.18×；h2 : h3 = 1.4×（非均匀步长）
- 本质句：宋体 1.28rem / 1.82 行高，3px 墨绿竖线，左 1.4rem，是一页的视觉中心
- 引文：宋体 + 2px 竖线，透明底，区别于提示框（无衬线 + 淡底 + 圆角）
- `<em>` 在中文改用着重号，不用合成斜体

### 图鉴
- `Catalog.astro` 改成编辑式列表：一行一个家族，左栏名称/说明，右栏条目（小缩略图 + 名称 + 问题）
- `KnowledgeIndex.astro` 复用同一套 `Catalog`，总览页和首页一致

### 一级页头部
- 面包屑改成等宽小字（12px，`--font-code`，letter-spacing 0.08em）
- 标题：letter-spacing 0（原 −0.034em）

### 标题区标识
- 正文页标题上方一行：等宽小字的英文全称，例如 `TOKENIZATION`

### 顶栏
- 去掉 `backdrop-filter: blur(16px)`，改回不透明底 + 一条发丝线
  - 原因：实测在连续状态变化时会让某帧抖到 33ms，对照旧代码也有类似抖动，但不引入不确定性

## 未落地的

- 右侧边注走廊（Distill 的 144px 侧注）：结构变化太大，第二轮考虑
- 标点挤压：Chrome 148 实测 `text-spacing-trim` 只支持 `trim-start`，且会破坏左边线对齐，暂不加
- 图的三档宽度（1.0×/1.26×/1.52×）：CSS 已经写好，需要给每张图加 `data-width` 属性

## 数字来源

中文排版数值来自 agent 对少数派（17px/1.8/680px）、阮一峰（16px/1.8）、PingFang SC 字重、Chrome 148 实测的 text-autospace 和 text-spacing-trim 效果量化，详见 agent 输出。

视觉调研来自 agent 对 Distill.pub、The Pudding、Linear、Apple HIG 的 computed style 实测，详见 agent 输出。
