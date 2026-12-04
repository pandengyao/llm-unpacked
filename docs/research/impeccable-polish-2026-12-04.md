# Impeccable 打磨记录（2026-12-04）

## 选的 skill

调研了几个设计类 skill（GitHub 上 Impeccable、Anthropic 官方 frontend-design、之前用过的 apple-design-skill）。选 [Impeccable](https://github.com/pbakaus/impeccable)（约 12 万星，Apache 2.0，基于 Anthropic frontend-design 扩展）：

- 它明确区分 **refinement（保留现有视觉世界）** 和 **redesign（换掉）**。这个站的外观要以第一版为准，所以只用它的 refinement 命令：`audit`、`polish`、`typeset`、`layout`，不用 `bolder` / `colorize` / `delight` / `overdrive`。
- 自带一个确定性的检测器（`impeccable detect`，62 条规则，不调模型），能扫渲染后的页面，给出可复查的具体问题，而不是抽象的“缺少设计感”。
- skill 装在项目的 `.claude/skills/impeccable/`。

## 检测器扫出来、改了的

| 问题 | 页面 | 原因 | 改法 |
|---|---|---|---|
| 卡片里套卡片（8 处） | 分词页 | 每张图的 `figure` 卡片里，图区又是一张带描边的圆角卡片 | 图区改成贴到卡片两边的浅底条，只留上下一条细线 |
| 图的外边距失效（bug） | 分词页 | 图组件的容器类名和 token 方块都叫 `.tk`，整个 figure 也被当成一个 token 方块排版 | 容器改名 `.tkf` |
| 小于 11px 的小字（6 处） | 分词页图 6 | 字节数 `0.66rem` = 10.6px | 提到 `0.72rem`，颜色从 `--soft` 提到 `--text` |
| 天蓝字对比度 4.2–4.4:1 | 分词页 | `--c-obj-1-ink` `#0a7aa8` 在 9% 天蓝淡底上不到 4.5:1 | 调深到 `#086f99`（5.09:1） |
| 输入框和读数区贴着卡片左右边 | 分词页工作台 | `--tk-pad` 原来定义在 12-03 删掉的 `bpe.css` 里，之后变量为空 | 在工作台组件里重新定义 |
| 读数区最后一行贴着卡片底边 | 分词页工作台 | 底部内边距只有 `.25rem` | 加到和顶部对称 |
| 首页结构图卡片里又套一张灰色圆角卡片 | 首页 | “换成一个真实模型”那一行有自己的灰底和圆角 | 改成卡片里的一行工具栏：一条上边线和留白 |
| 实验列表悬停时整行铺淡绿，上面小字对比度降到 4.4:1 | 实验页 | `.lab-index-list a:hover { background: var(--brand-wash) }` | 悬停只让标题变色、箭头右移 2px |

## 补上的“浏览器表面”

Impeccable 的质量底线里有一条：文字选中色、光标、滚动条、占位符这些浏览器默认样式也属于设计，是“这页是被人做过的”最便宜的信号。之前全站都没设。现在用第一版的青绿和中性灰补上（`global.css` 顶部）。

## 检测器报了、没改的（判断是误报或有意为之）

- **side-tab（侧边竖条）**：侧栏当前项左边那条墨绿竖线。Impeccable 把“圆角盒子的单侧竖条”算成生成式 UI 的通病，但这是第一版的样式，用户认可，保留。
- **repeating-stripes-gradient**：KV cache 页里表示“被缓存”的斜线阴影。这是论文配图（DeepSeek-V2 图 3）的画法，是有含义的图例，不是装饰。
- **repeated-container-text**：分词页图里 `␣useful` 出现了 3 次，因为同一个 token 在“预切分 / 块内合并 / 最终结果”三个阶段都出现，是图要表达的内容。
- **bounce-easing**：检测器在交互图的数据数组里匹配到了 `0.485, -0.05`，是 SwiGLU 曲线的采样值，不是动画曲线。
- **实验页的 low-contrast（4.4:1）**：检测器按渐变算的；实测是 `#6b6b74` 在 `#fbfbfa` 上，5.1:1。

## 外观约束

这轮没有动配色、图标、版面结构、字号阶梯，都保持第一版。每处改动都在 1440 浅色、深色和 390 宽下截图看过。

## 验证

`astro check` 0 错误；构建 85 页；`check-pages.py` 0 个坏链接；`suite.js` / `picker.js` / `thumbs.js` 通过。suite 在机器高负载时偶发一帧 33ms，新旧版本交替各跑 4 次全部通过，确认不是这轮改动引起的。
