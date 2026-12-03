# LLM Unpacked

中文 | [English](README.en.md)

一本中文的大语言模型图解手册。沿着一个 token 看分词、注意力、前馈网络和采样，再从推理服务的角度研究缓存、调度与量化。每页先用静态图讲清一个设计，静态图画不清的地方才配可操作的交互图。[打开网站](https://pandengyao.github.io/llm-unpacked/)

## 从哪里开始

- [模型结构](https://pandengyao.github.io/llm-unpacked/structure/)和[工程实现](https://pandengyao.github.io/llm-unpacked/systems/)按问题组织 47 个组件讲解。页面包含本质句、图解、模型用例及关联阅读。
- [热门模型](https://pandengyao.github.io/llm-unpacked/models/)列出公开配置、逐层结构和组件选择。[模型比较](https://pandengyao.github.io/llm-unpacked/compare/)支持在相同条件下估算存储开销。
- [实验](https://pandengyao.github.io/llm-unpacked/labs/)放五个静态图讲不清的过程，涵盖 Attention、KV cache、MoE、推理调度和下一 token 生成。矩阵运算在浏览器里执行，调度时间来自离散事件模拟，容量与通信量按各实验的假设估算。
- 可以从[学习路径](https://pandengyao.github.io/llm-unpacked/paths/)串起相关主题，也可以从[问答图鉴](https://pandengyao.github.io/llm-unpacked/questions/)查一个具体问题。

## 本地开发

使用与 CI 一致的 Node.js 24 和 npm，Python 3.9 或更新版本用于检查静态站点。开发网站使用已经提交的模型配置快照。

```sh
npm ci
npm run dev
```

打开 [本地首页](http://localhost:4321/llm-unpacked/)。站点部署在子路径 `/llm-unpacked/`，新增站内链接使用 `import.meta.env.BASE_URL`。

## 验证与发布

```sh
npm test
npm run check
npm run build
python3 scripts/check-pages.py
npm run preview
```

单元测试用可手算的样例核对五个实验的中间值和输出。静态检查遍历构建页面、页内锚点和本地资源。浏览器交互与动效另有[验证脚本](scripts/perf/README.md)。GitHub Actions 在推送到 main 后运行测试、类型检查和构建，检查链接后将 dist 部署到 GitHub Pages。仓库的 Pages 发布来源应选择 GitHub Actions。

## 内容与实现

| 位置 | 职责 |
| --- | --- |
| src/content/topics/zh | 中文 MDX 讲解，文件名对应组件 ID |
| src/data | 组件关系、目录分组、模型配置、路径、问答与实验说明 |
| src/pages、src/layouts | Astro 静态路由和共用页面布局 |
| src/components/widgets、src/components/labs | Svelte 5 交互图与实验界面 |
| src/lib/labs | 实验实际调用的矩阵运算、教学模型、路由与调度计算 |
| scripts | 数值复核、数据采集、性能测量与测试 |

写作与设计依据见[产品规划](docs/PLAN.md)、[理解标准](docs/UNDERSTANDING.md)和[设计约定](docs/DESIGN.md)。公式由 remark-math 与 KaTeX 渲染。
