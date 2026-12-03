# LLM Unpacked

An illustrated guide to how large language models work, written in Chinese. Each page explains one design with static diagrams and text first; an interactive figure appears only where a static diagram cannot show the point. Follow a single token through tokenization, attention, feed-forward networks and sampling, then look at caching, scheduling and quantization from the inference-serving side. [Open the site](https://pandengyao.github.io/llm-unpacked/)

## Where to start

- [Model structure](https://pandengyao.github.io/llm-unpacked/structure/) and [systems](https://pandengyao.github.io/llm-unpacked/systems/) organize 47 component walkthroughs by question. Each page includes an essence line, diagrams, real model usage and related reading.
- [Models](https://pandengyao.github.io/llm-unpacked/models/) lists public configurations, layer-by-layer structure and component choices. [Compare](https://pandengyao.github.io/llm-unpacked/compare/) estimates storage costs under the same conditions.
- [Labs](https://pandengyao.github.io/llm-unpacked/labs/) holds five step-through experiments that no static diagram can settle on attention, KV cache, MoE, inference scheduling and next-token generation. Matrix math runs in the browser, scheduling times come from a discrete-event simulation, and capacity and traffic figures follow each lab's stated assumptions.
- [Learning paths](https://pandengyao.github.io/llm-unpacked/paths/) string related topics together, and the [question index](https://pandengyao.github.io/llm-unpacked/questions/) answers specific questions.

## Local development

Use Node.js 24 and npm, matching CI; Python 3.9 or newer is used for static site checks. The development site uses committed snapshots of model configurations.

```sh
npm ci
npm run dev
```

Open the [local home page](http://localhost:4321/llm-unpacked/). The site is deployed under the `/llm-unpacked/` subpath, so new internal links should use `import.meta.env.BASE_URL`.

## Verification and publishing

```sh
npm test
npm run check
npm run build
python3 scripts/check-pages.py
npm run preview
```

Unit tests verify intermediate values and outputs of the five labs against hand-computable examples. Static checks walk the built pages, in-page anchors and local assets. Browser interaction and motion checks have a separate [verification script](scripts/perf/README.md). GitHub Actions runs tests, type checking and the build on every push to main, checks links, then deploys `dist` to GitHub Pages. The repository's Pages source should be set to GitHub Actions.

## Content and implementation

| Location | Responsibility |
| --- | --- |
| src/content/topics/zh | Chinese MDX walkthroughs; the file name is the component ID |
| src/data | Component relationships, catalog grouping, model configs, paths, questions and lab descriptions |
| src/pages, src/layouts | Astro static routes and shared page layouts |
| src/components/widgets, src/components/labs | Svelte 5 interactive figures and lab interfaces |
| src/lib/labs | Matrix operations, teaching models, routing and scheduling math used by the labs |
| scripts | Numerical verification, data collection, performance measurement and tests |

Writing and design rationale: [product plan](docs/PLAN.md), [understanding standards](docs/UNDERSTANDING.md) and [design conventions](docs/DESIGN.md). Math is rendered with remark-math and KaTeX.
