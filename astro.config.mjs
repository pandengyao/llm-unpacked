// @ts-check
import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import svelte from '@astrojs/svelte';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { unified } from '@astrojs/markdown-remark';
import rehypeSqrt from './src/lib/rehype-sqrt.mjs';
import rehypeArxiv from './src/lib/rehype-arxiv.mjs';

// 部署在 https://pandengyao.github.io/llm-unpacked/ ，所有站内链接都要带 base。
export default defineConfig({
  site: 'https://pandengyao.github.io',
  base: '/llm-unpacked',
  trailingSlash: 'always',
  integrations: [mdx(), svelte()],
  // 公式需要 remark-math 和 rehype-katex，它们跑在 unified 处理器上（Astro 7 默认的 Sätteri 不支持 remark 插件）。
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex, rehypeSqrt, rehypeArxiv],
    }),
    shikiConfig: { theme: 'github-dark-default' },
  },
  i18n: {
    locales: ['zh', 'en'],
    defaultLocale: 'zh',
    routing: { prefixDefaultLocale: false },
  },
});
