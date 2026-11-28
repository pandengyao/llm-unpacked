import { defineCollection, reference } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

// 一个主题一个 MDX 文件，例如 src/content/topics/zh/attention.mdx。
// 主题之间不分章节顺序，用 tags 和 prerequisites 组织。
const topics = defineCollection({
  loader: glob({ pattern: '**/*.mdx', base: './src/content/topics' }),
  schema: z.object({
    title: z.string(),
    // 这一页要回答的那个问题，会显示在卡片和页面顶部。
    question: z.string(),
    // 一句话的答案，读完之后才在页面底部揭晓。
    takeaway: z.string(),
    // 所属维度：结构、模型、工程等，一个主题可以属于多个维度。
    tags: z.array(z.string()).default([]),
    // 读懂这一页之前最好先看过的主题。
    prerequisites: z.array(reference('topics')).default([]),
    // 这个主题出现在哪些模型里，用于“热门模型”入口的交叉索引。
    models: z.array(z.string()).default([]),
    status: z.enum(['draft', 'published']).default('draft'),
  }),
});

export const collections = { topics };
