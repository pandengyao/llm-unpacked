// 组件图鉴：按“家族”分行。同一个问题的不同解法放在同一行，从左往右大致按出现的先后排。
// 首页、入口页、左侧目录都从这里取分组，不在页面里另写。

export type Family = {
  id: string;
  title: string;
  icon: string;          // lucide 图标名
  question: string;      // 这一家族共同回答的问题
  items: string[];       // 组件 id，顺序就是显示顺序
  // 行内的小分段：id 稳定（侧栏的折叠状态按它保存），start 是这一段的第一个组件。
  // 用组件 id 而不是下标：以后在前面插入组件，分段不会错位
  sub?: { id: string; label: string; short?: string; start: string }[];
};

// 模型结构：一个 token 从进入到输出，依次经过的部分
export const structureFamilies: Family[] = [
  { id: 'input', title: '输入', icon: 'TextCursor', question: '文字和图片怎么变成模型能算的向量',
    items: ['tokenizer', 'embedding', 'vit'] },
  { id: 'position', title: '位置', icon: 'Compass', question: '模型怎么知道词的先后和相隔多远',
    items: ['rope', 'yarn', 'mrope', 'nope'] },
  { id: 'attention', title: '注意力', icon: 'Grid3x3', question: '每个词怎么从前文里取信息，又怎么让这一步更省',
    // 6 列排两行：第一行“基础 + KV 共享与压缩”，第二行“局部与稀疏注意力 + 线性注意力”
    items: ['attention', 'attention-scaling', 'attention-sink', 'mha', 'mqa', 'gqa', 'mla', 'swa', 'dsa', 'csa', 'hca', 'gated-deltanet', 'kda', 'mamba'],
    // 段名：冒号前是专业名称（侧栏只显示这一半），冒号后是一句白话（图鉴的段标题显示全文）
    sub: [
      { id: 'basics', label: '基础', start: 'attention' },
      { id: 'kv-sharing', label: 'KV 共享与压缩：少存 K、V', short: 'KV 共享与压缩', start: 'mqa' },
      { id: 'sparse', label: '局部、稀疏与压缩注意力：让参与计算的条目变少', short: '局部、稀疏与压缩注意力', start: 'swa' },
      { id: 'linear', label: '线性注意力与状态空间：用固定大小的状态代替 KV cache', short: '线性注意力与状态空间', start: 'gated-deltanet' },
    ] },
  { id: 'ffn', title: 'FFN', icon: 'Boxes', question: '每个位置上的加工：哪些要现算，哪些可以直接查表',
    items: ['swiglu', 'moe', 'moe-routing', 'ngram-embedding'] },
  { id: 'norm', title: '残差与归一化', icon: 'Layers', question: '几十层叠起来，为什么还训得动',
    items: ['residual', 'rmsnorm', 'hyper-connections', 'qk-norm'] },
  { id: 'output', title: '输出', icon: 'ChartNoAxesColumn', question: '最后一层的向量怎么变成下一个词',
    items: ['lm-head', 'sampling', 'mtp'] },
];

// 工程实现：一个请求从进来到出结果，依次经过的部分
export const systemsFamilies: Family[] = [
  { id: 'schedule', title: '调度', icon: 'Workflow', question: '很多请求同时来，怎么排、怎么分到卡上',
    items: ['continuous-batching', 'chunked-prefill', 'pd-disaggregation', 'expert-parallel'] },
  { id: 'kv', title: 'KV cache 管理', icon: 'Database', question: '算过的 K、V 存在哪，怎么少存、怎么复用',
    items: ['kv-cache', 'paged-attention', 'radix-attention', 'hicache'] },
  { id: 'kernel', title: '算子', icon: 'Cpu', question: '同样的计算，怎么在 GPU 上跑得更快',
    items: ['flash-attention'] },
  { id: 'decode', title: '解码', icon: 'FastForward', question: '一次只出一个词太慢，能不能一次出几个',
    items: ['speculative-decoding'] },
  { id: 'precision', title: '量化', icon: 'Binary', question: '用更少的位数存权重和激活，效果还能保住吗',
    items: ['quantization', 'gptq', 'awq', 'smoothquant', 'qat'],
    sub: [
      { id: 'basics', label: '基础', start: 'quantization' },
      { id: 'ptq', label: '训练后量化（PTQ）：不重新训练，只用少量校准数据', start: 'gptq' },
      { id: 'qat', label: '量化感知训练（QAT）：训练时就带着量化', start: 'qat' },
    ] },
];

// 把一个家族按 sub 切成几段。每段的 start 必须是这个家族里的组件，顺序和 items 一致，否则构建时报错
export function segmentsOf<T extends { id: string }>(familyId: string, items: T[], sub?: Family['sub']) {
  if (!sub?.length) return [{ id: 'all', label: '', short: undefined, items }];
  const idx = sub.map((x) => items.findIndex((it) => it.id === x.start));
  idx.forEach((v, i) => { if (v < 0 || (i > 0 && v <= idx[i - 1])) throw new Error(`catalog: ${familyId} 的分段 ${sub[i].id} 的 start 不对`); });
  if (idx[0] !== 0) throw new Error(`catalog: ${familyId} 的第一段要从第一个组件开始`);
  return sub.map((x, i) => ({ id: x.id, label: x.label, short: x.short, items: items.slice(idx[i], idx[i + 1] ?? items.length) }));
}
