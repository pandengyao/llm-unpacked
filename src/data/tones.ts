// 层条带上每种注意力的颜色。按“这一层怎么处理前文”分成三类，每类一个色相，类内用深浅区分：
// - 不压缩历史条目的（GQA、MLA、DSA）：中性的墨色。MLA 改的是存法，DSA 改的是只挑一部分来算，用浅一些的墨色。
// - 先压缩远处再看（CSA、HCA）：灰蓝。
// - 线性注意力，不存 KV、只存固定大小的状态（Gated DeltaNet、KDA）：橄榄色。不用残差紫，也不用暖褐（和 K 橙色相太近）。
// SWA 的格子画成半高：它只看最近一段，和看全部前文的层一眼分开。
// 不用 K 橙、V 绿：它们在图里专门表示 K 和 V。
// 首页结构图、模型总览、模型页共用。
export const tone: Record<string, string> = {
  gqa: 'var(--fig-ink)',
  mla: 'color-mix(in srgb, var(--fig-ink) 62%, var(--surface))',
  dsa: 'color-mix(in srgb, var(--fig-ink) 40%, var(--surface))',
  csa: 'var(--tone-compress)',
  'csa2-full': 'var(--tone-compress)',
  'csa2-reindex': 'color-mix(in srgb, var(--tone-compress) 60%, var(--surface))',
  'csa2-reuse': 'color-mix(in srgb, var(--tone-compress) 28%, var(--surface))',
  qsa: 'color-mix(in srgb, var(--fig-ink) 40%, var(--surface))',
  hca: 'color-mix(in srgb, var(--tone-compress) 50%, var(--surface))',
  swa: 'color-mix(in srgb, var(--fig-ink) 30%, var(--surface))',
  'gated-deltanet': 'var(--tone-linear)',
  // KDA 和 Gated DeltaNet 是同一类，用同样的深浅；浅一档会和 DSA 的灰亮度几乎一样，色弱读者分不开
  kda: 'var(--tone-linear)',
  // Mamba-2 和线性注意力同属“固定大小状态、不存 KV”，同一色相，浅一档和 Gated DeltaNet 分开
  mamba: 'color-mix(in srgb, var(--tone-linear) 60%, var(--surface))',
  // MiniMax 的按块稀疏和 QSA 同类（按块挑），颜色相同
  'block-sparse': 'color-mix(in srgb, var(--fig-ink) 40%, var(--surface))',
  // Step-5 的全局层：GQA 上加压缩稀疏，属于“先压缩再挑”，用灰蓝
  'sparse-gqa': 'var(--tone-compress)',
};

// 图例里每种注意力后面的一句说明
export const toneLabel: Record<string, string> = {
  gqa: '标准注意力',
  mla: '标准注意力，KV 压缩存',
  dsa: '每次只挑一部分前文',
  csa: '远处压缩 4 倍再挑',
  'csa2-full': '自己算 KV 和索引',
  'csa2-reindex': '借 KV，自己挑',
  'csa2-reuse': 'KV 和挑选都借',
  qsa: '按 4 个 token 一块挑，共 2048 个',
  swa: '只有滑动窗口',
  hca: '远处压缩 128 倍',
  'gated-deltanet': '线性注意力',
  kda: '线性注意力',
  mamba: '状态空间层，不存 KV',
  'block-sparse': '按 128 个 token 一块挑 16 块',
  'sparse-gqa': '全局层，压缩后挑一部分',
};

// 层条带里出现、但不是独立组件页的层类型：显示名和链接到的组件页
export const kindAlias: Record<string, { name: string; page: string }> = {
  'csa2-full': { name: 'CSA2 Full', page: 'csa' },
  'csa2-reindex': { name: 'CSA2 Reindex', page: 'csa' },
  'csa2-reuse': { name: 'CSA2 Reuse', page: 'csa' },
  qsa: { name: 'QSA', page: 'dsa' },
  mamba: { name: 'Mamba-2', page: 'mamba' },
  'block-sparse': { name: '按块稀疏', page: 'dsa' },
  'sparse-gqa': { name: '压缩稀疏 GQA', page: 'csa' },
};

// 图例和计数的固定顺序：先不存 KV 的，再只看近处的，再压缩的，最后看全部前文的。同一类里按深到浅
export const kindOrder = ['gated-deltanet', 'kda', 'mamba', 'swa', 'csa2-full', 'csa2-reindex', 'csa2-reuse', 'csa', 'sparse-gqa', 'hca', 'dsa', 'qsa', 'block-sparse', 'mla', 'gqa'];
export const byKind = (a: string, b: string) => {
  const i = kindOrder.indexOf(a), j = kindOrder.indexOf(b);
  return (i < 0 ? 99 : i) - (j < 0 ? 99 : j);
};
