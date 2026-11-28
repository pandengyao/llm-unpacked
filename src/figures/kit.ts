// 插图的绘图工具。所有组件插图都用这里的元件画，保证线宽、字号、圆角、颜色一致。
// 画布统一是 240 × 150。规范见 docs/DESIGN.md 的“插图”一节。

type Val = string | number | undefined | false;
const attrs = (a: Record<string, Val>) =>
  Object.entries(a)
    .filter(([, v]) => v !== undefined && v !== false)
    .map(([k, v]) => `${k}="${typeof v === 'number' ? +v.toFixed(2) : v}"`)
    .join(' ');
const el = (tag: string, a: Record<string, Val>, inner?: string) =>
  inner === undefined ? `<${tag} ${attrs(a)}/>` : `<${tag} ${attrs(a)}>${inner}</${tag}>`;
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export const W = 240;
export const H = 150;

// 卡片缩略图里的字号放大倍数。首页一行 6 张卡，插图只有约 194px 宽，原尺寸 11.5 的字会缩到 9px 多，读不清；
// 缩略图按这个倍数放大文字（图形不变），让屏幕上的字不小于 11px。画的时候用 thumbScale() 包起来设置
let TS = 1;
export function thumbScale<T>(k: number, fn: () => T): T { const old = TS; TS = k; try { return fn(); } finally { TS = old; } }

// 颜色：概念色只表示对应的概念（Q、K、V、残差流和线性注意力的状态、失败）。
// 区分色 o1–o4 只用来区分同一张图里同一类的不同个体（token、词组、请求、专家、图块、频段……），不表示概念；
// 同一张图里有概念色时，不用同色系的区分色（o1 天蓝↔Q、o2 琥珀↔K、o4 黄绿↔V、o3 玫红↔失败红）。规则见 docs/DESIGN.md“插图”。
export const C = {
  q: 'var(--c-query)',
  k: 'var(--c-key)',
  v: 'var(--c-value)',
  r: 'var(--c-residual)',
  bad: 'var(--c-bad)',
  good: 'var(--c-good)',
  ink: 'var(--fig-ink)',
  soft: 'var(--fig-soft)',
  line: 'var(--fig-line)',
  fill: 'var(--fig-fill)',
  paper: 'var(--surface)',
  o1: 'var(--c-obj-1)',
  o2: 'var(--c-obj-2)',
  o3: 'var(--c-obj-3)',
  o4: 'var(--c-obj-4)',
};
// 区分色按固定顺序取：第 i 个个体（从 0 数）。超过 4 个时只用于相邻分界（例如分词里相邻的 token），轮换使用
export const OBJ = [C.o1, C.o2, C.o3, C.o4];

// 文字用的颜色：概念色和次要灰做文字时换成同色相、更深的一档（浅色模式下对比度到 4.5），深色模式下和原色一样
const inkOf: Record<string, string> = {
  [C.soft]: 'var(--fig-text)',
  [C.k]: 'var(--c-key-ink)',
  [C.v]: 'var(--c-value-ink)',
  [C.bad]: 'var(--c-bad-ink)',
  [C.r]: 'var(--c-residual-ink)',
  [C.o1]: 'var(--c-obj-1-ink)',
  [C.o2]: 'var(--c-obj-2-ink)',
  [C.o3]: 'var(--c-obj-3-ink)',
  [C.o4]: 'var(--c-obj-4-ink)',
};
const textFill = (f: string) => inkOf[f] ?? f;

interface Paint { fill?: string; op?: number; stroke?: string; sw?: number; dash?: string; sop?: number }

export function box(x: number, y: number, w: number, h: number, o: Paint & { r?: number } = {}) {
  return el('rect', {
    x, y, width: w, height: h, rx: o.r ?? 2.5,
    fill: o.fill ?? 'none', 'fill-opacity': o.op,
    stroke: o.stroke, 'stroke-width': o.stroke ? (o.sw ?? 1.25) : undefined,
    'stroke-dasharray': o.dash, 'stroke-opacity': o.sop,
  });
}

export function line(x1: number, y1: number, x2: number, y2: number, o: Paint = {}) {
  return el('line', {
    x1, y1, x2, y2, stroke: o.stroke ?? C.line, 'stroke-width': o.sw ?? 1.25,
    'stroke-linecap': 'round', 'stroke-dasharray': o.dash, 'stroke-opacity': o.sop,
  });
}

export function path(d: string, o: Paint = {}) {
  return el('path', {
    d, fill: o.fill ?? 'none', 'fill-opacity': o.op,
    stroke: o.stroke ?? C.line, 'stroke-width': o.sw ?? 1.25,
    'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    'stroke-dasharray': o.dash, 'stroke-opacity': o.sop,
  });
}

export function dot(cx: number, cy: number, r: number, o: Paint = {}) {
  return el('circle', {
    cx, cy, r, fill: o.fill ?? C.ink, 'fill-opacity': o.op,
    stroke: o.stroke, 'stroke-width': o.stroke ? (o.sw ?? 1.25) : undefined, 'stroke-dasharray': o.dash,
  });
}

// 带箭头的线：实心小三角箭头，和论文配图一致（调研里所有来源都用实心箭头）。
// 数据流用它；“共用”“对应”这类关系用 link()，不带箭头。
export function arrow(x1: number, y1: number, x2: number, y2: number, o: Paint & { head?: number } = {}) {
  const len = Math.hypot(x2 - x1, y2 - y1) || 1;
  const ux = (x2 - x1) / len, uy = (y2 - y1) / len;
  const h = o.head ?? 4.5;
  const bx = x2 - ux * h, by = y2 - uy * h;
  const px = -uy * h * 0.5, py = ux * h * 0.5;
  const col = o.stroke ?? C.soft;
  return line(x1, y1, bx + ux * 0.5, by + uy * 0.5, { ...o, stroke: col })
    + el('path', { d: `M ${bx + px} ${by + py} L ${x2} ${y2} L ${bx - px} ${by - py} Z`, fill: col, 'fill-opacity': o.sop });
}

// 表示“共用”“对应”的细点线，不带箭头
export function link(x1: number, y1: number, x2: number, y2: number, o: Paint = {}) {
  return line(x1, y1, x2, y2, { stroke: o.stroke ?? C.soft, sw: o.sw ?? 1.25, dash: o.dash ?? '2 2.4' });
}

// 被缓存的东西画斜线阴影（DeepSeek-V2 图 3 的画法）。hatch 图案在 svg() 里定义。
// tint：这块缓存属于哪个个体（区分色），在斜线下面垫一层淡底；不给就和原来一样
export function cached(x: number, y: number, w: number, h: number, o: { fill?: string; r?: number; tint?: string; op?: number } = {}) {
  return box(x, y, w, h, { fill: o.fill ?? C.paper, stroke: C.ink, sw: 1.1, r: o.r ?? 2 })
    + (o.tint ? box(x, y, w, h, { fill: o.tint, op: o.op ?? 0.28, r: o.r ?? 2 }) : '')
    + box(x, y, w, h, { fill: 'url(#hatch)', r: o.r ?? 2 });
}

// 图例：一个斜线小方块 + 文字，画在图的右下角
export function legendCached(x: number, y: number, label = '推理时缓存') {
  return `<g class="aux">${cached(x, y - 8, 9, 9, { r: 1.5 }) + text(x + 13, y, label, { size: 11.5, anchor: 'start', fill: C.soft })}</g>`;
}

// 改变长度或维度的算子画成梯形（压缩、投影、选择）。w0 是左边高度，w1 是右边高度
export function trap(x: number, y: number, w: number, h0: number, h1: number, o: Paint = {}) {
  const c0 = y, c1 = y;  // 竖直方向居中于 y
  return path(`M ${x} ${c0 - h0 / 2} L ${x + w} ${c1 - h1 / 2} L ${x + w} ${c1 + h1 / 2} L ${x} ${c0 + h0 / 2} Z`, { fill: o.fill ?? C.fill, stroke: o.stroke ?? C.line, sw: o.sw ?? 1.1 });
}

// 小柱状图：表示打分或路由分数，被选中的柱子实色，其余淡色
export function bars(x: number, y: number, vals: number[], o: { w?: number; gap?: number; h?: number; pick?: number[]; fill?: string } = {}) {
  const w = o.w ?? 5, gap = o.gap ?? 2, H = o.h ?? 18;
  return vals.map((v, i) => box(x + i * (w + gap), y + H - v * H, w, Math.max(v * H, 1), {
    fill: o.fill ?? C.ink, op: o.pick?.includes(i) ? 0.9 : 0.22, r: 0.8,
  })).join('');
}

// 一根向量画成圆角长条，里面是格子（论文里的画法），中间可以用省略号
export function bar(x: number, y: number, n: number, o: { dir?: 'v' | 'h'; cell?: number; fill?: string; op?: number | ((i: number) => number); stroke?: string; hatch?: boolean } = {}) {
  const cell = o.cell ?? 7;
  const len = n * cell, W = o.dir === 'h' ? len : cell + 2, Hh = o.dir === 'h' ? cell + 2 : len;
  let s = box(x, y, W, Hh, { fill: C.paper, stroke: o.stroke ?? C.ink, sw: 1, r: 2.5 });
  for (let i = 0; i < n; i++) {
    const op = typeof o.op === 'function' ? o.op(i) : o.op ?? 0.75;
    const cx = o.dir === 'h' ? x + i * cell + 1 : x + 1.5;
    const cy = o.dir === 'h' ? y + 1.5 : y + i * cell + 1;
    s += box(cx, cy, o.dir === 'h' ? cell - 2 : cell - 1, o.dir === 'h' ? cell - 1 : cell - 2, { fill: o.fill ?? C.ink, op, r: 1 });
  }
  if (o.hatch) s += box(x, y, W, Hh, { fill: 'url(#hatch)', r: 2.5 });
  return s;
}

type Font = 'ui' | 'math' | 'serif' | 'mono';
const fonts: Record<Font, string> = {
  ui: 'var(--font-ui)',
  math: "KaTeX_Math, 'Times New Roman', serif",
  serif: 'var(--font-serif)',
  mono: 'var(--font-code)',
};

// aux: 补充说明。在卡片缩略图里隐藏（太小读不出），在插图总览和组件页里显示
// fixed：字放在固定大小的格子里（分词的方块、页表的编号），缩略图里也不放大，免得撑出格子
export function text(x: number, y: number, s: string, o: { size?: number; fill?: string; anchor?: 'start' | 'middle' | 'end'; weight?: number; font?: Font; aux?: boolean; fixed?: boolean } = {}) {
  const font = o.font ?? 'ui';
  return el('text', {
    class: o.aux ? 'aux' : undefined, x, y, 'font-size': (o.size ?? 12) * (o.fixed ? 1 : TS), fill: textFill(o.fill ?? C.soft),
    'text-anchor': o.anchor ?? 'middle', 'font-weight': o.weight,
    'font-family': fonts[font], 'font-style': font === 'math' ? 'italic' : undefined,
  }, esc(s));
}

// 一行字里分几段不同颜色（例如“（行, 列）”里的“行”“列”各用一种区分色）。parts 是 [文字, 颜色]，颜色不给时用 o.fill
export function spans(x: number, y: number, parts: [string, string?][], o: { size?: number; fill?: string; anchor?: 'start' | 'middle' | 'end'; font?: Font; aux?: boolean; fixed?: boolean } = {}) {
  const font = o.font ?? 'ui';
  const inner = parts.map(([s, f]) => `<tspan fill="${textFill(f ?? o.fill ?? C.soft)}">${esc(s)}</tspan>`).join('');
  return el('text', {
    class: o.aux ? 'aux' : undefined, x, y, 'font-size': (o.size ?? 12) * (o.fixed ? 1 : TS),
    'text-anchor': o.anchor ?? 'middle', 'font-family': fonts[font], 'font-style': font === 'math' ? 'italic' : undefined,
  }, inner);
}

// 数学变量：斜体，可以带下标或上标
export function math(x: number, y: number, s: string, o: { size?: number; fill?: string; anchor?: 'start' | 'middle' | 'end'; sub?: string } = {}) {
  const size = (o.size ?? 13) * TS;
  const inner = esc(s) + (o.sub ? `<tspan font-size="${size * 0.78}" dy="${size * 0.22}" font-style="normal" font-family="${fonts.ui}">${esc(o.sub)}</tspan>` : '');
  return el('text', {
    x, y, 'font-size': size, fill: textFill(o.fill ?? C.ink), 'text-anchor': o.anchor ?? 'middle',
    'font-family': fonts.math, 'font-style': 'italic',
  }, inner);
}

// 一个向量：一列（或一行）小方格
export function vec(x: number, y: number, n: number, o: { dir?: 'v' | 'h'; cell?: number; gap?: number; fill?: string; op?: number | ((i: number) => number); stroke?: string } = {}) {
  const cell = o.cell ?? 8, gap = o.gap ?? 2;
  let s = '';
  for (let i = 0; i < n; i++) {
    const op = typeof o.op === 'function' ? o.op(i) : o.op ?? 1;
    const cx = o.dir === 'h' ? x + i * (cell + gap) : x;
    const cy = o.dir === 'h' ? y : y + i * (cell + gap);
    s += box(cx, cy, cell, cell, { fill: o.fill ?? C.ink, op, stroke: o.stroke, sw: 1, r: 1.5 });
  }
  return s;
}

// 一个矩阵：fn 返回 null 表示这一格不画
export function grid(x: number, y: number, rows: number, cols: number, cell: number, gap: number, fn: (r: number, c: number) => { fill: string; op?: number; stroke?: string } | null) {
  let s = '';
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const p = fn(r, c);
    if (p) s += box(x + c * (cell + gap), y + r * (cell + gap), cell, cell, { fill: p.fill, op: p.op, stroke: p.stroke, sw: 1, r: 1.5 });
  }
  return s;
}

// 根号 d：画出来的根号，任何字体下都不会断开
export function sqrtD(x: number, y: number, size = 12, fill: string = C.ink) {
  const z = size * TS, h = z * 0.95;
  return path(`M ${x} ${y - h * 0.42} l ${z * 0.18} ${-z * 0.12} l ${z * 0.26} ${h * 0.62} l ${z * 0.34} ${-h * 1.12} h ${z * 0.78}`, { stroke: fill, sw: 1.1 })
    + math(x + z * 1.18, y, 'd', { size, fill });
}

// 固定的伪随机：保证每次构建画面一样
export const rnd = (i: number, j = 0) => ((Math.sin(i * 12.9898 + j * 78.233) * 43758.5453) % 1 + 1) % 1;

// 斜线阴影图案。每张图各自带一份，id 加图名避免同页冲突
const defs = (id: string) => `<defs><pattern id="hatch-${id}" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="4" stroke="var(--fig-ink)" stroke-width="1.1" stroke-opacity="0.6"/></pattern></defs>`;

export function svg(body: string, label: string) {
  const id = label.replace(/[^a-z0-9]/gi, '');
  // 整张画布，四周留 2 的余量
  return `<svg viewBox="-2 -2 ${W + 4} ${H + 4}" role="img" aria-label="${esc(label)}" class="fig">${defs(id)}${body.replace(/url\(#hatch\)/g, `url(#hatch-${id})`)}</svg>`;
}
