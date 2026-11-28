// 每个组件一张插图，画的是这个机制最核心的那一处结构或那一个现象。
// 规范：画布 240×150；线 1.25；方格 8~10、圆角 1.5；变量用斜体（q、k、v、h）；
// 概念色只表示对应概念；区分色（C.o1–o4、OBJ）区分同一类的不同个体；其余用中性灰。规则见 docs/DESIGN.md“插图”。
import { C, OBJ, box, line, path, dot, arrow, link, cached, legendCached, trap, text, spans, math, vec, grid, sqrtD, rnd, svg, thumbScale } from './kit';

const range = (n: number) => Array.from({ length: n }, (_, i) => i);

// 注意力头家族（MHA / MQA / GQA / MLA）共用一个模板，参照 DeepSeek-V2 图 3：
// 三行竖条，从下往上是 Q、K、V；推理时要缓存的画斜线；“共用”用无箭头的点线。
// 四张并排看，只需要数斜线条：MHA 8 对，GQA 2 对，MQA 1 对，MLA 1 条 c_KV + 1 条 k^R。
const HN = 8, BH = 22, BW = 9;
const ROW = { v: 22, k: 56, q: 92 };
function rowLabels() {
  return text(20, ROW.v + 15, 'V', { size: 12, fill: C.v, font: 'math' })
    + text(20, ROW.k + 15, 'K', { size: 12, fill: C.k, font: 'math' })
    + text(20, ROW.q + 15, 'Q', { size: 12, fill: C.q, font: 'math' });
}
function headRows(groups: number) {
  const X0 = 38, X1 = 206, hx = (i: number) => X0 + (i * (X1 - X0)) / (HN - 1);
  let s = rowLabels();
  const per = HN / groups;
  const gx = (g: number) => (hx(g * per) + hx(g * per + per - 1)) / 2;
  for (let i = 0; i < HN; i++) {
    s += box(hx(i) - BW / 2, ROW.q, BW, BH, { fill: C.q, op: 0.16, stroke: C.q, sw: 1, r: 2 });
    s += link(hx(i), ROW.q - 1, gx(Math.floor(i / per)), ROW.k + BH + 1);
  }
  for (let g = 0; g < groups; g++) {
    const x = gx(g);
    s += cached(x - BW / 2, ROW.k, BW, BH) + box(x - BW / 2, ROW.k, BW, BH, { stroke: C.k, sw: 1.25, r: 2 });
    s += link(x, ROW.k - 1, x, ROW.v + BH + 1);
    s += cached(x - BW / 2, ROW.v, BW, BH) + box(x - BW / 2, ROW.v, BW, BH, { stroke: C.v, sw: 1.25, r: 2 });
  }
  s += legendCached(38, 134, `推理时缓存 ${groups} 对`);
  return s;
}

// MLA：各头的 K、V 不缓存（不画斜线）。缓存的是右边一根 c_KV（同时生成 K 和 V，所以跨两行）
// 和一小条各头共用的 k^R。带 RoPE 时 k^R 会旋转；Kimi 的 MLA 层不旋转，但这 64 维照样缓存。
// “不旋转”和“有没有这条额外的 key”是两件事：GLM-5.3-Flash 的 qk_rope_head_dim = 0，就没有 k^R（extra = false）。
function mlaFig(rope: boolean, extra = true) {
  const X0 = 38, X1 = 166, hx = (i: number) => X0 + (i * (X1 - X0)) / (HN - 1);
  let s = rowLabels();
  for (let i = 0; i < HN; i++) {
    s += box(hx(i) - BW / 2, ROW.q, BW, BH, { fill: C.q, op: 0.16, stroke: C.q, sw: 1, r: 2 });
    s += link(hx(i), ROW.q - 1, hx(i), ROW.k + BH + 1);
    s += box(hx(i) - BW / 2, ROW.k, BW, BH, { fill: C.paper, stroke: C.k, sw: 1, r: 2 });
    s += link(hx(i), ROW.k - 1, hx(i), ROW.v + BH + 1);
    s += box(hx(i) - BW / 2, ROW.v, BW, BH, { fill: C.paper, stroke: C.v, sw: 1, r: 2 });
  }
  // 右边两个缓存槽：c_KV（512 维）跨 V、K 两行，投影出各头的 K、V；k^R（64 维）各头共用，和 K 行对齐
  const cx = 200, top = ROW.v, h = ROW.k + BH - ROW.v;
  s += cached(cx - 7, top, 14, h) + box(cx - 7, top, 14, h, { stroke: C.ink, sw: 1.25, r: 2 });
  s += math(cx, top - 7, 'c', { size: 12, fill: C.ink, sub: 'KV' });
  s += arrow(cx - 11, ROW.v + 11, X1 + 9, ROW.v + 11, { stroke: C.ink, sw: 1.25 }) + arrow(cx - 11, ROW.k + 11, X1 + 9, ROW.k + 11, { stroke: C.ink, sw: 1.25 });
  if (extra) {
    const rx = 222;
    s += cached(rx - 5, ROW.k + 6, 10, 10) + box(rx - 5, ROW.k + 6, 10, 10, { stroke: C.k, sw: 1.25, r: 2 });
    s += math(rx, ROW.k - 2, 'k', { size: 12, fill: C.k, sub: 'R' });
    s += link(rx, ROW.k + 17, rx, ROW.k + 28) + link(rx, ROW.k + 28, X0 - 6, ROW.k + 28);
  }
  s += legendCached(38, 134, !extra ? '缓存 512 维，没有额外的 key' : rope ? '缓存 512 + 64 维' : '缓存 512 + 64 维，k 不旋转');
  return s;
}

// 线性注意力的状态更新，用同一组数实际算出来：S_t = α ⊙ S_{t−1} + 写入。
// 状态初值取得很均匀，读者看到的深浅变化只来自门和写入。
// GDN 的门 α 是一个数，整块均匀变淡；KDA 的门是一行，和矩阵的列对齐，每一列淡得不一样。
// 示意特例：k 取单位向量 e₃、写入强度 β = 1，这时第 3 列被新值完全改写，其余列只按门衰减。
// 一般的 key 会按分量改动多列，图上常驻标注这个条件（审查第 27 条）。
function deltaFig(perDim: boolean) {
  const n = 5, cell = 8.4, gap = 1.4, step = cell + gap;
  const S0 = Array.from({ length: n }, (_, r) => Array.from({ length: n }, (_, c) => 0.66 + rnd(r, c) * 0.1));
  const g = perDim ? [0.15, 0.4, 0.65, 0.9, 1] : Array(n).fill(0.5);
  const kc = 2, v = [0.9, 0.2, 0.75, 0.1, 0.6];
  const S1 = S0.map((row, r) => row.map((x, c) => (c === kc ? v[r] : x * g[c])));
  const draw = (x: number, y: number, M: number[][]) => grid(x, y, n, n, cell, gap, (r, c) => ({ fill: C.r, op: 0.06 + M[r][c] * 0.85 }));
  const A = 16, B = 118, Y0 = 46;
  let s = '';
  s += draw(A, Y0, S0) + box(A - 2, Y0 - 2, n * step + 2.6, n * step + 2.6, { stroke: C.r, sw: 1, r: 2.5 });
  s += math(A + 24, Y0 + 66, 'S', { size: 13, fill: C.r, sub: 't−1' });
  // 门
  if (perDim) {
    g.forEach((gv, c) => { s += box(B + c * step, 22, cell, cell, { fill: C.ink, op: 0.1 + gv * 0.8, r: 1.5 }); });
    s += math(B - 8, 30, 'α', { size: 12, fill: C.ink, anchor: 'end' });
    s += text(B + 24, 18, '每一列一个门', { size: 11.5, fill: C.soft, aux: true });
  } else {
    s += box(B + 2 * step, 22, cell, cell, { fill: C.ink, op: 0.5, r: 1.5 });
    s += math(B + 2 * step - 6, 30, 'α', { size: 12, fill: C.ink, anchor: 'end' });
    s += text(B + 24, 18, '整块一个门', { size: 11.5, fill: C.soft, aux: true });
  }
  s += arrow(A + n * step + 6, Y0 + 24, B - 8, Y0 + 24, { stroke: C.soft });
  s += draw(B, Y0, S1) + box(B - 2, Y0 - 2, n * step + 2.6, n * step + 2.6, { stroke: C.r, sw: 1.25, r: 2.5 });
  s += box(B + kc * step - 1.2, Y0 - 1.2, cell + 2.4, n * step, { stroke: C.ink, sw: 1.1, r: 1.5 });
  s += math(B + 24, Y0 + 66, 'S', { size: 13, fill: C.r, sub: 't' });
  s += text(B + kc * step + 4, Y0 + 80, '这一列先擦后写', { size: 11.5, fill: C.ink, aux: true });
  s += text(B + kc * step + 4, Y0 + 94, '示意特例：k = e₃，β = 1', { size: 10, fill: C.soft });
  s += math(214, 40, 'q', { size: 12, fill: C.q, sub: 't' }) + arrow(214, 45, 214, 56, { stroke: C.q });
  s += arrow(B + n * step + 4, Y0 + 24, 204, Y0 + 24, { stroke: C.soft }) + math(216, Y0 + 28, 'o', { size: 12, fill: C.ink, sub: 't', anchor: 'start' });
  return s;
}

// 因果注意力矩阵（SWA、DSA、NoPE 共用）：行是当前词，列是前文；有颜色的格子表示看得到。
// 只突出最后一行（当前这个词）：它用区分色 o1，“当前词”标签同色；其余行是别的词，合成中性灰、淡一些。
const CN = 8, CC = 9.4, CG = 1.6, CS = CC + CG;
function causalAxes(x: number, y: number) {
  return text(x + (CN * CS) / 2, y - 6, '前文 →', { size: 11.5, fill: C.soft })
    + text(x - 6, y + (CN * CS) / 2 + 4, '当前词', { size: 11.5, fill: C.o1, anchor: 'end' })
    + text(x - 6, y + (CN * CS) / 2 + 20, '有色 = 看得到', { size: 11.5, fill: C.soft, anchor: 'end' });
}
function causal(x: number, y: number, on: (r: number, c: number) => boolean, opts: { focus?: boolean } = {}) {
  return grid(x, y, CN, CN, CC, CG, (r, c) => {
    if (c > r) return null;
    const last = r === CN - 1;
    if (!on(r, c)) return { fill: C.fill };
    if (last) return { fill: C.o1, op: 0.85 };
    return { fill: C.ink, op: opts.focus === false ? 0.85 : 0.4 };
  });
}

function moeFig(shared: boolean) {
    // 路由给 8 个专家打分（每行左边的横柱），只把 token 送到得分最高的两个；
    // 共享专家每个 token 都用，不经过路由。
    // 颜色：被选中的两个专家用 o1、o2（打分柱同色，深浅是分数），共享专家用 o3；其余 6 个合成中性灰
    let s = '';
    const sc = [0.3, 0.45, 0.95, 0.2, 0.35, 0.8, 0.25, 0.4], pick = [2, 5];
    const ey = (i: number) => 36 + i * 12.5;
    s += dot(16, 80, 6, { fill: C.ink, op: 0.85 });
    s += arrow(23, 80, 40, 80, { stroke: C.soft });
    s += box(42, 66, 38, 28, { fill: C.paper, stroke: C.ink, sw: 1.25, r: 4 });
    s += text(61, 84, '路由', { size: 11.5, fill: C.ink });
    s += text(61, 110, '8 选 2', { size: 11.5, fill: C.soft });
    // 共享专家：从输入点绕过路由（Qwen3 这类没有共享专家的模型不画）
    if (shared) {
    s += box(196, 18, 22, 12, { fill: C.o3, op: 0.8, r: 2.5 });
    s += text(190, 19, '共享', { size: 11.5, fill: C.o3, anchor: 'end' });
    s += path('M 16 73 V 34 H 160 Q 168 34 172 28 L 178 24 H 194', { stroke: C.ink, sw: 1.25 });
    }
    for (let i = 0; i < 8; i++) {
      const k = pick.indexOf(i), on = k >= 0, y = ey(i), col = on ? OBJ[k] : C.ink;
      s += box(152, y + 1.5, sc[i] * 38, 7, { fill: col, op: on ? 0.85 : 0.2, r: 1 });
      s += box(196, y, 22, 10, { fill: on ? col : C.fill, op: on ? 0.8 : 1, r: 2 });
      if (on) s += arrow(80, 80, 150, y + 5, { stroke: C.ink, sw: 1.25 });
    }
    s += text(171, 144, '打分', { size: 11.5, fill: C.soft });
    return s;
  }

// CSA / HCA 同一个模板（DeepSeek-V4 图 3、图 4）：
// 近处的 token 用滑动窗口原样看；远处的先压缩，每条压缩后的条目同时当 K 和 V 用，所以不用 K、V 的概念色。
// CSA：每 4 个压成 1 条，索引器打分只挑一部分；HCA：每 128 个压成 1 条，全部都看。
// 颜色：每个压缩组用一种区分色（o1、o2、o3），从原 token 到压缩条目、打分柱、底部参与注意力的条目都同色，
// 读者能跟着一组看下去；近处原样的 token 用中性灰
function compressFig(ratio: 4 | 128) {
  let s = '';
  const y0 = 22, fx = (i: number) => 20 + i * 12.2, near = 3;
  const far = 12;
  for (let i = 0; i < far; i++) s += box(fx(i), y0, 9, 13, { fill: OBJ[ratio === 4 ? Math.floor(i / 4) : i < 6 ? 0 : 1], op: 0.3, r: 1.5 });
  if (ratio === 128) s += box(fx(4) - 1, y0 - 1, 4 * 12.2 + 1, 15, { fill: C.paper }) + text(fx(6) + 2, y0 + 10, '…', { size: 12, fill: C.soft });
  for (let i = 0; i < near; i++) s += box(184 + i * 12.2, y0, 9, 13, { fill: C.ink, op: 0.7, r: 1.5 });
  s += text(197, y0 - 5, '近处', { size: 11.5, fill: C.soft });
  // 压缩：CSA 每 4 个产生一条（相邻窗口有重叠，这里简化成不重叠）；HCA 每 128 个一条
  const groups = ratio === 4 ? [[0, 3], [4, 7], [8, 11]] : [[0, 3], [8, 11]];
  const picked = ratio === 4 ? [0, 2] : [0, 1];
  const cy = y0 + 46;
  const centers: number[] = [];
  groups.forEach(([a, b], g) => {
    const xL = fx(a), xR = fx(b) + 9, xc = (xL + xR) / 2;
    centers.push(xc);
    s += path(`M ${xL} ${y0 + 16} L ${xR} ${y0 + 16} L ${xc + 7} ${y0 + 30} L ${xc - 7} ${y0 + 30} Z`, { fill: C.fill, stroke: C.line, sw: 1.1 });
    const on = picked.includes(g);
    s += cached(xc - 9, cy - 12, 18, 11, { r: 1.5, tint: OBJ[g], op: on ? 0.3 : 0.12 }) + box(xc - 9, cy - 12, 18, 11, { stroke: C.ink, sw: 1.25, r: 1.5, sop: on ? 1 : 0.35 });
    if (ratio === 4) s += box(xc - 3.5, cy + 16 - (on ? 14 : 5), 7, on ? 14 : 5, { fill: OBJ[g], op: on ? 0.85 : 0.3, r: 0.8 });
  });
  if (ratio === 4) s += text(4, cy + 4, '打分', { size: 11.5, fill: C.soft, anchor: 'start' });
  // 底部：本次参与注意力的条目 = 选中的远处条目 + 近处原样
  const by = 108;
  s += box(14, by - 4, 212, 20, { fill: C.fill, r: 4 }) + text(120, by + 30 - 4, '一起参与注意力', { size: 11.5, fill: C.soft, aux: true });
  const outs = [...picked.map((g) => centers[g]), 184, 196.2, 208.4];
  outs.forEach((x, i) => {
    const isNear = i >= picked.length;
    s += isNear ? box(x, by, 9, 12, { fill: C.ink, op: 0.7, r: 1.5 }) : cached(x - 9, by, 18, 12, { r: 1.5, tint: OBJ[picked[i]], op: 0.3 }) + box(x - 9, by, 18, 12, { stroke: C.ink, sw: 1.25, r: 1.5 });
  });
  picked.forEach((g) => { s += arrow(centers[g], ratio === 4 ? cy + 18 : cy + 1, centers[g], by - 2, { stroke: C.ink, sw: 1.1 }); });
  s += arrow(197, y0 + 15, 197, by - 2, { stroke: C.soft, sw: 1.1 });
  return s;
}

const figs: Record<string, () => string> = {
  // ── 输入 ──────────────────────────────
  tokenizer: () => {
    // Qwen3 分词器的真实切法：“大语言模型拆开讲”切成 6 段，每段一个编号。
    // 相邻的段用不同的区分色（只表示“这是另一段”，和分词工具里给 token 上色的做法一样），原句下面画同色的线对应回去
    const pieces = [['大', 22], ['语言', 34], ['模型', 34], ['拆', 22], ['开', 22], ['讲', 22]] as const;
    const cw = 15, sx = 120 - (8 * cw) / 2;
    let s = '', ci = 0;
    pieces.forEach(([t], i) => {
      const n = t.length;
      s += text(sx + (ci + n / 2) * cw, 36, t, { fixed: true, size: 15, fill: C.ink, font: 'serif' });
      s += line(sx + ci * cw + 1.5, 43, sx + (ci + n) * cw - 1.5, 43, { stroke: OBJ[i % 4], sw: 2 });
      ci += n;
    });
    s += text(120, 126, '每段对应一个编号，例如“语言” = 102064', { size: 11.5, fill: C.soft, aux: true });
    s += arrow(120, 50, 120, 66, { stroke: C.soft });
    let x = 120 - (pieces.reduce((a, [, w]) => a + w + 5, -5)) / 2;
    pieces.forEach(([t, w], i) => {
      s += box(x, 74, w, 24, { fill: OBJ[i % 4], op: 0.22, r: 3 }) + text(x + w / 2, 91, t, { fixed: true, size: 13, fill: C.ink, font: 'serif' });
      x += w + 5;
    });
    return s;
  },
  embedding: () => {
    let s = '';
    // 左：token 编号查表，取出“猫”那一行；右：向量空间里意思相近的词靠在一起。
    // 两组词用两种区分色（动物、文具），其余的点是别的词，用中性灰
    s += box(22, 30, 46, 90, { stroke: C.line, r: 3 });
    range(8).forEach((i) => { s += line(22, 41 + i * 11, 68, 41 + i * 11, { stroke: C.fill }); });
    s += box(22, 63, 46, 11, { fill: C.o1, op: 0.3, stroke: C.o1, sw: 1, r: 0 });
    s += text(45, 134, '查表', { size: 11.5 });
    s += arrow(74, 68, 104, 49, { stroke: C.soft });
    s += path('M 102 38 C 96 70, 146 92, 160 62 C 166 46, 132 28, 102 38 Z', { fill: C.o1, op: 0.1, stroke: C.o1, sw: 1, dash: '3 3' });
    s += path('M 180 36 C 168 48, 186 72, 210 66 C 226 60, 218 38, 200 34 C 192 33, 185 33, 180 36 Z', { fill: C.o2, op: 0.1, stroke: C.o2, sw: 1, dash: '3 3' });
    const pts: [number, number, string?, string?][] = [[114, 46, '猫', C.o1], [138, 58, '狗', C.o1], [118, 74, '兔', C.o1], [188, 44, '书', C.o2], [200, 58, '纸', C.o2], [176, 108], [150, 116], [206, 104], [112, 104]];
    pts.forEach(([x, y, w, c]) => {
      s += dot(x, y, w ? 3.5 : 2.5, { fill: c ?? C.soft, op: w ? 1 : 0.5 });
      if (w) s += text(x + 7, y + 3.5, w, { fixed: true, size: 11.5, fill: C.ink, anchor: 'start', font: 'serif' });
    });
    return s;
  },
  vit: () => {
    // 图片切成 3×3 块（画成一张小风景：天、太阳、山、草地、花），每块变成一个 token，带着自己的颜色排进序列，
    // 和文字 token 排成一串送进同一个模型。这里的颜色就是图片本身的颜色
    let s = '';
    const px: [string, number][] = [[C.o1, 0.3], [C.o1, 0.42], [C.o2, 0.85], [C.o1, 0.55], [C.ink, 0.3], [C.o1, 0.4], [C.o4, 0.65], [C.o4, 0.85], [C.o3, 0.75]];
    s += grid(87, 10, 3, 3, 20, 2, (r, c) => ({ fill: px[r * 3 + c][0], op: px[r * 3 + c][1] }));
    s += box(86, 9, 68, 68, { stroke: C.soft, sw: 1, r: 2 });
    s += arrow(120, 82, 120, 98, { stroke: C.soft });
    // 13 个 token 同样大小、同样间距：进了模型，图像块和文字是同一种向量
    for (let i = 0; i < 9; i++) s += box(16 + i * 16, 104, 14, 18, { fill: px[i][0], op: px[i][1], r: 1.5 });
    '这是什么'.split('').forEach((ch, i) => { const x = 16 + (9 + i) * 16; s += box(x, 104, 14, 18, { fill: C.paper, stroke: C.line, r: 1.5 }) + text(x + 7, 117.5, ch, { fixed: true, size: 11.5, fill: C.ink, font: 'serif' }); });
    s += text(86, 140, '图像块', { size: 11.5, fill: C.soft });
    s += text(190, 140, '文字', { size: 11.5, fill: C.soft });
    return s;
  },

  // ── 位置 ──────────────────────────────
  rope: () => {
    // 两个圆：同一对 q、k 放在不同位置（m=5, n=2 和 m=9, n=6），整体转过的角度不同，
    // 但两者之间的夹角一样。点积只看相隔多远。
    let s = '';
    const pair = (cx: number, cy: number, base: number, lab: string) => {
      const R = 34, kA = base, qA = base - 0.8;
      let o = dot(cx, cy, R, { fill: 'none', stroke: C.line });
      o += arrow(cx, cy, cx + Math.cos(kA) * R, cy + Math.sin(kA) * R, { stroke: C.k, sw: 2 });
      o += arrow(cx, cy, cx + Math.cos(qA) * R, cy + Math.sin(qA) * R, { stroke: C.q, sw: 2 });
      o += path(`M ${cx + Math.cos(kA) * 20} ${cy + Math.sin(kA) * 20} A 20 20 0 0 0 ${cx + Math.cos(qA) * 20} ${cy + Math.sin(qA) * 20}`, { stroke: C.ink, sw: 1.25 });
      o += math(cx + Math.cos(qA) * (R + 9), cy + Math.sin(qA) * (R + 9) + 4, 'q', { size: 12, fill: C.q });
      o += math(cx + Math.cos(kA) * (R + 9), cy + Math.sin(kA) * (R + 9) + 4, 'k', { size: 12, fill: C.k });
      o += dot(cx, cy, 2.2, { fill: C.ink });
      o += text(cx, cy + R + 18, lab, { size: 11.5, fill: C.soft, font: 'math' });
      return o;
    };
    s += pair(62, 68, -0.35, 'm=5, n=2') + pair(176, 68, -1.55, 'm=9, n=6');
    s += text(120, 142, '位置不同，夹角一样', { size: 11.5, fill: C.ink });
    return s;
  },
  yarn: () => {
    // 三个频率的维度：高频不动，低频按比例拉长，中间的拉长一点（YaRN 按频率分段处理）
    // 三个频段用区分色 o1、o2、o3（从高频到低频），拉长前的原曲线是浅灰
    let s = '';
    const x0 = 22, x1 = 220, Lx = 104;
    s += line(Lx, 22, Lx, 124, { stroke: C.soft, dash: '3 3' }) + text(Lx, 138, '训练长度', { size: 11.5 });
    const rows = [{ y: 40, f: 5, s: 1, w: 1.25 }, { y: 76, f: 14, s: 1.6, w: 1.25 }, { y: 110, f: 30, s: 3, w: 2 }];
    rows.forEach((r, i) => {
      let a = `M ${x0} ${r.y}`, b = `M ${x0} ${r.y}`;
      for (let x = x0; x <= x1; x += 1.5) {
        a += ` L ${x} ${r.y - Math.sin((x - x0) / r.f) * 9}`;
        b += ` L ${x} ${r.y - Math.sin((x - x0) / (r.f * r.s)) * 9}`;
      }
      if (r.s > 1) s += path(a, { stroke: C.line, sw: 1 });
      s += path(b, { stroke: OBJ[i], sw: r.w });
    });
    s += text(x1, 24, '高频不动', { size: 11.5, anchor: 'end', fill: C.o1 });
    s += text(x1, 132, '低频拉长', { size: 11.5, anchor: 'end', fill: C.o3 });
    return s;
  },
  nope: () => {
    // 注意力照常是因果的，只是没有位置编码这一路：位置只能靠“只看前文”的遮罩间接推出来
    const x = 120, y = 30;
    let s = causalAxes(x, y) + causal(x, y, () => true);
    s += box(18, 58, 56, 22, { stroke: C.soft, dash: '3 3', r: 11 });
    s += text(46, 73, 'RoPE', { size: 11.5, fill: C.soft });
    s += line(22, 76, 70, 62, { stroke: C.soft, sw: 1.25 });
    return s;
  },

  // ── 注意力：基础 ──────────────────────
  attention: () => {
    // 当前词的 q 和前文每个 k 打分，softmax 成权重（柱子），按权重把 v 加起来，得到输出 o
    let s = '';
    const w = [0.08, 0.5, 0.12, 0.22, 0.08];
    const xs = w.map((_, i) => 62 + i * 30);
    s += math(46, 36, 'k', { size: 12, fill: C.k }) + math(46, 110, 'v', { size: 12, fill: C.v });
    s += dot(22, 70, 9, { fill: C.q }) + math(22, 74.5, 'q', { size: 12, fill: C.paper });
    s += arrow(32, 70, 52, 70, { stroke: C.soft });
    xs.forEach((x, i) => {
      s += box(x, 24, 14, 14, { fill: C.k, op: 0.85, r: 2 });
      s += box(x + 3, 88 - w[i] * 60, 8, Math.max(w[i] * 60, 1.5), { fill: C.ink, op: i === 1 ? 0.85 : 0.3, r: 1 });
      s += box(x, 98, 14, 14, { fill: C.v, op: 0.2 + w[i] * 1.4, r: 2 });
      s += line(x + 7, 113, 200, 132, { stroke: C.v, sw: 0.6 + w[i] * 5, sop: 0.35 + w[i] });
    });
    s += line(56, 88, 206, 88, { stroke: C.line });
    s += text(222, 74, '权重', { size: 11.5, fill: C.soft, anchor: 'end' });
    s += dot(204, 132, 8, { fill: C.paper, stroke: C.soft }) + text(204, 136.5, 'Σ', { size: 12, fill: C.ink });
    s += arrow(213, 132, 226, 132, { stroke: C.soft });
    s += box(228, 125, 10, 14, { fill: C.ink, op: 0.85, r: 2 });
    s += math(233, 119, 'o', { size: 12, fill: C.ink });
    return s;
  },
  'attention-scaling': () => {
    // 同一组分数：不缩放时放大 √d 倍，softmax 塌到一个词；除以 √d 后起伏正常。最高的始终是同一个词。
    const z = [0.35, 0.95, -0.4, 0.55, 0.1, 1.35];
    const soft = (c: number) => { const e = z.map((x) => Math.exp(x * c)); const t = e.reduce((a, b) => a + b, 0); return e.map((x) => x / t); };
    const top = z.indexOf(Math.max(...z));
    const bars = (x0: number, v: number[], hi: boolean) => v.map((p, i) => box(x0 + i * 12, 108 - p * 70, 9, Math.max(p * 70, 1), { fill: hi && i === top ? C.bad : C.ink, op: i === top ? (hi ? 1 : 0.8) : 0.4, r: 1 })).join('');
    let s = bars(26, soft(8), true) + line(22, 108, 100, 108, { stroke: C.soft });
    s += bars(140, soft(1), false) + line(136, 108, 214, 108, { stroke: C.soft });
    s += text(61, 128, '不缩放', { size: 11.5 });
    s += text(166, 128, '除以', { size: 11.5, anchor: 'end' }) + sqrtD(170, 128, 11.5, C.soft);
    s += arrow(106, 72, 128, 72, { stroke: C.soft });
    return s;
  },

  'attention-sink': () => {
    // 左：没有 sink，用不完的权重堆在第一个 token 上（第一列很深）；
    // 右：多一列可学习的 sink（虚线），多余的权重有了去处，第一列恢复正常。
    // 颜色：第一个词这一列用 o1、sink 这一列用 o2，深浅是权重；其余的词合成中性灰
    let s = '';
    const n = 5, c = 12, g = 1.8, st = c + g;
    const mat = (x: number, y: number, sink: boolean) => {
      let o = '';
      for (let r = 0; r < n; r++) for (let k = 0; k <= r; k++) {
        const op = !sink && k === 0 ? 0.85 : 0.15 + rnd(r, k + (sink ? 7 : 0)) * 0.35;
        o += box(x + k * st, y + r * st, c, c, { fill: k === 0 ? C.o1 : C.ink, op, r: 1.5 });
      }
      if (sink) for (let r = 0; r < n; r++) o += box(x - st, y + r * st, c, c, { fill: C.o2, op: 0.8, stroke: C.ink, sw: 1, dash: '2 1.5', r: 1.5 });
      return o;
    };
    s += mat(22, 34, false) + text(56, 24, '堆在第一个词', { size: 11.5, fill: C.ink });
    s += text(22 + st / 2 - 1, 120, '第一个词', { size: 11.5, fill: C.o1, anchor: 'start' });
    s += mat(158, 34, true) + text(178, 24, '另加 sink', { size: 11.5, fill: C.ink });
    s += text(158 - st + 6, 120, 'sink', { size: 11.5, fill: C.o2 });
    s += text(120, 142, '用不完的权重有了去处', { size: 11.5, fill: C.soft, aux: true });
    return s;
  },

  // ── 注意力：少存 KV ────────────────────
  mha: () => headRows(8),
  mqa: () => headRows(1),
  gqa: () => headRows(2),
  mla: () => mlaFig(true),

  // ── 注意力：少看几个词 ──────────────────
  swa: () => {
    // 每个词只看最近 w 个（含自己）
    const x = 104, y = 30, w = 3;
    let s = causalAxes(x, y) + causal(x, y, (r, c) => r - c < w);
    const yb = y + CN * CS + 4;
    s += path(`M ${x + (CN - w) * CS} ${yb} v 4 h ${w * CS - CG} v -4`, { stroke: C.ink, sw: 1.1 });
    s += math(x + (CN - w / 2) * CS, yb + 16, 'w', { size: 12, fill: C.ink });
    return s;
  },
  dsa: () => {
    // 索引器先给前文打分，每个词只挑得分最高的 k 个（这里 k = 3）
    const x = 104, y = 30, k = 3;
    const score = (r: number, c: number) => rnd(r, c * 7 + 3);
    const pick = (r: number) => Array.from({ length: r + 1 }, (_, c) => c).sort((a, b) => score(r, b) - score(r, a)).slice(0, k);
    const chosen = Array.from({ length: CN }, (_, r) => new Set(pick(r)));
    let s = causalAxes(x, y) + causal(x, y, (r, c) => chosen[r].has(c));
    // 最后一行的打分柱，和列对齐；是当前词的分数，所以和最后一行同色（o1），深浅表示有没有被挑中
    const last = CN - 1, yb = y + CN * CS + 4;
    for (let c = 0; c <= last; c++) {
      const v = 0.2 + rnd(last, c * 7 + 3) * 0.8;
      s += box(x + c * CS + 1.5, yb + 20 - v * 16, CC - 3, v * 16, { fill: C.o1, op: chosen[last].has(c) ? 0.85 : 0.25, r: 0.8 });
    }
    s += text(x - 6, yb + 17, '打分', { size: 11.5, fill: C.soft, anchor: 'end' });
    return s;
  },
  csa: () => compressFig(4),
  hca: () => compressFig(128),

  // ── 注意力：不存 KV ────────────────────
  'gated-deltanet': () => deltaFig(false),
  kda: () => deltaFig(true),

  // ── FFN ───────────────────────────────
  swiglu: () => {
    // x（d 维）投到两路 d_ff 维：上面是值，下面过 SiLU 当门；逐项相乘后，再投回 d 维
    // 两路分支用区分色：值 o1、门 o2，深浅是每一项的大小；相乘以后的结果和输入输出用中性墨色
    let s = '';
    const cell = 8, gap = 1.6, st = cell + gap;
    const row = (x: number, y: number, n: number, fill: string, op: (i: number) => number) => vec(x, y, n, { dir: 'h', cell, gap, fill, op });
    const gate = [0.85, 0.05, 0.6, 0.9, 0.1, 0.7];
    // 输入 x：竖排 4 格
    s += vec(14, 52, 4, { cell, gap, fill: C.ink, op: (i) => 0.35 + rnd(i) * 0.4 }) + math(18, 102, 'x', { size: 12, fill: C.soft });
    s += arrow(26, 58, 44, 34, { stroke: C.soft }) + arrow(26, 84, 44, 104, { stroke: C.soft });
    s += row(48, 26, 6, C.o1, (i) => 0.3 + rnd(i, 3) * 0.55) + text(48, 20, '值', { size: 11.5, fill: C.o1, anchor: 'start' });
    s += row(48, 100, 6, C.o2, (i) => 0.06 + gate[i] * 0.8) + text(48, 124, 'SiLU', { size: 11.5, fill: C.o2, anchor: 'start' });
    const mx = 48 + 3 * st - 1;
    s += dot(mx, 67, 7, { fill: C.paper, stroke: C.soft }) + text(mx, 71, '⊙', { size: 11.5, fill: C.ink });
    s += arrow(mx, 37, mx, 58, { stroke: C.soft }) + arrow(mx, 97, mx, 76, { stroke: C.soft });
    s += arrow(mx + 9, 67, 116, 67, { stroke: C.soft });
    s += vec(120, 38, 6, { cell, gap, fill: C.ink, op: (i) => 0.06 + gate[i] * (0.3 + rnd(i, 3) * 0.55) });
    s += math(124, 108, 'd', { size: 12, fill: C.soft, sub: 'ff' });
    s += trap(134, 67, 40, 58, 38);
    s += vec(180, 48, 4, { cell, gap, fill: C.ink, op: (i) => 0.35 + rnd(i, 9) * 0.4 }) + math(184, 98, 'd', { size: 12, fill: C.soft });
    s += text(154, 108, '投回', { size: 11.5, fill: C.soft });
    return s;
  },
  moe: () => moeFig(true),

  'hyper-connections': () => {
    // 左：一条残差流，子层 F 分出去再加回；右：4 条残差流，F 从 4 条读、往 4 条写，层与层之间用一个 4×4 矩阵混合。
    // 左边那一条是残差紫；右边 4 条是 4 个个体，用区分色 o1–o4，混合矩阵第 i 行（输出到第 i 条流）同色，深浅是混合权重
    let s = '';
    s += arrow(12, 98, 96, 98, { stroke: C.r, sw: 2, head: 5 });
    s += path('M 32 98 V 56 H 40', { stroke: C.soft }) + box(40, 44, 28, 24, { fill: C.paper, stroke: C.soft, r: 3 }) + math(54, 60, 'F', { size: 12 });
    s += path('M 68 56 H 78 V 94', { stroke: C.soft }) + dot(78, 98, 3.5, { fill: C.paper, stroke: C.r, sw: 1.1 });
    s += text(54, 124, '1 条', { size: 11.5, fill: C.soft });
    const lanes = [86, 94, 102, 110];
    lanes.forEach((y, i) => { s += line(112, y, 232, y, { stroke: OBJ[i], sw: 1.5 }); });
    s += grid(118, 30, 4, 4, 8, 1.5, (r, k) => ({ fill: OBJ[r], op: r === k ? 0.85 : 0.12 + rnd(r, k) * 0.25 }));
    s += text(113, 50, '混合', { size: 11.5, fill: C.soft, anchor: 'end' });
    s += box(184, 34, 28, 24, { fill: C.paper, stroke: C.soft, r: 3 }) + math(198, 50, 'F', { size: 12 });
    lanes.forEach((y) => { s += line(172, y, 190, 58, { stroke: C.soft, sw: 0.9 }); s += line(206, 58, 224, y, { stroke: C.soft, sw: 0.9 }); });
    s += text(172, 126, '4 条', { size: 11.5, fill: C.soft });
    s += text(120, 141, '混合矩阵：数不小于 0，每行每列和为 1', { size: 11.5, fill: C.soft, aux: true });
    return s;
  },

  // ── 残差与归一化 ──────────────────────
  residual: () => {
    // 左：没有残差，每一层都把向量整个换掉，信号只能一条路穿过所有层；
    // 右：有残差，每层只算一个改动量加回主干，主干上多了一条不经过任何子层的直通路径。
    // 不画梯度大小：残差保证的是有一条直通路径，不保证每层梯度一样大
    let s = '';
    s += text(58, 18, '没有残差', { size: 11.5, fill: C.ink });
    for (let i = 0; i < 4; i++) {
      const x = 14 + i * 26;
      s += box(x, 52, 18, 18, { fill: C.paper, stroke: C.soft, r: 2.5 }) + math(x + 9, 65, 'F', { size: 11 });
      if (i < 3) s += arrow(x + 19, 61, x + 25, 61, { stroke: C.soft });
    }
    s += text(58, 96, '每层整个换掉', { size: 11.5, aux: true });
    s += text(178, 18, '有残差', { size: 11.5, fill: C.ink });
    s += arrow(128, 82, 232, 82, { stroke: C.r, sw: 2, head: 5 });
    for (let i = 0; i < 4; i++) {
      const x = 134 + i * 24;
      s += box(x, 42, 16, 16, { fill: C.paper, stroke: C.soft, r: 2.5 }) + math(x + 8, 54, 'F', { size: 10.5 });
      s += line(x + 4, 82, x + 4, 58, { stroke: C.soft });
      s += arrow(x + 12, 58, x + 12, 78.5, { stroke: C.soft });
      s += dot(x + 12, 82, 3.5, { fill: C.paper, stroke: C.r, sw: 1.1 });
    }
    s += text(180, 104, '直通的主干', { size: 11.5, fill: C.r });
    s += text(180, 120, '每层只加一个改动量', { size: 11.5, aux: true });
    return s;
  },
  rmsnorm: () => {
    // 同一个向量：LayerNorm 先减均值再除以标准差；RMSNorm 不减均值，只除以均方根。
    // 画成一排分量，左边原始（有正有负、整体偏移），右边两种归一化后的结果，虚线是 0。
    // 两种归一化是两个个体：LayerNorm 用 o1、RMSNorm 用 o2，原始向量用中性墨色
    let s = '';
    const vals = [1.6, 2.4, 0.9, 2.9, 1.3, 2.1];
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const rms = Math.sqrt(vals.reduce((a, b) => a + b * b, 0) / vals.length);
    const sd = Math.sqrt(vals.reduce((a, b) => a + (b - mean) ** 2, 0) / vals.length);
    const col = (x0: number, vs: number[], k: number, label: string, fill: string, op: number) => {
      let o = line(x0 - 4, 82, x0 + 6 * 10 + 2, 82, { stroke: C.line, dash: '2 2' });
      vs.forEach((v, i) => { const h = v * k; o += box(x0 + i * 10, h >= 0 ? 82 - h : 82, 7, Math.abs(h), { fill, op, r: 1 }); });
      return o + text(x0 + 29, 128, label, { size: 11.5, fill: fill === C.ink ? C.soft : fill });
    };
    s += col(14, vals, 16, '原始', C.ink, 0.45);
    s += col(92, vals.map((v) => (v - mean) / sd), 22, 'LayerNorm', C.o1, 0.75);
    s += col(170, vals.map((v) => v / rms), 26, 'RMSNorm', C.o2, 0.85);
    s += text(120, 146, '减均值、除标准差 / 只除均方根', { size: 11.5, aux: true });
    return s;
  },
  'qk-norm': () => {
    // Qwen3 的 QK-Norm 是 RMSNorm：把 q、k 每个分量的均方根调到 1，长度落到半径约 √d 的圆附近（再乘逐维权重）。
    // 归一化前长短不一（虚线），之后都落在这个圆附近，点积的大小就不会因为某个向量特别长而失控。
    let s = '';
    const cx = 108, cy = 76, R = 44;
    s += dot(cx, cy, R, { fill: 'none', stroke: C.soft, dash: '3 3' });
    const q0 = -0.55, k0 = -2.35;
    s += line(cx, cy, cx + Math.cos(q0) * 72, cy + Math.sin(q0) * 72, { stroke: C.q, sw: 1.25, dash: '3 3' });
    s += line(cx, cy, cx + Math.cos(k0) * 24, cy + Math.sin(k0) * 24, { stroke: C.k, sw: 1.25, dash: '3 3' });
    s += arrow(cx, cy, cx + Math.cos(q0) * R, cy + Math.sin(q0) * R, { stroke: C.q, sw: 2 });
    s += arrow(cx, cy, cx + Math.cos(k0) * R, cy + Math.sin(k0) * R, { stroke: C.k, sw: 2 });
    s += math(cx + Math.cos(q0) * 78, cy + Math.sin(q0) * 78, 'q', { size: 12, fill: C.q });
    s += math(cx + Math.cos(k0) * R - 8, cy + Math.sin(k0) * R - 2, 'k', { size: 12, fill: C.k });
    s += text(cx + R - 12, cy + 44, 'γ = 1 时半径 √d', { size: 11.5, anchor: 'start', aux: true });
    s += text(120, 140, '虚线：归一化前长短不一', { size: 11.5, aux: true });
    return s;
  },

  'ngram-embedding': () => {
    // 最近几个 token 的组合（n-gram）哈希成地址，查一张很大的表，只读出几行。
    // 按 Engram 式 3–5：取回的向量分成 k、v 两路；门 α 由当前隐藏状态 h_t 和 k 一起算（σ），
    // 再和 v 相乘，加进残差流。投影和卷积省略不画。残差流画成竖线，h_t 取自加回点之前。
    // 颜色：括起来的 n-gram（大发明）和它查到的行用同一种区分色 o1；k、v 用概念色；图里有 K 橙、V 绿，所以不用 o2、o4
    let s = '';
    '四大发明'.split('').forEach((ch, i) => { s += box(14 + i * 24, 30, 20, 22, i > 0 ? { fill: C.o1, op: 0.25, r: 2 } : { fill: C.paper, stroke: C.line, r: 2 }) + text(24 + i * 24, 46, ch, { fixed: true, size: 12.5, fill: C.ink, font: 'serif' }); });
    s += path('M 38 25 V 20 H 108 V 25', { stroke: C.ink, sw: 1.1 });
    s += arrow(74, 56, 74, 70, { stroke: C.soft }) + text(80, 67, '哈希', { size: 11.5, fill: C.soft, anchor: 'start' });
    s += box(46, 74, 56, 64, { stroke: C.soft, r: 3 });
    for (let i = 1; i < 8; i++) s += line(46, 74 + i * 8, 102, 74 + i * 8, { stroke: C.fill });
    [2, 5].forEach((i) => { s += box(47, 75 + i * 8, 54, 7, { fill: C.o1, op: 0.85, r: 0 }); });
    s += line(102, 100, 116, 100, { stroke: C.soft }) + dot(116, 100, 2, { fill: C.soft });
    s += path('M 116 100 V 62 H 149', { stroke: C.soft }) + math(121, 80, 'k', { size: 11.5, anchor: 'start', fill: C.k });
    s += path('M 116 100 V 116 H 151', { stroke: C.soft }) + math(128, 112, 'v', { size: 11.5, anchor: 'start', fill: C.v });
    s += dot(158, 62, 8, { fill: C.paper, stroke: C.soft }) + math(158, 66, 'σ', { size: 11.5 });
    s += text(158, 46, '门', { size: 11.5, fill: C.soft });
    s += path('M 210 62 H 170', { stroke: C.soft, sw: 1, dash: '2.5 2.5' }) + arrow(172, 62, 167, 62, { stroke: C.soft });
    s += math(190, 56, 'h', { size: 11.5, fill: C.ink, sub: 't' });
    s += arrow(158, 70, 158, 109, { stroke: C.soft }) + math(163, 92, 'α', { size: 11.5, anchor: 'start' });
    s += dot(158, 116, 6, { fill: C.paper, stroke: C.soft }) + text(158, 120, '×', { size: 11, fill: C.ink });
    s += arrow(164, 116, 207, 116, { stroke: C.soft });
    s += arrow(212, 26, 212, 134, { stroke: C.r, sw: 2, head: 5 }) + text(212, 18, '残差流', { size: 11.5, fill: C.r });
    s += dot(212, 116, 4.5, { fill: C.paper, stroke: C.r, sw: 1.1 });
    s += text(160, 146, '省略了投影和卷积', { size: 11.5, fill: C.soft, aux: true });
    return s;
  },

  // ── 输出 ──────────────────────────────
  sampling: () => {
    // 不总选最高的：按概率抽，这次抽到了第二名。这里的概率是示意，不是某个模型的实测输出，抽中的那一项也只是可能的结果之一
    // 颜色：抽中的那个词用区分色 o1，其余候选合成中性灰
    let s = '';
    const ps = [['小说', 0.38], ['杂志', 0.21], ['漫画', 0.12], ['笔记本', 0.08], ['其他', 0.21]] as const;
    ps.forEach(([w, p], i) => {
      const y = 24 + i * 21;
      s += text(64, y + 9.5, w, { size: 11.5, fill: i === 4 ? C.soft : C.ink, anchor: 'end', font: i === 4 ? 'ui' : 'serif' });
      s += box(72, y, p * 260, 13, i === 1 ? { fill: C.o1, op: 0.85, r: 2 } : { fill: C.ink, op: i === 4 ? 0.12 : 0.3, r: 2 });
      s += text(78 + p * 260, y + 10, `${Math.round(p * 100)}%`, { size: 11.5, anchor: 'start' });
    });
    s += line(72, 20, 72, 128, { stroke: C.soft });
    s += path('M 210 51 L 158 51', { stroke: C.ink, sw: 1 }) + text(212, 55, '抽到', { size: 11.5, anchor: 'start', fill: C.ink });
    s += text(120, 144, '示意概率，不是模型实测；抽中的也只是可能的结果之一', { size: 11.5, aux: true });
    return s;
  },
  mtp: () => {
    // DeepSeek-V3 的 MTP 是串联的：主模型预测下一个 token，MTP 模块接着主模型的表示，再往后预测一个。
    // 三个 token 用区分色 o1、o2、o3：t_{i+1} 既是主模型的输出、又是 MTP 模块的输入，两处同色
    let s = '';
    s += box(26, 52, 72, 40, { fill: C.paper, stroke: C.ink, sw: 1.25, r: 4 }) + text(62, 76, '主模型', { size: 11.5, fill: C.ink });
    s += box(138, 52, 72, 40, { fill: C.paper, stroke: C.ink, sw: 1.25, r: 4 }) + text(174, 76, 'MTP 模块', { size: 11.5, fill: C.ink });
    s += arrow(100, 72, 136, 72, { stroke: C.ink, sw: 1.25 }) + math(118, 66, 'h', { size: 11.5, fill: C.soft });
    s += arrow(62, 120, 62, 94, { stroke: C.soft }) + math(62, 134, 't', { size: 12, fill: C.o1, sub: 'i' });
    s += arrow(174, 120, 174, 94, { stroke: C.soft }) + math(174, 134, 't', { size: 12, fill: C.o2, sub: 'i+1' });
    s += arrow(62, 50, 62, 30, { stroke: C.ink }) + math(62, 22, 't', { size: 12, fill: C.o2, sub: 'i+1' });
    s += arrow(174, 50, 174, 30, { stroke: C.ink }) + math(174, 22, 't', { size: 12, fill: C.o3, sub: 'i+2' });
    s += link(80, 20, 156, 20) + text(118, 14, '共享输出头', { size: 11.5 });
    return s;
  },

  // ── 工程实现 ──────────────────────────
  'kv-cache': () => {
    // 前文每个词的 K、V 算一次就存下来（斜线）；新词只算自己这一行追加进去。
    // 新词的 q 要和前面每一行都打分，用完就丢，所以不缓存 q。
    let s = '';
    const rows = 6, y0 = 22, rh = 15, xK = 54, xV = 102, w = 42;
    s += math(xK + w / 2, y0 - 4, 'K', { size: 12, fill: C.k }) + math(xV + w / 2, y0 - 4, 'V', { size: 12, fill: C.v });
    for (let i = 0; i < rows; i++) {
      const y = y0 + 4 + i * rh, last = i === rows - 1;
      if (!last) {
        s += cached(xK, y, w, 11) + box(xK, y, w, 11, { stroke: C.k, sw: 1.1, r: 2 });
        s += cached(xV, y, w, 11) + box(xV, y, w, 11, { stroke: C.v, sw: 1.1, r: 2 });
      } else {
        s += box(xK, y, w, 11, { fill: C.k, op: 0.85, r: 2 }) + box(xV, y, w, 11, { fill: C.v, op: 0.85, r: 2 });
      }
      s += line(152, y + 5.5, 184, y0 + 4 + (rows - 1) * rh + 5.5, { stroke: C.q, sw: 1, sop: 0.55 });
    }
    s += box(184, y0 + 4 + (rows - 1) * rh - 3, 26, 17, { stroke: C.q, sw: 1.25, dash: '3 2', r: 3 });
    s += math(197, y0 + 4 + (rows - 1) * rh + 10, 'q', { size: 12, fill: C.q });
    s += text(197, y0 + 4 + rows * rh + 14, '用完就丢', { size: 11.5, fill: C.soft });
    s += text(48, y0 + 4 + (rows - 1) * rh + 9, '新', { size: 11.5, fill: C.ink, anchor: 'end' });
    s += legendCached(54, 136, '推理时缓存');
    return s;
  },
  'paged-attention': () => {
    // 一个请求的 4 个逻辑块按顺序排；存进显存时散在不同的物理块里。序号对应，连线会交叉。
    // 4 个块用区分色 o1–o4（淡底），逻辑块和它所在的物理块同色；别的请求的块是中性灰
    let s = '';
    const lx = 16, ly = 30;
    const px = 104, py = 24, cw = 22, ch = 17, cols = 5, gx = 3, gy = 4;
    const mine: [number, number][] = [[2, 1], [0, 3], [3, 0], [1, 4]];
    const other: [number, number][] = [[0, 0], [1, 1], [2, 3], [3, 2], [0, 4], [1, 2]];
    const cellX = (c: number) => px + c * (cw + gx), cellY = (r: number) => py + r * (ch + gy);
    mine.forEach(([r, c], i) => { s += link(lx + 34, ly + i * 21 + 8, cellX(c), cellY(r) + ch / 2, { stroke: C.ink, sw: 1 }); });
    for (let i = 0; i < 4; i++) { s += box(lx, ly + i * 21, 34, 16, { fill: OBJ[i], op: 0.3, r: 2 }); s += text(lx + 17, ly + i * 21 + 12, String(i), { fixed: true, size: 11.5, fill: C.ink, font: 'mono' }); }
    s += text(lx + 17, 128, '逻辑块', { size: 11.5 });
    for (let r = 0; r < 4; r++) for (let c = 0; c < cols; c++) {
      const mi = mine.findIndex(([a, b]) => a === r && b === c), isOther = other.some(([a, b]) => a === r && b === c);
      s += box(cellX(c), cellY(r), cw, ch, mi >= 0 ? { fill: OBJ[mi], op: 0.3, r: 2 } : { fill: isOther ? C.ink : C.fill, op: isOther ? 0.22 : 1, r: 2 });
      if (mi >= 0) s += text(cellX(c) + cw / 2, cellY(r) + 12.5, String(mi), { size: 11.5, fill: C.ink, font: 'mono' });
    }
    s += text(px + 2.5 * (cw + gx), 128, '物理块', { size: 11.5 });
    s += box(176, 136, 8, 8, { fill: C.ink, op: 0.22, r: 1.5 }) + text(188, 143.5, '别的请求', { size: 11.5, anchor: 'start', aux: true });
    return s;
  },
  'radix-attention': () => {
    // 前缀树：开头相同的请求共用前面的节点。命中的节点画斜线（KV 已缓存），新加入的实线框，被淘汰的虚线加 ×。
    // 两个请求各自独有的结尾（问题 1、问题 2）用区分色 o1、o2，读者看得出它们共用上面的节点；
    // 图里有失败红（×），所以不用 o3
    let s = '';
    const node = (x: number, y: number, t: string, kind: 'hit' | 'new' | 'evict', tint?: string) => {
      let o = '';
      if (kind === 'hit') o += cached(x - 26, y - 10, 52, 20, { r: 4, tint }) + box(x - 26, y - 10, 52, 20, { stroke: C.ink, sw: 1.25, r: 4 });
      if (kind === 'new') o += box(x - 26, y - 10, 52, 20, { fill: C.paper, r: 4 }) + (tint ? box(x - 26, y - 10, 52, 20, { fill: tint, op: 0.28, r: 4 }) : '') + box(x - 26, y - 10, 52, 20, { stroke: C.ink, sw: 1.5, r: 4 });
      if (kind === 'evict') o += box(x - 26, y - 10, 52, 20, { stroke: C.soft, dash: '3 2', r: 4 }) + path(`M ${x + 30} ${y - 4} l 7 7 m 0 -7 l -7 7`, { stroke: C.bad, sw: 1.25 });
      return o + text(x, y + 4, t, { size: 11.5, fill: kind === 'evict' ? C.soft : C.ink });
    };
    s += line(120, 38, 70, 60, { stroke: C.soft }) + line(120, 38, 170, 60, { stroke: C.soft });
    s += line(70, 80, 40, 98, { stroke: C.soft }) + line(70, 80, 100, 98, { stroke: C.soft });
    s += node(120, 28, '系统提示', 'hit') + node(70, 70, '文档 A', 'hit') + node(170, 70, '文档 B', 'evict');
    s += node(40, 108, '问题 1', 'hit', C.o1) + node(100, 108, '问题 2', 'new', C.o2);
    return s;
  },
  hicache: () => {
    // 三层存储等宽排开：显存放不下的 KV 块挪到内存、再到外部存储（SSD、分布式存储等）；要用时再取回显存。
    // 三层存储用区分色 o1、o2、o3：层名和这一层存着的块（斜线下的淡底）同色，空位是中性灰
    let s = '';
    const tiers = ['显存', '内存', '外部存储'];
    tiers.forEach((t, i) => {
      const y = 24 + i * 36;
      s += text(54, y + 15, t, { size: 11.5, fill: OBJ[i], anchor: 'end' });
      for (let j = 0; j < 6; j++) {
        const used = i === 0 ? j < 6 : i === 1 ? j < 4 : j < 2;
        s += used ? cached(60 + j * 22, y + 2, 18, 18, { r: 2, tint: OBJ[i] }) + box(60 + j * 22, y + 2, 18, 18, { stroke: C.ink, sw: 1.1, r: 2 }) : box(60 + j * 22, y + 2, 18, 18, { fill: C.fill, r: 2 });
      }
    });
    s += arrow(196, 30, 196, 100, { stroke: C.soft, sw: 1.25 }) + arrow(212, 100, 212, 30, { stroke: C.ink, sw: 1.25 });
    s += text(238, 140, '挪出 / 取回', { size: 11.5, anchor: 'end' });
    return s;
  },
  'flash-attention': () => {
    // N×N 的分数表从不存下来（虚线框）。每次把 Q、K、V 的一块搬进 SRAM，现算这一小块分数，
    // 按在线 softmax 更新这一行的最大值和行和、重缩放已有输出，再乘 V 累加进 O。
    // 写到显存的是 O 和每行的两个统计量（m、ℓ）；图里只画主要输出 O，统计量省略。
    let s = '';
    const x = 56, y = 34, n = 76;
    s += box(x, y, n, n, { stroke: C.soft, dash: '3 3', r: 2 });
    s += text(x + n / 2, y + n / 2 + 4, 'N×N', { size: 11.5, fill: C.soft });
    s += text(x + n / 2, y + n + 14, '不存下来', { size: 11.5 });
    s += box(x - 14, y, 9, n, { fill: C.paper, stroke: C.q, sw: 1.1, r: 2 }) + box(x - 14, y + 38, 9, 19, { fill: C.q, op: 0.85, r: 2 });
    s += box(x, y - 14, n, 9, { fill: C.paper, stroke: C.k, sw: 1.1, r: 2 }) + box(x + 19, y - 14, 19, 9, { fill: C.k, op: 0.85, r: 2 });
    s += math(x - 9.5, y + n + 14, 'Q', { size: 12, fill: C.q });
    s += math(x + n + 6, y - 6, 'K', { size: 12, fill: C.k, anchor: 'start' });
    const sx = 166, sy = 30, sw = 62, sh = 54;
    s += box(sx, sy, sw, sh, { stroke: C.ink, sw: 1.25, r: 3 });
    s += text(sx + sw / 2, sy - 5, '片上 SRAM', { size: 11.5, fill: C.ink });
    s += box(sx + 6, sy + 8, 7, 18, { fill: C.q, op: 0.85, r: 1.5 }) + box(sx + 17, sy + 8, 18, 7, { fill: C.k, op: 0.85, r: 1.5 }) + box(sx + 39, sy + 8, 7, 18, { fill: C.v, op: 0.85, r: 1.5 });
    s += box(sx + 17, sy + 19, 18, 18, { fill: C.ink, op: 0.7, r: 1.5 });
    s += text(sx + sw / 2, sy + sh - 6, '现算现用', { size: 10.5, fill: C.soft, aux: true });
    s += arrow(x - 4, y + 47, sx - 3, sy + 18, { stroke: C.q, sw: 1.1 }) + arrow(x + 40, y - 10, sx - 3, sy + 10, { stroke: C.k, sw: 1.1 });
    s += arrow(sx + sw / 2, sy + sh + 2, sx + sw / 2, 108, { stroke: C.ink, sw: 1.25 });
    s += box(sx + 2, 110, sw - 4, 9, { fill: C.ink, op: 0.85, r: 2 });
    s += math(sx + 8, 134, 'O', { size: 12, fill: C.ink }) + text(sx + 16, 134, '写回', { size: 10.5, anchor: 'start', aux: true });
    return s;
  },
  'speculative-decoding': () => {
    // 小模型猜 4 个，大模型一次前向全部验完：前 2 个接受，第 3 个被拒，由大模型补一个，之后的作废。
    // 两个模型产出的 token 用区分色：小模型猜的 o1、大模型补的 o2；验的结果用“对了”绿和失败红，所以不用 o3、o4
    let s = '';
    const x0 = 60, step = 36, w = 28;
    s += text(x0 - 10, 44, '猜', { size: 11.5, fill: C.o1, anchor: 'end' });
    s += text(x0 - 10, 88, '验', { size: 11.5, fill: C.soft, anchor: 'end' });
    for (let i = 0; i < 4; i++) {
      const x = x0 + i * step, rej = i === 2, void_ = i === 3;
      s += box(x, 30, w, 20, { fill: C.o1, op: void_ ? 0.1 : 0.28, r: 3 });
      if (rej) s += line(x + 4, 40, x + w - 4, 40, { stroke: C.bad, sw: 1.4 });
      if (void_) { s += text(x + w / 2, 66, '作废', { size: 11.5, fill: C.soft }); continue; }
      s += line(x + w / 2, 52, x + w / 2, 72, { stroke: C.line });
      s += box(x, 74, w, 20, { fill: rej ? C.bad : C.good, op: 0.15, stroke: rej ? C.bad : C.good, sw: 1.4, r: 3 });
      s += rej ? path(`M ${x + 9} 79 l 10 10 m 0 -10 l -10 10`, { stroke: C.bad, sw: 1.5 }) : path(`M ${x + 8} 84 l 4 4 l 8 -9`, { stroke: C.good, sw: 1.6 });
      if (rej) { s += line(x + w / 2, 96, x + w / 2, 104, { stroke: C.line }); s += box(x, 106, w, 20, { fill: C.o2, op: 0.35, r: 3 }); s += text(x - 6, 120, '大模型补', { size: 11.5, fill: C.o2, anchor: 'end' }); }
    }
    s += text(238, 120, '本轮得 3 个', { size: 11.5, fill: C.ink, anchor: 'end' });
    return s;
  },
  'continuous-batching': () => {
    // 上：静态批处理，短请求结束后槽位空等（虚线），要等最长的那个做完；下：连续批处理，空出来马上接新请求。
    // 最初的 4 个请求用区分色 o1–o4，上下两行同一个请求同色；后来接进来的新请求有 5 个，合成中性灰
    let s = '';
    const x0 = 52, unit = 15, rh = 9, gap = 3;
    const lens = [6, 3, 5, 2];
    const row = (y: number, i: number) => y + i * (rh + gap);
    s += text(x0 - 8, 36, '静态', { size: 11.5, fill: C.soft, anchor: 'end' });
    lens.forEach((L, i) => {
      s += box(x0, row(26, i), L * unit, rh, { fill: OBJ[i], op: 0.55, r: 2 });
      if (L < 6) s += box(x0 + L * unit + 1, row(26, i), (6 - L) * unit - 1, rh, { stroke: C.soft, dash: '2 2', r: 2 });
    });
    s += text(x0 - 8, 94, '连续', { size: 11.5, fill: C.soft, anchor: 'end' });
    const fill = [[6, 4], [3, 6], [5, 4], [2, 5, 3]];
    fill.forEach((seq, i) => {
      let x = x0;
      seq.forEach((L, j) => { s += box(x, row(84, i), L * unit - 1.5, rh, j === 0 ? { fill: OBJ[i], op: 0.55, r: 2 } : { fill: C.ink, op: 0.4, r: 2 }); x += L * unit; });
    });
    s += arrow(x0, 136, 226, 136, { stroke: C.soft, sw: 1 }) + text(226, 149, '时间', { size: 11.5, anchor: 'end' });
    return s;
  },
  'expert-parallel': () => {
    // 8 个专家分在 4 张卡上。GPU 0 上的一个 token 被路由选中两个专家，分别发到 GPU 1 和 GPU 3。
    // 4 张卡用区分色 o1–o4 的淡底，读者看得出 token 要跨卡；专家的选中与否仍是中性墨色
    let s = '';
    for (let i = 0; i < 4; i++) {
      const x = 14 + i * 56;
      s += box(x, 84, 48, 32, { fill: OBJ[i], op: 0.22, r: 3 });
      s += text(x + 24, 132, `GPU ${i}`, { size: 11.5, font: 'mono', fill: OBJ[i] });
      for (let j = 0; j < 2; j++) {
        const on = (i === 1 && j === 1) || (i === 3 && j === 0);
        s += box(x + 7 + j * 19, 93, 15, 15, { fill: on ? C.ink : C.fill, op: on ? 0.85 : 1, r: 2 });
      }
    }
    s += dot(38, 72, 5.5, { fill: C.ink, op: 0.85 });
    s += path('M 42 68 C 60 44, 100 44, 115 84', { stroke: C.ink, sw: 1.25 });
    s += arrow(114, 80, 116, 88, { stroke: C.ink, sw: 1.25 });
    s += path('M 42 68 C 70 26, 180 26, 196 84', { stroke: C.ink, sw: 1.25 });
    s += arrow(195, 80, 197, 88, { stroke: C.ink, sw: 1.25 });
    s += text(38, 58, 'token', { size: 11.5, fill: C.soft });
    return s;
  },
  mrope: () => {
    // 一张图切成 3×3 个图像块：每块有（行, 列）两个编号；M-RoPE 把旋转维度分成三段，分别按时间、行、列转。
    // 三段对应三个坐标轴，用区分色 o1（时间）、o2（行）、o3（列）；左边的“行”“列”和块上的行号、列号同色。
    // 这三段是 q、k 共有的旋转维度，不是查询本身，所以不用 Q 蓝
    let s = '';
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) s += box(20 + c * 26, 28 + r * 26, 22, 22, { fill: C.ink, op: 0.12 + ((r * 3 + c) % 4) * 0.12, stroke: C.line, r: 2 });
    s += spans(59, 18, [['图像块（'], ['行', C.o2], [', '], ['列', C.o3], ['）']], { size: 11.5 });
    s += spans(31, 44, [['0', C.o2], [',', C.ink], ['0', C.o3]], { size: 10.5 }) + spans(83, 96, [['2', C.o2], [',', C.ink], ['2', C.o3]], { size: 10.5 });
    const seg = [['时间', 0.3], ['行', 0.55], ['列', 0.8]] as const;
    s += arrow(106, 66, 126, 66, { stroke: C.soft });
    seg.forEach(([lab, op], i) => {
      const y = 34 + i * 30;
      s += box(134, y, 92, 18, { fill: OBJ[i], op: 0.25, r: 2 });
      s += text(140, y + 13, lab, { size: 11.5, fill: C.ink, anchor: 'start' });
      s += dot(214, y + 9, 5, { fill: C.paper, stroke: OBJ[i], sw: 1 }) + line(214, y + 9, 214 + 4 * Math.cos(op * 6), y + 9 - 4 * Math.sin(op * 6), { stroke: OBJ[i], sw: 1.1 });
    });
    s += text(180, 136, '旋转维度分三段', { size: 11.5 });
    return s;
  },
  mamba: () => {
    // 状态空间：固定大小的状态 h，每来一个 token 先衰减，再按 B 写入，按 C 读出；
    // Mamba 让步长 Δ、B、C 随当前 token 变，所以叫“选择性”。A 是固定参数，衰减 exp(Δ·A) 通过 Δ 随 token 变
    let s = '';
    s += grid(98, 34, 4, 4, 9, 2, (r, c) => ({ fill: C.r, op: 0.18 + rnd(r, c) * 0.4, stroke: C.r }));
    s += math(118, 98, 'h', { size: 12, fill: C.ink, sub: 't' });
    s += arrow(34, 56, 92, 56, { stroke: C.soft }) + math(26, 60, 'x', { size: 12, sub: 't' });
    s += text(62, 48, '写入 B', { size: 11.5 });
    s += arrow(146, 56, 204, 56, { stroke: C.soft }) + math(214, 60, 'y', { size: 12, sub: 't' });
    s += text(176, 48, '读出 C', { size: 11.5 });
    s += path('M 104 84 C 92 118, 148 118, 136 84', { stroke: C.soft, sw: 1.1 }) + text(120, 128, '衰减（由 Δ 随 token 变）', { size: 11.5 });
    s += text(120, 146, '状态大小固定，不存 K、V', { size: 11.5, aux: true });
    return s;
  },
  'moe-routing': () => {
    // 8 个专家的负载：左边不做均衡，几个专家挤满、其余闲着；右边加偏置以后各专家的负载接近。
    // 左边挤满的两个专家是出问题的数值，用失败红；其余用中性墨色
    let s = '';
    const bad = [0.95, 0.85, 0.2, 0.1, 0.08, 0.06, 0.05, 0.04];
    const good = [0.55, 0.5, 0.48, 0.52, 0.46, 0.5, 0.47, 0.52];
    const col = (x0: number, vs: number[], lab: string) => {
      let o = line(x0 - 2, 110, x0 + 8 * 11, 110, { stroke: C.line });
      vs.forEach((v, i) => { const h = v * 70; o += box(x0 + i * 11, 110 - h, 8, h, { fill: v > 0.7 ? C.bad : C.ink, op: v > 0.7 ? 0.85 : 0.45, r: 1 }); });
      return o + text(x0 + 43, 128, lab, { size: 11.5 });
    };
    s += col(16, bad, '不管：挤在几个上');
    s += col(132, good, '加偏置：大致均匀');
    s += text(120, 22, '每个专家分到的 token', { size: 11.5, fill: C.ink });
    return s;
  },
  'lm-head': () => {
    // 最后一层的向量 h 乘一个“词表 × 维度”的大矩阵，得到每个 token 一个分数；这个矩阵可以和输入的 Embedding 表共用。
    // 得分最高的那个词用区分色 o1：矩阵里它的那一行和它的分数同色，其余词合成中性灰
    let s = '';
    s += vec(20, 40, 6, { cell: 9, gap: 2, fill: C.ink, op: (i) => 0.3 + (i % 3) * 0.2 }) + math(24, 118, 'h', { size: 12 });
    s += text(25, 32, 'd 维', { size: 11.5, aux: true });
    s += box(52, 30, 92, 74, { fill: C.fill, stroke: C.line, r: 3 });
    s += box(52, 30 + 9.25, 92, 9.25, { fill: C.o1, op: 0.3, r: 0 });
    for (let i = 1; i < 8; i++) s += line(52, 30 + i * 9.25, 144, 30 + i * 9.25, { stroke: C.paper, sw: 1 });
    s += text(98, 122, '词表 × d', { size: 11.5 });
    s += text(98, 138, '可与 Embedding 共用', { size: 11.5, aux: true });
    s += arrow(150, 66, 168, 66, { stroke: C.soft });
    const sc = [0.3, 0.9, 0.2, 0.5, 0.15, 0.4, 0.1];
    sc.forEach((v, i) => { s += box(176, 32 + i * 10, v * 50, 7, v > 0.8 ? { fill: C.o1, op: 0.85, r: 1 } : { fill: C.ink, op: 0.35, r: 1 }); });
    s += text(238, 122, '每个词一个分', { size: 11.5, anchor: 'end' });
    return s;
  },
  'chunked-prefill': () => {
    // 时间轴：上面一个长输入的预填充一次做完，别的请求的生成步被堵住；下面切成小块，和生成步交替。
    // 两类请求用区分色：长输入的预填充 o1，别人的生成步 o2，读者能看出下面一行是两者交替
    let s = '';
    const y1 = 40, y2 = 100;
    s += text(14, y1 - 12, '一次做完', { size: 11.5, anchor: 'start' });
    s += box(14, y1, 120, 16, { fill: C.o1, op: 0.3, r: 2 }) + text(74, y1 + 12, '预填充', { size: 11.5, fill: C.ink });
    for (let i = 0; i < 5; i++) s += box(138 + i * 18, y1, 14, 16, { fill: C.o2, op: 0.3, r: 2 });
    s += text(120, y1 + 32, '别人的生成要等它做完', { size: 11.5, aux: true });
    s += text(14, y2 - 12, '切成小块', { size: 11.5, anchor: 'start' });
    for (let i = 0; i < 5; i++) {
      s += box(14 + i * 44, y2, 26, 16, { fill: C.o1, op: 0.3, r: 2 });
      s += box(42 + i * 44, y2, 12, 16, { fill: C.o2, op: 0.3, r: 2 });
    }
    s += arrow(14, 132, 230, 132, { stroke: C.soft, sw: 1 }) + text(230, 146, '时间', { size: 11.5, anchor: 'end' });
    return s;
  },
  'pd-disaggregation': () => {
    // 两组 GPU：左边只做预填充，右边只做逐词生成，中间搬 KV cache。两组用区分色 o1、o2 的淡底
    let s = '';
    const gpu = (x: number, lab: string, fill: string) => box(x, 40, 70, 56, { fill, op: 0.22, r: 4 }) + text(x + 35, 74, lab, { size: 11.5, fill: C.ink });
    s += gpu(16, '预填充', C.o1) + text(51, 30, 'GPU 组 A', { size: 11.5 });
    s += gpu(154, '逐词生成', C.o2) + text(189, 30, 'GPU 组 B', { size: 11.5 });
    s += cached(104, 58, 32, 20, { r: 2 }) + box(104, 58, 32, 20, { stroke: C.ink, sw: 1.1, r: 2 });
    s += arrow(88, 68, 102, 68, { stroke: C.soft }) + arrow(138, 68, 152, 68, { stroke: C.soft });
    s += text(120, 112, '搬 KV cache', { size: 11.5, fill: C.ink });
    s += text(120, 128, '两边各按自己的瓶颈配置', { size: 11.5, aux: true });
    return s;
  },
  gptq: () => {
    // 一行权重逐列量化：已量化的列（实心）的误差，按二阶信息补到还没量化的列上（箭头）。
    // 正在量化的这一列用区分色 o1，其余的列合成中性色（已量化墨色、还没量化浅灰）
    let s = '';
    for (let j = 0; j < 8; j++) {
      const x = 22 + j * 24, done = j < 3, cur = j === 3;
      s += box(x, 50, 18, 34, done ? { fill: C.ink, op: 0.8, r: 2 } : cur ? { fill: C.o1, op: 0.55, r: 2 } : { fill: C.fill, stroke: C.line, r: 2 });
    }
    s += text(58, 40, '已量化', { size: 11.5, fill: C.ink });
    s += text(170, 40, '还没量化', { size: 11.5 });
    s += path('M 103 90 C 118 112, 150 112, 166 92', { stroke: C.soft, sw: 1.1 }) + arrow(160, 98, 166, 91, { stroke: C.soft });
    s += text(130, 124, '把误差补到后面的列', { size: 11.5, fill: C.ink });
    s += text(130, 140, '用校准输入的 Hessian', { size: 11.5, aux: true });
    return s;
  },
  awq: () => {
    // 一组权重共用一个刻度：激活大的那个通道（粗线输入）乘 s 放大后再量化，激活那边除以 s，输出不变。
    // 激活和权重是两样东西，用区分色 o1、o2（标签同色），深浅表示大小：重要通道深，其余浅
    let s = '';
    const acts = [0.3, 0.35, 1.0, 0.3, 0.4, 0.25];
    acts.forEach((a, i) => {
      const y = 30 + i * 16;
      s += line(18, y + 5, 54, y + 5, { stroke: C.o1, sw: a > 0.9 ? 3 : 1.25, sop: a > 0.9 ? 1 : 0.55 });
      s += box(60, y, a > 0.9 ? 44 : 22, 10, { fill: C.o2, op: a > 0.9 ? 0.85 : 0.35, r: 1.5 });
    });
    s += text(36, 22, '激活', { size: 11.5, fill: C.o1 }) + text(82, 22, '权重', { size: 11.5, fill: C.o2 });
    s += text(118, 70, '× s', { size: 12, fill: C.ink, anchor: 'start' });
    s += text(180, 56, '重要通道放大', { size: 11.5, fill: C.ink });
    s += text(180, 74, '再量化', { size: 11.5, fill: C.ink });
    s += text(180, 96, '激活 ÷ s', { size: 11.5, fill: C.o1 });
    s += text(180, 120, '输出不变', { size: 11.5, aux: true });
    return s;
  },
  smoothquant: () => {
    // 左：激活有一个通道特别大（离群），权重都差不多；右：按通道除以 s 以后激活变平，权重乘 s 稍微变不平。
    // 激活 o1、权重 o2（标签同色），左右两边同色，读者能跟着看各自怎么变；离群的那个激活是出问题的数值，用失败红（所以不用 o3）
    let s = '';
    const act = [0.2, 0.25, 1.0, 0.22, 0.18];
    const w = [0.4, 0.45, 0.42, 0.38, 0.44];
    // 每组 5 根柱，柱宽 6、间距 8，一组宽 38
    const bars = (x0: number, vs: number[], k: number, fill: string, out = -1) => vs.map((v, i) => box(x0 + i * 8, 76 - v * k, 6, v * k, { fill: i === out ? C.bad : fill, op: i === out ? 0.85 : 0.7, r: 1 })).join('');
    s += bars(14, act, 50, C.o1, 2) + text(31, 92, '激活', { size: 11.5, fill: C.o1 });
    s += bars(62, w, 50, C.o2) + text(79, 92, '权重', { size: 11.5, fill: C.o2 });
    s += arrow(108, 54, 126, 54, { stroke: C.soft });
    const s2 = act.map((a, i) => Math.sqrt(a / w[i]));
    s += bars(138, act.map((a, i) => a / s2[i]), 50, C.o1);
    s += bars(190, w.map((v, i) => v * s2[i]), 50, C.o2);
    s += text(186, 92, '都比较平', { size: 11.5, fill: C.ink });
    s += text(120, 22, '把激活的难度挪一半给权重', { size: 11.5, fill: C.ink });
    s += text(120, 128, '激活 ÷ s，权重 × s', { size: 11.5, aux: true });
    return s;
  },
  qat: () => {
    // 前向：权重先过“伪量化”（取到格点上）再参与计算；反向：取整的导数当作 1 直接传回去（STE）。
    // 前向和反向是两趟计算，用区分色 o1、o2：箭头和说明同色，方框仍是中性色
    let s = '';
    s += box(16, 44, 46, 26, { fill: C.paper, stroke: C.soft, r: 3 }) + text(39, 61, '权重', { size: 11.5, fill: C.ink });
    s += arrow(64, 57, 86, 57, { stroke: C.o1, sw: 1.5 });
    s += box(88, 44, 60, 26, { fill: C.ink, op: 0.12, stroke: C.ink, sw: 1.1, r: 3 }) + text(118, 61, '伪量化', { size: 11.5, fill: C.ink });
    s += arrow(150, 57, 172, 57, { stroke: C.o1, sw: 1.5 });
    s += box(174, 44, 50, 26, { fill: C.paper, stroke: C.soft, r: 3 }) + text(199, 61, '前向', { size: 11.5, fill: C.ink });
    s += text(118, 32, '前向：用量化后的值', { size: 11.5, fill: C.o1 });
    s += path('M 199 74 C 199 106, 39 106, 39 74', { stroke: C.o2, sw: 1.5, dash: '3 2.5' }) + arrow(42, 82, 39, 75, { stroke: C.o2 });
    s += text(120, 120, '反向：把取整当作恒等（STE）', { size: 11.5, fill: C.o2 });
    return s;
  },
  quantization: () => {
    // 4 位只有 16 个取值：原值（对角线）被就近取到等间隔的台阶上。
    // 原值和量化后的值是两条曲线，用区分色 o1、o2，标签同色
    let s = '';
    const x0 = 26, y0 = 124, L = 186;
    s += line(x0, y0, x0 + L, y0, { stroke: C.soft }) + line(x0, y0, x0, y0 - 104, { stroke: C.soft });
    s += line(x0, y0, x0 + L, y0 - 100, { stroke: C.o1, sw: 1.5, dash: '3 3' });
    let st = `M ${x0} ${y0}`;
    const n = 16;
    for (let i = 0; i < n; i++) { const y = y0 - ((i + 0.5) / n) * 100; st += ` V ${y} H ${x0 + ((i + 1) / n) * L}`; }
    s += path(st, { stroke: C.o2, sw: 1.75 });
    s += text(x0 + L, y0 - 104, '原值', { size: 11.5, anchor: 'end', fill: C.o1 });
    s += text(x0 + L, y0 + 14, '4 位：16 个取值', { size: 11.5, anchor: 'end', fill: C.o2 });
    return s;
  },
};

// 有些组件在不同模型里画法不同（例如 Kimi Linear 的 MLA 不带 RoPE），用 variant 选
const variants: Record<string, () => string> = {
  'mla:nope': () => mlaFig(false),
  'mla:nope0': () => mlaFig(false, false),
  'moe:noshared': () => moeFig(false),
};

// scale：缩略图里文字的放大倍数（见 kit.ts 的 thumbScale），默认 1
export function figure(id: string, variant?: string, scale = 1): string {
  const v = variant && variants[`${id}:${variant}`];
  const f = v || figs[id];
  if (!f) throw new Error(`figure: no figure for part ${id}`);
  return thumbScale(scale, () => svg(f(), id));
}

export const hasFigure = (id: string) => id in figs;
