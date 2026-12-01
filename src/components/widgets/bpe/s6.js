// 图 8：编号就是嵌入矩阵的行号
import { D, $, h, esc, fmt, spans, renderRow, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec), C = D.cuts, E = D.emb, I = D.ids;
  const NS = 'http://www.w3.org/2000/svg';
  const W = 720, H = 340, TY = 28, TH = 24, TG = 4, MX = 272, MW = 56, MY = 28, MH = 290;
  const VX = 436, VW = 284, VY = 120, VH = 120;
  const ids = C.bpeIds, toks = C.bpe;
  const ry = (id) => MY + (id / E.rows) * MH;
  const M = Math.max(...Object.values(E.vec).flatMap((v) => v.map(Math.abs))); // 纵轴和色深都按 11 行里绝对值最大的数定，不截断
  // 最后一步：11 行叠成一个矩阵，画成热图（只画前 32 列）
  function heat() {
    const HX = 420, HY = 84, cw = (W - HX) / E.k, ch = 18;
    let g = `<g class="heat"><text class="ttl" x="${MX + MW + 24}" y="${HY - 14}">11 行叠成 11 × ${fmt(E.dim)} 的矩阵（只画前 ${E.k} 列）</text>`;
    ids.forEach((id, i) => {
      const v = E.vec[String(id)], y = HY + i * ch;
      g += `<text class="hl" x="${HX - 8}" y="${y + 13}" text-anchor="end">${esc(toks[i].t)}</text>`;
      v.forEach((x, j) => { g += `<rect class="${x >= 0 ? 'pos' : 'neg'}" x="${HX + j * cw}" y="${y}" width="${cw - 1}" height="${ch - 2}" fill-opacity="${(0.08 + 0.92 * Math.abs(x) / M).toFixed(3)}"/>`; });
    });
    g += `<text class="note" x="${HX}" y="${HY + ids.length * ch + 16}">蓝色为正、玫红为负，颜色越深绝对值越大</text></g>`;
    return g;
  }
  let s = `<text class="ttl" x="0" y="14">11 个 token 和它们的编号</text>`;
  s += `<text class="ttl" x="${MX}" y="14">嵌入矩阵：${fmt(E.rows)} 行 × ${fmt(E.dim)} 列</text>`;
  // 矩阵：竖着画，行号从上往下
  s += `<rect class="mat" x="${MX}" y="${MY}" width="${MW}" height="${MH}" rx="3"/>`;
  s += `<rect class="band" x="${MX}" y="${MY}" width="${MW}" height="${Math.max(1.5, (256 / E.rows) * MH)}"/>`;
  s += `<text class="note" x="${MX + MW + 8}" y="${MY + 4}">0–255 行：256 个字节</text>`;
  s += `<text class="note" x="${MX + MW + 8}" y="${ry(I.firstAdded) - 4}">${fmt(I.firstAdded)} 行起：直接加入的 token，和没分配给 token 的行</text>`;
  s += `<line class="rowl" x1="${MX}" x2="${MX + MW}" y1="${ry(I.firstAdded)}" y2="${ry(I.firstAdded)}" stroke-dasharray="2 2"/>`;
  s += `<text x="${MX - 6}" y="${MY + 4}" text-anchor="end">0</text><text x="${MX - 6}" y="${MY + MH}" text-anchor="end">${fmt(E.rows - 1)}</text>`;
  // token 列表和连线
  ids.forEach((id, i) => {
    const y = TY + i * (TH + TG);
    s += `<path class="wire" data-i="${i}" d="M 184 ${y + TH / 2} C 236 ${y + TH / 2}, 236 ${ry(id)}, ${MX} ${ry(id)}"/>`;
  });
  ids.forEach((id, i) => {
    const y = TY + i * (TH + TG), t = toks[i];
    s += `<g class="tok" data-i="${i}"><rect x="0" y="${y}" width="112" height="${TH}" rx="5"/><text class="t" x="10" y="${y + 17}">${esc(t.t)}</text><text class="id" x="178" y="${y + 17}" text-anchor="end">${fmt(id)}</text></g>`;
    s += `<line class="rowl" data-i="${i}" x1="${MX}" x2="${MX + MW}" y1="${ry(id)}" y2="${ry(id)}"/>`;
  });
  // 取出来的那一行：前 32 个数
  s += `<g class="one"><text class="ttl vt" x="${VX}" y="${VY - 22}"></text>`;
  s += `<rect class="vbox" x="${VX}" y="${VY}" width="${VW}" height="${VH}" rx="6"/>`;
  s += `<line class="zero" x1="${VX + 8}" x2="${VX + VW - 8}" y1="${VY + VH / 2}" y2="${VY + VH / 2}"/>`;
  const bw = (VW - 16) / E.k;
  s += `<g class="vec">` + Array.from({ length: E.k }, (_, j) => `<rect class="bar" x="${VX + 8 + j * bw + 1}" width="${bw - 2}" y="${VY + VH / 2}" height="0"/>`).join('') + `</g>`;
  s += `<text class="note" x="${VX}" y="${VY + VH + 18}">前 ${E.k} 个数（共 ${fmt(E.dim)} 个），上正下负</text><text class="note" x="${VX}" y="${VY + VH + 34}">数值取自 Qwen3-0.6B-Base 的权重</text></g>`;
  s += heat();
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.innerHTML = s;
  stage.append(svg);
  const bars = [...svg.querySelectorAll('.bar')], vt = svg.querySelector('.vt'), vec = svg.querySelector('.vec');
  const half = VH / 2 - 8;
  function pick(i) {
    // i = -1 什么都不选；i = -2 全部选中，右边换成叠起来的矩阵
    stage.classList.toggle('stacked', i === -2);
    svg.querySelectorAll('[data-i]').forEach((e) => e.classList.toggle('on', i === -2 || +e.dataset.i === i));
    // 选中的连线放到最上层
    if (i >= 0) { const w = svg.querySelector(`.wire[data-i="${i}"]`); w.parentNode.insertBefore(w, svg.querySelector('.tok')); }
    vec.classList.toggle('on', i >= 0);
    const v = i >= 0 ? E.vec[String(ids[i])] : null;
    vt.textContent = i >= 0 ? `第 ${fmt(ids[i])} 行：“${toks[i].t.replace(/␣/g, '␣')}”的向量` : '取出来的那一行';
    bars.forEach((b, j) => {
      const x = v ? Math.max(-M, Math.min(M, v[j])) : 0, hgt = (Math.abs(x) / M) * half;
      b.setAttribute('y', x >= 0 ? VY + VH / 2 - hgt : VY + VH / 2);
      b.setAttribute('height', hgt);
    });
  }
  const order = [2, 0, 1, 8, 10];
  const caps = [
    `左边是这句话切出来的 11 个 token，右边的嵌入矩阵有 ${fmt(E.rows)} 行，每个编号对应其中一行。0–255 行是 256 个字节，所以英文句号（13 号）连到了最顶上。`,
    `现在选中“苹果”：编号 104167，模型就取第 104167 行（从 0 数）。右边画出这一行的前 32 个数。这些数是训练语言模型时学出来的，和分词器无关。`,
    '现在改选“我喜欢”。它是一个 token，所以直接取它自己那一行；模型不会分别取“我”“喜”“欢”三行再拼起来。',
    '现在改选“吃”，取第 99405 行。编号只是行号：99405 和 99406 挨着，不代表这两个 token 意思相近。',
    '现在改选“vably”。它不是完整的单词，但在词表里是一项，所以在矩阵里也有自己的一行。',
    '现在改选末尾的英文句号。它的编号是 13，在 0–255 这一段：只占 1 个字节的字符（英文字母、数字、半角标点）本身就是基础字节，不用合并。',
    `11 个编号各取一行，按原来的顺序叠起来，就是一个 11 × ${fmt(E.dim)} 的矩阵。模型后面的各层，从这个矩阵开始计算。`,
  ];
  new Player(sec, caps.length, async (k) => {
    sec.querySelector('.cap').innerHTML = caps[k];
    pick(k === 0 ? -1 : k === caps.length - 1 ? -2 : order[k - 1]);
  }, { hold: 1800 });
}
