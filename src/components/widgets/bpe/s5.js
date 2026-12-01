// 图 7：只用规则表的前 N 条，看切分粗细怎么变
import { D, $, h, esc, fmt, spans, renderRow, renderRows, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec), R = D.rules, MAXR = D.merges;
  const head = h('div', 'head'), big = h('span', 'big'), lab = h('span', 'label');
  head.append(big, lab);
  const box = h('div', 'chunks');
  const rows = R.chunks.map(() => { const r = h('div', 'row'); box.append(r); return r; });
  const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 720 170');
  stage.append(head, box, svg);

  const ranks = R.chunks.map((c) => c.steps.filter((s) => s.rank != null).map((s) => s.rank));
  const doneAt = (ci, L) => ranks[ci].filter((r) => r <= L).length;
  const count = (L) => R.chunks.reduce((s, c, ci) => s + c.steps[doneAt(ci, L)].tokens.length, 0);
  const cuts = [...new Set(ranks.flat())].sort((a, b) => a - b);
  const tlab = (t) => (t.full ? esc(t.t) : t.t);
  const rule = new Map();
  for (const c of R.chunks) c.steps.forEach((st, i) => { if (st.rank != null) rule.set(st.rank, `${tlab(st.tokens[st.pick])} + ${tlab(st.tokens[st.pick + 1])} → ${tlab(c.steps[i + 1].tokens[st.pick])}`); });
  const ruleText = (r) => rule.get(r);

  // 曲线：横轴是规则条数（对数），纵轴是 token 数；阶梯在每个用到的规则处下降
  const X0 = 40, X1 = 680, Y0 = 140, Y1 = 30, top = R.bytes, bot = 0;
  const sx = (L) => X0 + (Math.log10(Math.max(L, 1)) / Math.log10(MAXR)) * (X1 - X0);
  const sy = (n) => Y0 - ((n - bot) / (top - bot)) * (Y0 - Y1);
  let d = `M${X0},${sy(top)}`, prev = top;
  for (const c of cuts) { const n = count(c); d += ` H${sx(c)} V${sy(n)}`; prev = n; }
  d += ` H${X1}`;
  let s = `<text class="ttl" x="${X0}" y="12">token 数随可用规则条数的变化（横轴对数刻度）</text>`;
  for (const n of [0, 20, 40]) s += `<line class="gd" x1="${X0}" x2="${X1}" y1="${sy(n)}" y2="${sy(n)}"/><text x="${X0 - 10}" y="${sy(n) + 4}" text-anchor="end">${n}</text>`;
  s += `<line class="ax" x1="${X0}" x2="${X1}" y1="${Y0}" y2="${Y0}"/>`;
  for (const t of [1, 10, 100, 1000, 10000]) s += `<text x="${sx(t)}" y="${Y0 + 18}" text-anchor="middle">${fmt(t)}</text>`;
  s += `<text x="${X1}" y="${Y0 + 18}" text-anchor="end" dx="36">${fmt(MAXR)}</text>`;
  s += `<path class="ln" d="${d}"/><g class="cur"><line y1="${Y1 - 6}" y2="${Y0}"/><circle r="5"/></g>`;
  svg.innerHTML = s;
  const cur = svg.querySelector('.cur');

  // 滑块 0..1000 映射到规则条数 0..151,387（对数）
  const toL = (p) => (p <= 0 ? 0 : Math.min(MAXR, Math.round(Math.pow(MAXR, p / 1000))));
  const toP = (L) => (L <= 0 ? 0 : Math.round((Math.log(L) / Math.log(MAXR)) * 1000));
  const ctl = $('.ctl', sec);
  const bPlay = h('button', 'chip-btn primary', '播放'), range = h('input'), cnt = h('span', 'count'), pre = h('div', 'presets');
  Object.assign(range, { type: 'range', min: 0, max: 1000, value: 0 });
  range.setAttribute('aria-label', '可用的规则条数');
  for (const [t, L] of [['0', 0], ['100', 100], ['1,000', 1000], ['10,000', 10000], ['全部', MAXR]]) { const b = h('button', 'chip-btn', t); b.onclick = () => { stop(); set(L, true); }; pre.append(b); }
  ctl.append(bPlay, range, cnt, pre);

  let shown = null;
  function set(L, anim) {
    range.value = toP(L);
    cnt.textContent = `前 ${fmt(L)} 条`;
    const n = count(L);
    big.textContent = n; lab.textContent = `个 token（原文 ${R.bytes} 个字节）`;
    const p = toP(L), x = L <= 0 ? X0 : sx(L);
    cur.querySelector('line').setAttribute('x1', x); cur.querySelector('line').setAttribute('x2', x);
    cur.querySelector('circle').setAttribute('cx', x); cur.querySelector('circle').setAttribute('cy', sy(n));
    const key = R.chunks.map((c, ci) => doneAt(ci, L)).join(',');
    if (key !== shown) {
      let off = 0;
      renderRows(R.chunks.map((c, ci) => { const t = spans(c.steps[doneAt(ci, L)].tokens, off); off += c.steps[0].tokens.length; return [rows[ci], t]; }), anim && shown != null);
      shown = key;
    }
    // 说明文字：按切分的真实状态来写
    const zhT = R.chunks[0].steps[doneAt(0, L)].tokens, zhDone = doneAt(0, L), firstZh = ranks[0][0];
    const done = cuts.filter((r) => r <= L), last = done[done.length - 1], next = cuts.find((r) => r > L);
    const nFinal = count(MAXR);
    let msg;
    if (L === 0) msg = `一条规则都不用：${R.bytes} 个字节就是 ${R.bytes} 个 token，这是最细的切法。`;
    else if (!done.length) msg = `允许用前 ${fmt(L)} 条规则，但这句话一条也用不上，仍是 ${R.bytes} 个 token。第一次变化要到第 ${fmt(next)} 条（${ruleText(next)}）。`;
    else if (n === nFinal && L === MAXR) msg = `全部 ${fmt(MAXR)} 条规则都可用：这就是 Qwen3 实际的切分，${n} 个 token。允许的规则越多，能执行的合并越多，序列越短；代价是词表变大，嵌入矩阵的行数随之变多。`;
    else if (n === nFinal) msg = `这句话已经是最终切分，${n} 个 token：它用到的最后一条规则是第 ${fmt(last)} 条。再往后的规则这句话用不上，只对别的文本起作用。`;
    else {
      msg = `用前 ${fmt(L)} 条规则：${R.bytes} 个字节切成 ${n} 个 token。最近一次变化来自第 ${fmt(last)} 条（${ruleText(last)}），下一次要到第 ${fmt(next)} 条；在这之间拖动，切分不会变。`;
      if (zhDone === 0) msg += `汉字的字节还没开始合：这句话里的汉字最早用上的是第 ${fmt(firstZh)} 条。`;
      else if (zhT.some((t) => !t.full)) msg += zhT.some((t) => t.full) ? '汉字有的已经拼完整，有的还是零散字节（虚线框）。' : '汉字的字节开始合并了，但还没有一个字拼完整（虚线框是零散字节）。';
      else msg += '汉字都拼完整了，更靠后的规则会把字合成更大的块。';
    }
    sec.querySelector('.cap').innerHTML = msg;
  }
  range.oninput = () => { stop(); set(toL(+range.value), true); };

  let raf = 0, playing = false, run = 0;
  function stop() { playing = false; cancelAnimationFrame(raf); bPlay.textContent = '播放'; }
  // 自动播放：滑块平滑往右扫，在几个关键状态停下来，停留时间按说明句长度定
  const zhState = (L) => { const t = R.chunks[0].steps[doneAt(0, L)].tokens; return t.every((x) => !x.full) ? 0 : t.some((x) => !x.full) ? 1 : 2; };
  const firstAt = (f) => [0, ...cuts].find(f);
  const stops = [...new Set([cuts[0], ranks[0][0], firstAt((L) => zhState(L) >= 1), firstAt((L) => zhState(L) === 2), cuts[cuts.length - 1], MAXR])].filter((x) => x != null).sort((a, b) => a - b);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  bPlay.onclick = async () => {
    if (playing) return stop();
    playing = true; bPlay.textContent = '暂停';
    const my = ++run;
    let p = +range.value >= 1000 ? 0 : +range.value;
    if (p === 0) { set(0, true); await sleep(dur(1800)); }
    for (const L of stops) {
      const p1 = toP(L);
      if (p1 <= p) continue;
      // 扫到下一个停靠点：每 1/1000 滑块约 8ms
      const t0 = performance.now(), from = p, span = (p1 - from) * 8 * SPEED;
      while (true) {
        await new Promise((r) => (raf = requestAnimationFrame(r)));
        if (!playing || my !== run) return;
        const f = Math.min(1, (performance.now() - t0) / Math.max(span, 1));
        p = from + (p1 - from) * f;
        set(f >= 1 ? L : toL(p), true);
        if (f >= 1) break;
      }
      const len = sec.querySelector('.cap').textContent.length;
      await sleep(dur(Math.max(1600, len * 55)));
      if (!playing || my !== run) return;
    }
    stop();
  };
  // 图滚出视野就停止自动播放
  new IntersectionObserver((es) => { if (!es[0].isIntersecting && playing) stop(); }, { threshold: 0.35 }).observe(sec);
  set(0, false);
}
