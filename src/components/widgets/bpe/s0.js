// 图 1：一句话 → 11 块 → 11 个编号
import { D, $, h, esc, fmt, spans, renderRow, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec), C = D.cuts;
  const row = h('div', 'row'), arr = h('div', 'arr');
  arr.innerHTML = '<span>[</span>' + C.bpeIds.map((i) => fmt(i).replace(/,/g, '')).join('<span>, </span>') + '<span>]</span>';
  stage.append(row, arr);
  renderRow(row, spans(C.bpe.map((t, j) => ({ ...t, id: C.bpeIds[j] }))), false);
  const caps = [
    `这是我们要跟踪的一句话，中英文混在一起：<b>${esc(C.text)}</b>`,
    'Qwen3 的分词器把它切成 <b>11 块</b>。每一块叫一个 token。块的边界不一定落在词和词之间。',
    '每个 token 对应词表里的一个编号。模型真正收到的，是下面这串整数。',
  ];
  // 合成一行字 ↔ 分成 11 块：块的位置用 transform 过渡（FLIP），不逐帧改 gap、padding
  function setFlat(on, anim) {
    if (stage.classList.contains('flat') === on) return;
    const kids = [...row.children], before = anim ? kids.map((c) => c.getBoundingClientRect().left) : null;
    stage.classList.toggle('flat', on);
    if (!anim) return;
    kids.forEach((c, i) => { const dx = before[i] - c.getBoundingClientRect().left; if (Math.abs(dx) > 0.5) c.animate([{ transform: `translateX(${dx}px)` }, { transform: 'none' }], { duration: dur(500), easing: 'cubic-bezier(.2,.7,.2,1)' }); });
  }
  new Player(sec, 3, async (k, ctx) => {
    sec.querySelector('.cap').innerHTML = caps[k];
    setFlat(k === 0, ctx.anim);
    stage.classList.toggle('show-ids', k === 2);
    stage.classList.toggle('nums', k === 2);
  }, { hold: 1600 });
}
