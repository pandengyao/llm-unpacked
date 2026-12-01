// 第一段：字符 → UTF-8 字节，字节落进 256 格
import { D, $, h, esc, fmt, spans, renderRow, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec);

  const cols = ['1', '2', '3', '4'];
  const chars = h('div', 'chars');
  const blocks = D.bytes.map((c, i) => {
    const b = h('div', 'cb');
    b.style.setProperty('--c', `var(--o${cols[i]})`); b.style.setProperty('--ci', `var(--o${cols[i]}-ink)`);
    const n = c.bytes.length;
    b.append(h('div', 'glyph', c.ch), h('div', 'nb', ''), h('div', 'bytes'));
    for (const [j, x] of c.bytes.entries()) {
      const bin = x.toString(2).padStart(8, '0');
      const pre = j === 0 ? (n === 1 ? 1 : n + 1) : 2; // 开头字节的前缀 0 / 110 / 1110 / 11110，后续字节的前缀 10
      const bc = h('span', 'bc', `<b>${x.toString(16).toUpperCase().padStart(2, '0')}</b><i><u>${bin.slice(0, pre)}</u>${bin.slice(pre)}</i>`);
      b.lastChild.append(bc);
    }
    chars.append(b);
    return b;
  });

  const gwrap = h('div', 'gwrap');
  gwrap.append(h('div', 'gcap', '全部 256 种字节（行是高 4 位，列是低 4 位）'));
  const grid = h('div', 'grid');
  grid.append(h('span', 'hd', ''));
  for (let c = 0; c < 16; c++) grid.append(h('span', 'hd', c.toString(16).toUpperCase()));
  const cells = [];
  for (let r = 0; r < 16; r++) {
    grid.append(h('span', 'hd', r.toString(16).toUpperCase()));
    for (let c = 0; c < 16; c++) { const v = r * 16 + c; const e = h('span', 'cell' + (v === 0xc0 || v === 0xc1 || v >= 0xf5 ? ' bad' : '')); e.title = (r * 16 + c).toString(16).toUpperCase().padStart(2, '0'); cells.push(e); grid.append(e); }
  }
  const zones = [[0, 8, '00–7F<br>单字节字符'], [8, 4, '80–BF<br>后续字节'], [12, 4, 'C2–F4<br>开头字节']];
  for (const [r0, n, t] of zones) { const z = h('div', 'zone', t); z.style.top = `${16 * (r0 + 1) + 1}px`; z.style.height = `${16 * n - 3}px`; grid.append(z); }
  gwrap.append(grid, h('div', 'gnote', '斜线格 C0、C1、F5–FF 在合法的 UTF-8 里不会出现'));
  stage.append(chars, gwrap);

  function setChar(i, on) {
    const b = blocks[i], c = D.bytes[i];
    b.classList.toggle('on', on);
    b.querySelector('.nb').textContent = on ? `${c.bytes.length} 个字节` : '';
    for (const x of c.bytes) { cells[x].classList.toggle('lit', on); if (on) cells[x].style.setProperty('--c', `var(--o${cols[i]})`); }
  }

  const caps = [
    '四个字符：<b>A</b>、<b>é</b>、<b>苹</b>、<b>🦙</b>。看起来都是“一个字”，存进计算机时占的字节数却不一样。',
    '<b>A</b> 是 ASCII 字符，UTF-8 里只占 1 个字节 <code>41</code>。英文字母、数字、半角标点都在 256 格的上半部分（00–7F）。',
    '<b>é</b> 占 2 个字节 <code>C3 A9</code>。开头字节以 <code>110</code> 起头，意思是“这个字共 2 个字节”；后面的字节都以 <code>10</code> 起头。',
    '<b>苹</b> 占 3 个字节 <code>E8 8B B9</code>，开头字节以 <code>1110</code> 起头。常用汉字基本都是 3 个字节，所以中文一开始的序列比英文长得多。',
    '<b>🦙</b> 占 4 个字节 <code>F0 9F A6 99</code>，开头字节以 <code>11110</code> 起头。',
    '不管什么文字，拆开后都落在这 256 格里。字节级 BPE 就从这 256 个基础 token 出发：规则表里的每一条，都是把已有的两块合成新的一块。',
  ];

  new Player(sec, 6, async (k, ctx) => {
    sec.querySelector('.cap').innerHTML = caps[k];
    const upto = Math.min(k, 4);
    for (let i = 0; i < 4; i++) setChar(i, i < upto && !(ctx.anim && i === k - 1));
    if (!(ctx.anim && k >= 1 && k <= 4)) return;
    // 动画：字符的边框亮起，字节一个个冒出来，再飞进对应的格子
    const i = k - 1, b = blocks[i], c = D.bytes[i];
    b.classList.add('on'); b.querySelector('.nb').textContent = `${c.bytes.length} 个字节`;
    const bcs = [...b.querySelectorAll('.bc')];
    bcs.forEach((e) => (e.style.opacity = 0));
    for (const e of bcs) {
      e.style.opacity = '';
      e.animate([{ opacity: 0, transform: 'translateY(-14px) scale(.7)' }, { opacity: 1, transform: 'none' }], { duration: dur(320), easing: 'cubic-bezier(.2,.7,.2,1)' });
      await ctx.wait(180);
    }
    await ctx.wait(250);
    const sr = stage.getBoundingClientRect();
    await Promise.all(bcs.map((e, j) => {
      const from = e.getBoundingClientRect(), to = cells[c.bytes[j]].getBoundingClientRect();
      const f = h('div', 'fly'); f.style.setProperty('--c', `var(--o${cols[i]})`);
      f.style.left = `${from.left - sr.left + from.width / 2 - 5}px`; f.style.top = `${from.top - sr.top + from.height / 2 - 5}px`;
      stage.append(f);
      const dx = to.left + to.width / 2 - from.left - from.width / 2, dy = to.top + to.height / 2 - from.top - from.height / 2;
      return f.animate([{ transform: 'none', opacity: 0.9 }, { transform: `translate(${dx}px, ${dy}px)`, opacity: 1 }], { duration: dur(650), delay: dur(j * 90), easing: 'cubic-bezier(.4,0,.2,1)' })
        .finished.then(() => { f.remove(); if (ctx.alive()) { cells[c.bytes[j]].classList.add('lit'); cells[c.bytes[j]].style.setProperty('--c', `var(--o${cols[i]})`); } }, () => f.remove());
    }));
    if (ctx.alive()) setChar(i, true);
  });
}
