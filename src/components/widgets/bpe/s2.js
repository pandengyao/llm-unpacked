// 第二段：在小语料上训练 BPE
import { D, $, h, esc, fmt, spans, renderRow, renderRows, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec), T = D.train;

  const left = h('div'), mid = h('div'), right = h('div');
  left.append(h('div', 'colh', '语料（每个词后面是它出现的次数）'));
  const barHead = h('div', 'colh', '相邻两块出现的次数（前 6 名）');
  mid.append(barHead);
  function setStale(on) { bars.classList.toggle('stale', on); barHead.textContent = on ? '合并前的计数（下一轮重数）' : '相邻两块出现的次数（前 6 名）'; }
  right.append(h('div', 'colh', '规则表（按学到的先后排）'));
  const rows = T.corpus.map(([w, c]) => {
    const line = h('div', 'word'), row = h('div', 'row');
    line.append(row, h('span', 'cnt', '×' + c)); left.append(line);
    return row;
  });
  const bars = h('div', 'bars'); mid.append(bars);
  const rules = h('div', 'rules'), vocab = h('div', 'vocab'); right.append(rules, vocab);
  const len = h('div', 'len', '<span>语料总长度（按词频加权）</span><span class="trk"><span class="fill"></span><span class="cut"></span></span><span class="lv"></span>');
  stage.append(left, mid, right, len);
  const L0 = T.lens[0];
  function drawLen(r, cut) {
    const n = T.lens[r];
    $('.fill', len).style.width = (n / L0) * 100 + '%';
    const c = $('.cut', len);
    if (cut) { c.style.left = ((n - cut) / L0) * 100 + '%'; c.style.width = (cut / L0) * 100 + '%'; }
    len.classList.toggle('cutting', !!cut);
    $('.lv', len).innerHTML = cut ? `<b>${n}</b> 块，将少 <b>${cut}</b>` : `<b>${n}</b> 块`;
  }

  const toks = (w) => spans(w.map((t) => ({ t, full: true })));
  const words = (r) => (r < T.rounds.length ? T.rounds[r].before : T.after);
  const key = (p) => p[0] + '+' + p[1];

  function drawWords(r, anim, hits) {
    const p = renderRows(rows.map((row, i) => [row, toks(words(r)[i][0])]), anim);
    if (hits) rows.forEach((row, i) => { for (const j of hits[i]) { row.children[j].classList.add('hot'); row.children[j + 1].classList.add('hot'); } });
    return p;
  }
  // 柱条按键复用：长度用 CSS 过渡变化，换名次时上下平移
  const barEls = new Map();
  function drawBars(r, anim) {
    const list = r == null ? [] : T.rounds[r].pairs.slice(0, 6), max = 9;
    const old = new Map([...barEls].map(([k, e]) => [k, e.getBoundingClientRect().top]));
    const keep = new Set(list.map(key));
    for (const [k, e] of barEls) if (!keep.has(k)) { e.remove(); barEls.delete(k); }
    list.forEach((p, i) => {
      let e = barEls.get(key(p));
      if (!e) { e = h('div', 'bar', `<span>${p[0]} + ${p[1]}</span><span class="trk"><span class="fill" style="width:0"></span></span><span class="n"></span>`); barEls.set(key(p), e); }
      bars.append(e);
      e.classList.toggle('best', i === 0);
      e.querySelector('.n').textContent = p[2];
      const f = e.querySelector('.fill');
      if (!anim) { f.style.transition = 'none'; f.style.width = (p[2] / max) * 100 + '%'; f.offsetWidth; f.style.transition = ''; }
      else requestAnimationFrame(() => (f.style.width = (p[2] / max) * 100 + '%'));
    });
    if (anim) for (const [k, e] of barEls) {
      const y0 = old.get(k), y1 = e.getBoundingClientRect().top;
      if (y0 == null) e.animate([{ opacity: 0 }, { opacity: 1 }], { duration: dur(300) });
      else if (Math.abs(y0 - y1) > 1) e.animate([{ transform: `translateY(${y0 - y1}px)` }, { transform: 'none' }], { duration: dur(450), easing: 'cubic-bezier(.2,.7,.2,1)' });
    }
  }
  function drawRules(n, anim) {
    rules.replaceChildren(...T.rounds.slice(0, n).map((r, i) => h('div', 'rule', `<span class="k">${i + 1}</span><span>${r.pick[0]} + ${r.pick[1]}</span><span>→</span><span class="r">${r.pick.join('')}</span><span class="id">#${10 + i}</span>`)));
    if (anim && n) rules.lastChild.animate([{ opacity: 0, transform: 'translateX(-16px)' }, { opacity: 1, transform: 'none' }], { duration: dur(380), easing: 'cubic-bezier(.2,.7,.2,1)' });
    vocab.textContent = `词表：10 个字母（编号 #0–#9）+ ${n} 个合成的符号 = ${10 + n} 项`;
  }

  function capCount(r) {
    const R = T.rounds[r], [a, b] = R.pick;
    const parts = R.before.map(([, c], i) => [T.corpus[i][0], c * R.hits[i].length]).filter((x) => x[1]).map(([w, n]) => `${w}（${n} 次）`).join('、');
    let s = r ? `第 ${r + 1} 轮：上一轮的合并改变了相邻关系，按新的切分重新数一遍。` : `第 1 轮：数一遍所有相邻对。`;
    s += `<b>${a} + ${b}</b> 出现在 ${parts} 里，共 ${R.count} 次，是最多的一对。`;
    if (R.ties.length > 1) s += ` 和它并列的还有 ${R.ties.slice(1).map((p) => p.join(' + ')).join('、')}；并列时这里取字母顺序靠前的一对，真实实现各有自己的规则。`;
    return s;
  }
  const n = 1 + T.rounds.length * 2 + 1;
  new Player(sec, n, async (k, ctx) => {
    const cap = (s) => (sec.querySelector('.cap').innerHTML = s);
    if (k === 0) {
      cap('语料里 low 出现 5 次、lower 2 次、newest 6 次、widest 3 次。先把每个词拆成单个字母，初始词表就是这 10 个字母。按出现次数加权，整个语料一共 79 块。');
      drawBars(null); setStale(false); drawRules(0); drawLen(0); return drawWords(0, false);
    }
    if (k === n - 1) {
      cap('学满 8 条规则，演示到这里停下。并不是没有可合并的对了：lower 还剩 low、e、r 三块，widest 还剩 w、i、dest。low 和 newest 已经是完整的词，语料从 79 块缩到了 26 块。训练的产物就是右边这张<b>有先后顺序</b>的规则表。Qwen3 用同样的办法，从 256 个字节出发学了 151,387 条规则。');
      drawBars(null); setStale(false); drawRules(T.rounds.length); drawLen(T.rounds.length); return drawWords(T.rounds.length, false);
    }
    const r = Math.floor((k - 1) / 2), merge = (k - 1) % 2 === 1, R = T.rounds[r];
    if (!merge) {
      cap(capCount(r)); drawRules(r); drawLen(r, R.count); setStale(false);
      drawBars(r, ctx.anim);
      await drawWords(r, false, ctx.anim ? null : R.hits);
      if (ctx.anim) { await ctx.wait(450); drawWords(r, false, R.hits); }
      return;
    }
    cap(`把每个词里的 <b>${R.pick[0]} + ${R.pick[1]}</b> 都合成 <b>${R.pick.join('')}</b>，记成第 ${r + 1} 条规则，新符号领到编号 ${10 + r}。语料从 ${T.lens[r]} 块缩到 ${T.lens[r + 1]} 块。下一轮把 ${R.pick.join('')} 当成一个整块来数。`);
    drawBars(r, false); setStale(true);
    if (ctx.anim) {
      await drawWords(r, false, R.hits);
      await Promise.all(rows.map((row, i) => squeeze(row, R.hits[i])));
      await ctx.wait(80);
    }
    drawRules(r + 1, ctx.anim); drawLen(r + 1);
    await drawWords(r + 1, ctx.anim);
  }, { hold: 1000 });
}
