// 分词页九张图的公共部件：token 方块、按字节区间做的 FLIP 动画、逐帧播放器。
// 数据由 scripts/tokenizer/bpe_story.py 生成。
import data from './data.json';
export const D = data;
export const SPEED = 1;
export const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
export const dur = (ms) => (RM ? 0 : ms * SPEED);
export const wait = (ms) => new Promise((r) => setTimeout(r, dur(ms)));
export const $ = (sel, root = document) => root.querySelector(sel);
export const h = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
export const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
export const fmt = (n) => n.toLocaleString('en-US');
export class Cancel extends Error {}

// 给一串 token 补上字节区间 [s, e)，FLIP 动画按区间认出“同一个块”
export function spans(tokens, base = 0) {
  let p = base;
  return tokens.map((t) => { const n = t.hex ? t.hex.split(' ').length : [...t.t].length; const o = { ...t, s: p, e: p + n }; p += n; return o; });
}

function chipEl(t) {
  const c = h('span', 'chip' + (t.full === false ? ' part code' : '') + (t.cls ? ' ' + t.cls : ''));
  c.dataset.s = t.s; c.dataset.e = t.e;
  const txt = t.full === false ? t.t : esc(t.t).replace(/␣/g, '<span class="sp">␣</span>');
  c.append(h('span', 't', txt));
  if (t.id != null) c.append(h('span', 'id', t.id));
  if (t.full === false) c.title = '这几个字节还凑不成一个完整的字';
  return c;
}

// 重画一行；animate 时，留下来的块平移到新位置，新合成的块从原来那几块的中心移过来并闪一下
export function renderRow(row, toks, animate) {
  const old = [];
  if (animate) for (const c of row.children) if (c.dataset.s != null) old.push({ s: +c.dataset.s, e: +c.dataset.e, r: c.getBoundingClientRect() });
  row.replaceChildren(...toks.map(chipEl));
  if (!animate || RM) return Promise.resolve();
  const anims = [];
  for (const c of row.children) flip(c, c.getBoundingClientRect(), old, anims);
  return Promise.all(anims.map((a) => a.finished.catch(() => {})));
}

// 一个方块从旧位置过渡到新位置：留下来的块平移；新合成的块从原来那几块的中心移过来并闪一下
function flip(c, r, old, anims) {
  const s = +c.dataset.s, e = +c.dataset.e;
  const same = old.find((o) => o.s === s && o.e === e);
  let cx, cy;
  if (same) { cx = same.r.left + same.r.width / 2; cy = same.r.top + same.r.height / 2; }
  else {
    const inside = old.filter((o) => o.s >= s && o.e <= e);
    const cont = old.find((o) => o.s <= s && o.e >= e);
    if (inside.length) {
      const l = Math.min(...inside.map((o) => o.r.left)), rr = Math.max(...inside.map((o) => o.r.right));
      cx = (l + rr) / 2; cy = inside[0].r.top + inside[0].r.height / 2;
      c.classList.add('born');
    } else if (cont) {
      const f = ((s + e) / 2 - cont.s) / (cont.e - cont.s);
      cx = cont.r.left + f * cont.r.width; cy = cont.r.top + cont.r.height / 2;
    }
  }
  if (cx == null) { anims.push(c.animate([{ opacity: 0 }, { opacity: 1 }], { duration: dur(300) })); return; }
  const dx = cx - (r.left + r.width / 2), dy = cy - (r.top + r.height / 2);
  if (Math.abs(dx) < 0.5 && Math.abs(dy) < 0.5) return;
  anims.push(c.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: 'none' }], { duration: dur(420), easing: 'cubic-bezier(.2,.7,.2,1)' }));
}

// 一次重画好几行：先量完所有旧位置，再统一换内容，最后统一量新位置，避免每行各触发一次布局
export function renderRows(jobs, animate) {
  if (!animate || RM) { for (const [row, toks] of jobs) row.replaceChildren(...toks.map(chipEl)); return Promise.resolve(); }
  const olds = jobs.map(([row]) => [...row.children].filter((c) => c.dataset.s != null).map((c) => ({ s: +c.dataset.s, e: +c.dataset.e, r: c.getBoundingClientRect() })));
  jobs.forEach(([row, toks]) => row.replaceChildren(...toks.map(chipEl)));
  const news = jobs.map(([row]) => [...row.children].map((c) => [c, c.getBoundingClientRect()]));
  const anims = [];
  jobs.forEach((_, i) => { for (const [c, r] of news[i]) flip(c, r, olds[i], anims); });
  return Promise.all(anims.map((a) => a.finished.catch(() => {})));
}

// 合并前的“挤一下”：要合并的两块互相靠拢，表示它们马上变成一块
export function squeeze(row, pairs) {
  const kids = [...row.children].filter((c) => c.dataset.s != null);
  const anims = [];
  for (const j of pairs) {
    const a = kids[j], b = kids[j + 1];
    if (!a || !b) continue;
    a.classList.add('hot'); b.classList.add('hot');
    if (RM) continue;
    const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
    const g = rb.left - ra.right;
    if (rb.top - ra.top > 4) continue; // 换行了就不挤
    anims.push(a.animate([{ transform: 'none' }, { transform: `translateX(${g / 2 + 1}px)` }], { duration: dur(260), easing: 'ease-in', fill: 'forwards' }));
    anims.push(b.animate([{ transform: 'none' }, { transform: `translateX(${-g / 2 - 1}px)` }], { duration: dur(260), easing: 'ease-in', fill: 'forwards' }));
  }
  return Promise.all(anims.map((a) => a.finished.catch(() => {})));
}

// 逐帧播放器：frames 是帧数，render(k, ctx) 画出第 k 帧；ctx.anim 表示从上一帧动画过渡
export class Player {
  constructor(sec, n, render, opt = {}) {
    this.sec = sec; this.n = n; this.render = render; this.k = 0; this.gen = 0; this.playing = false; this.hold = opt.hold ?? 900;
    this.capEl = $('.cap', sec);
    const ctl = $('.ctl', sec);
    this.bReset = h('button', 'chip-btn', '重来'); this.bPrev = h('button', 'chip-btn', '上一步');
    this.bPlay = h('button', 'chip-btn primary', '播放'); this.bNext = h('button', 'chip-btn', '下一步');
    this.range = h('input'); Object.assign(this.range, { type: 'range', min: 0, max: n - 1, value: 0 });
    this.range.setAttribute('aria-label', '跳到某一步');
    this.count = h('span', 'count');
    ctl.append(this.bReset, this.bPrev, this.bPlay, this.bNext, this.range, this.count);
    // 读者动过任何控件，就不再自动播放
    this.bReset.onclick = () => { this.touched = true; this.stop(); this.go(0, false); };
    this.bPrev.onclick = () => { this.touched = true; this.stop(); this.go(this.k - 1, false); };
    this.bNext.onclick = () => { this.touched = true; this.stop(); this.go(this.k + 1, true); };
    this.bPlay.onclick = () => { this.touched = true; this.playing ? this.stop() : this.play(); };
    this.range.oninput = () => { this.touched = true; this.stop(); this.go(+this.range.value, false); };
    this.go(0, false);
    if (!RM && opt.autoplay !== false) {
      // 第一次滚到这里时自动播一遍；图滚出视野就暂停，不在看不见的地方继续动
      let seen = false;
      const io = new IntersectionObserver((es) => {
        if (es[0].isIntersecting) { if (!seen) { seen = true; setTimeout(() => !this.dead && !this.touched && this.play(), 400); } }
        else if (this.playing) this.stop();
      }, { threshold: 0.6 });
      io.observe(sec); this.io = io;
    }
  }
  cap(html) { this.capEl.innerHTML = html; }
  kill() { this.dead = true; this.playing = false; this.gen++; this.io?.disconnect(); }
  async go(k, anim) {
    if (this.dead || k < 0 || k >= this.n) return;
    const g = ++this.gen; this.k = k;
    this.range.value = k; this.count.textContent = `${k + 1} / ${this.n}`;
    this.bPrev.disabled = k === 0; this.bNext.disabled = k === this.n - 1;
    if (!this.playing) this.bPlay.textContent = k >= this.n - 1 ? '再播一遍' : '播放';
    const ctx = { anim: anim && !RM, alive: () => g === this.gen, wait: async (ms) => { await wait(ms); if (g !== this.gen) throw new Cancel(); } };
    try { await this.render(k, ctx); this.done = true; } catch (e) { if (!(e instanceof Cancel)) throw e; }
  }
  async play() {
    if (this.k >= this.n - 1) await this.go(0, false);
    this.playing = true; this.bPlay.textContent = '暂停';
    while (this.playing && this.k < this.n - 1) {
      const g = this.gen + 1;
      await this.go(this.k + 1, true);
      if (g !== this.gen || !this.playing) break;
      // 停留时间按说明句长度定：大约每个字 55ms，至少 hold
      const len = (this.capEl.textContent || '').length;
      await wait(Math.max(this.hold, len * 55));
      if (g !== this.gen) break;
    }
    if (this.k >= this.n - 1) this.stop();
  }
  stop() { this.playing = false; this.bPlay.textContent = this.k >= this.n - 1 ? '再播一遍' : '播放'; }
}
