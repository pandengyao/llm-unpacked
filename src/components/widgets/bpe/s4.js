// 图 6：预切分，再在块内合并
import { D, $, h, esc, fmt, spans, renderRow, renderRows, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec), P = D.pretok;
  // 给这句话的预切分块加展示用的标签（汉字也算字母，标签不和正则分支一一对应）。颜色只区分标签
  const kindOf = (t) => {
    if (/^\d$/.test(t)) return ['数字', 4];
    if (/^[\u4e00-\u9fff]+$/.test(t)) return ['汉字串', 1];
    if (/^␣[A-Za-z]+$/.test(t)) return ['空格 + 字母串', 2];
    if (/^[^A-Za-z\u4e00-\u9fff\d␣][A-Za-z]+$/.test(t)) return ['符号 + 字母串', 2];
    if (/^[A-Za-z]+$/.test(t)) return ['字母串', 2];
    return ['标点', 3];
  };
  const box = h('div', 'chunks'), total = h('div', 'total'), mlog = h('div', 'mlog');
  const flow = h('div', 'flow');
  const stages = ['原文', '预切分块', '块内拆成字节', '块内合并', '编号'];
  stages.forEach((t, i) => { if (i) flow.append(h('span', 'ar', '→')); flow.append(h('span', 'st', t)); });
  const setFlow = (i) => flow.querySelectorAll('.st').forEach((e, j) => e.classList.toggle('on', j === i));
  stage.append(flow, box, total, mlog);
  const lab = (t) => (t.full ? esc(t.t).replace(/␣/g, '␣') : t.t);
  function log(t) {
    // 第 t 轮每个还在合并的块：合了哪一对、用的是第几条规则
    mlog.replaceChildren();
    if (t == null) return;
    for (const x of grps) {
      const st = x.c.steps[t - 1];
      if (!st || st.pick == null) continue;
      const a = st.tokens[st.pick], b = st.tokens[st.pick + 1], c = x.c.steps[t].tokens[st.pick];
      mlog.append(h('span', 'c', `「${disp(x.c.text)}」`), h('span', 'm', `${lab(a)} + ${lab(b)} → ${lab(c)}`), h('span', 'r', `第 ${fmt(st.rank)} 条`));
    }
  }
  const grps = P.chunks.map((c) => {
    const g = h('div', 'grp'); const [name, k] = kindOf(c.text);
    g.style.setProperty('--c', `var(--o${k})`); g.style.setProperty('--ci', `var(--o${k}-ink)`);
    const body = h('div'), lab = h('div', 'kind', name);
    g.append(body, lab); box.append(g);
    return { g, body, c, row: null };
  });
  const M = Math.max(...P.chunks.map((c) => c.steps.length - 1));
  const at = (c, t) => Math.min(t, c.steps.length - 1);
  const toks = (c, t, ids) => spans(c.steps[at(c, t)].tokens.map((x, j) => ({ ...x, id: ids ? c.tokens[j].id : null })));
  const disp = (t) => esc(t).replace(/␣/g, '<span class="muted">␣</span>');

  function showText() { for (const x of grps) { x.row = null; x.body.replaceChildren(h('span', 'txt', disp(x.c.text))); } }
  function showRows(t, ids, anim) {
    for (const x of grps) if (!x.row) { x.row = h('div', 'row'); x.body.replaceChildren(x.row); }
    return renderRows(grps.map((x) => [x.row, toks(x.c, t, ids)]), anim);
  }
  function setJoined(on, anim) {
    const old = anim ? grps.map((x) => x.g.getBoundingClientRect().left) : null;
    box.classList.toggle('joined', on);
    if (anim) grps.forEach((x, i) => { const dx = old[i] - x.g.getBoundingClientRect().left; if (Math.abs(dx) > 0.5) x.g.animate([{ transform: `translateX(${dx}px)` }, { transform: 'none' }], { duration: dur(520), easing: 'cubic-bezier(.2,.7,.2,1)' }); });
  }
  const count = (t) => P.chunks.reduce((s, c) => s + c.steps[at(c, t)].tokens.length, 0);
  const n = 3 + M + 1;
  new Player(sec, n, async (k, ctx) => {
    const cap = (x) => (sec.querySelector('.cap').innerHTML = x);
    stage.classList.toggle('show-ids', k === n - 1);
    log(null);
    if (k <= 1) {
      cap(k === 0 ? `还是这句话：<b>${esc(P.text)}</b>` : `正则先把它划成 ${P.chunks.length} 个预切分块：汉字串一块；英文单词连同前面的空格一块；末尾的句号单独一块。中文句号“。”进了 Tokenization 那一块：正则允许一串字母前面带一个既不是字母、也不是数字的字符，“。”符合这个条件。这些块只是合并的范围，还不是 token。`);
      setFlow(k); showText(); setJoined(k === 0, ctx.anim); total.innerHTML = '';
      return;
    }
    setJoined(false, false);
    if (k === 2) {
      cap(`每个预切分块各自拆成字节，一共 ${P.bytes} 个。之后每块单独做图 5 的合并过程，块和块之间的字节不会合到一起。这里让各块同步进行，方便对照；末尾的句号只有一个字节，没有可合并的。`);
      setFlow(2);
      if (ctx.anim) { grps.forEach((x) => x.body.firstChild?.animate([{ opacity: 1 }, { opacity: 0 }], { duration: dur(200), fill: 'forwards' })); await ctx.wait(200); }
      grps.forEach((x) => (x.row = null));
      await showRows(0, false, false);
      if (ctx.anim) grps.forEach((x) => x.row.animate([{ opacity: 0, transform: 'translateY(6px)' }, { opacity: 1, transform: 'none' }], { duration: dur(320) }));
      total.innerHTML = `当前 <b>${P.bytes}</b> 个 token（每个字节一个）`;
      return;
    }
    if (k === n - 1) {
      setFlow(4);
      await showRows(M, true, false);
      total.innerHTML = `${P.bytes} 个字节 → <b>${count(M)}</b> 个 token`;
      return cap(`切完了，一共 ${count(M)} 个 token，每个 token 换成词表里的编号，和图 1 完全一样。“。”虽然和 Tokenization 在同一个预切分块里，但规则表里没有能把它和后面字母合起来的规则，最后还是自己一个 token。`);
    }
    const t = k - 2; // 第 t 轮合并
    setFlow(3);
    const busy = grps.filter((x) => x.c.steps.length - 1 >= t);
    const fin = busy.filter((x) => x.c.steps.length - 1 === t).map((x) => `「${disp(x.c.text)}」`);
    let s = `第 ${t} 轮：${busy.length > 1 ? `${busy.length} 个预切分块各自合并了一对` : `只剩「${disp(busy[0].c.text)}」还有可用的规则，合并了一对`}，当前 token 数从 ${count(t - 1)} 降到 ${count(t)}。各块都选自己当前排名最靠前的规则，互不影响。`;
    if (fin.length) s += `${fin.join('')}合并后再也找不到可用的规则，${fin.length > 1 ? '这几块' : '这一块'}切完了。`;
    cap(s); log(t);
    if (ctx.anim) {
      await showRows(t - 1, false, false);
      await Promise.all(busy.map((x) => squeeze(x.row, [x.c.steps[t - 1].pick])));
    }
    await showRows(t, false, ctx.anim);
    total.innerHTML = `当前 <b>${count(t)}</b> 个 token`;
  }, { hold: 900 });
}
