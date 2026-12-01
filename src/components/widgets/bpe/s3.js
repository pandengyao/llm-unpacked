// 图 5：按规则表切新文本（先用小语料的规则，再用 Qwen3 的）
import { D, $, h, esc, fmt, spans, renderRow, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec), pick = $('.pick', sec);
  const row = h('div', 'row');
  const NS = 'http://www.w3.org/2000/svg', W = 720, X0 = 16, X1 = 684;
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} 92`);
  stage.append(row, svg);
  let sx, dots, ptr;
  function axis(toy) {
    const MAXR = toy ? D.train.rounds.length : D.merges;
    sx = toy ? (r) => X0 + ((r - 1) / (MAXR - 1)) * (X1 - X0) : (r) => X0 + (Math.log10(r) / Math.log10(MAXR)) * (X1 - X0);
    let s = toy ? `<text class="ttl" x="${X0}" y="12">小语料的规则表：第 1 条 … 第 ${MAXR} 条（越往左学得越早）</text>`
      : `<text class="ttl" x="${X0}" y="12">Qwen3 的规则表：第 1 条 … 第 ${fmt(MAXR)} 条（对数刻度，越往左学得越早）</text>`;
    s += `<line class="ax" x1="${X0}" x2="${X1}" y1="56" y2="56"/>`;
    const ticks = toy ? D.train.rounds.map((r, i) => i + 1) : [1, 10, 100, 1000, 10000];
    for (const t of ticks) s += `<line class="tk" x1="${sx(t)}" x2="${sx(t)}" y1="51" y2="61"/><text x="${sx(t)}" y="80" text-anchor="middle">${toy ? D.train.rounds[t - 1].pick.join(' + ') : fmt(t)}</text>`;
    if (!toy) s += `<line class="tk" x1="${sx(100000)}" x2="${sx(100000)}" y1="51" y2="61"/><line class="tk" x1="${X1}" x2="${X1}" y1="49" y2="63"/><text x="${X1}" y="80" text-anchor="end" dx="34">${fmt(MAXR)}</text>`;
    s += `<g class="dots"></g><g class="ptr" style="opacity:0"><line x1="0" x2="0" y1="30" y2="56"/><text x="0" y="26" text-anchor="middle"></text></g>`;
    svg.innerHTML = s;
    dots = svg.querySelector('.dots'); ptr = svg.querySelector('.ptr');
  }

  const lab = (t) => (t.full ? `<b>${esc(t.t)}</b>` : `<code>${t.t}</code>`);
  function badges(st, best) {
    const kids = [...row.children].filter((c) => c.dataset.s != null);
    let lastR = -1e9;
    st.cands.forEach((r, j) => {
      const a = kids[j], b = kids[j + 1];
      const x = (a.offsetLeft + a.offsetWidth + b.offsetLeft) / 2;
      const e = h('span', 'badge' + (r == null ? ' none' : '') + (best && j === st.pick ? ' best' : ''), r == null ? '—' : fmt(r));
      e.style.left = x + 'px';
      row.append(e);
      // 和左边那个徽标重叠时抬到上一层
      const w = e.offsetWidth, l = x - w / 2;
      if (l < lastR + 3) { e.classList.add('up'); } else lastR = x + w / 2;
    });
  }
  function strip(ranks, cur) {
    dots.innerHTML = ranks.map((r, i) => `<circle class="dot${i < ranks.length - 1 || cur == null ? ' old' : ''}" cx="${sx(r)}" cy="56" r="5"/>`).join('');
    if (cur == null) { ptr.style.opacity = 0; return; }
    ptr.style.opacity = 1; ptr.style.transform = `translateX(${sx(cur)}px)`;
    ptr.querySelector('text').textContent = `第 ${fmt(cur)} 条`;
  }

  let player;
  function load(ex) {
    if (player) player.kill();
    $('.ctl', sec).replaceChildren();
    axis(!!ex.toy);
    const steps = ex.steps, M = steps.length - 1, n = 1 + 2 * M + 1;
    const toks = (i, ids) => spans(steps[i].tokens.map((t, j) => ({ ...t, id: ids ? ex.ids[j] : null })));
    const used = (i) => steps.slice(0, i).map((x) => x.rank);
    player = new Player(sec, n, async (k, ctx) => {
      const cap = (x) => (sec.querySelector('.cap').innerHTML = x);
      stage.classList.toggle('show-ids', k === n - 1);
      if (k === 0) {
        renderRow(row, toks(0), false); strip([], null);
        const nb = steps[0].tokens.length;
        if (ex.toy) return cap(`起点：<b>${esc(ex.text)}</b> 不在小语料里。先拆成 ${nb} 个字母，然后只用图 4 学到的 8 条规则来合并。`);
        return cap(`起点：把 <b>${esc(ex.text)}</b> 拆成 ${nb} 个字节，每个字节先当一个 token。${ex.text.match(/[^\x00-\x7f␣]/) ? '虚线框表示单个字节还凑不成完整的字，显示的是它的十六进制。' : ''}`);
      }
      if (k === n - 1) {
        renderRow(row, toks(M, true), false); strip(used(M), null);
        const fin = steps[M].tokens.map((t) => lab(t)).join('、');
        if (ex.toy) return cap(`当前已没有相邻对能匹配规则，切分结束：${fin}，在小语料的词表里编号是 ${ex.ids.join('、')}。${ex.text === 'newer' ? '演示只学了 8 条规则，停下时还没学到 e + r，所以 er 合不起来。' : '语料里没有这个词，但它的片段都学过。'}`);
        return cap(`当前已没有相邻对能匹配规则，切分结束：${fin}，共 <b>${ex.ids.length} 个 token</b>，编号 ${ex.ids.map(fmt).join('、')}。规则轴上的点从左往右排开：切新文本，就是按训练时的先后把这些合并重放一遍。`);
      }
      const i = Math.floor((k - 1) / 2), merge = (k - 1) % 2 === 1, st = steps[i];
      const A = st.tokens[st.pick], B = st.tokens[st.pick + 1];
      if (!merge) {
        const live = st.cands.filter((r) => r != null).length;
        // 和被选中的一对共用一块的邻居对：它们在抢同一块
        const nb = [[st.pick - 1, A], [st.pick + 1, B]].filter(([j]) => st.cands[j] != null).map(([j, sh]) => ({ r: st.cands[j], sh, x: st.tokens[j], y: st.tokens[j + 1] })).sort((p, q) => p.r - q.r)[0];
        let msg = `查表：${st.cands.length} 个相邻对里有 ${live} 对在规则表里。排名最靠前的是 ${lab(A)} + ${lab(B)}（第 ${fmt(st.rank)} 条），合并它。`;
        if (nb) msg += `旁边的 ${lab(nb.x)} + ${lab(nb.y)}（第 ${fmt(nb.r)} 条）也包含 ${lab(nb.sh)}，但排名靠后；${lab(A)} + ${lab(B)} 合掉以后，这一对就不存在了。`;
        cap(msg);
        await renderRow(row, toks(i), false);
        strip(used(i), null);
        if (ctx.anim) { badges(st, false); await ctx.wait(500); row.querySelectorAll('.badge').forEach((b) => b.remove()); }
        badges(st, true);
        strip(used(i), st.rank);
        return;
      }
      const C = steps[i + 1].tokens[st.pick];
      const whole = C.full && !A.full && !B.full ? `字节凑齐了，合成完整的 ${lab(C)}。` : C.full && !(A.full && B.full) ? `合成了 ${lab(C)}。` : `合成 ${lab(C)}。`;
      cap(`${lab(A)} + ${lab(B)} → ${whole}新块和左右邻居组成了新的相邻对。新块是第 ${fmt(st.rank)} 条才合出来的，所以含有它的规则只可能排在这条之后；下一步重新查表。`);
      strip(used(i + 1), st.rank);
      if (ctx.anim) {
        await renderRow(row, toks(i), false); badges(st, true);
        row.querySelectorAll('.badge').forEach((b) => b.animate([{ opacity: 1 }, { opacity: 0 }], { duration: dur(200), fill: 'forwards' }));
        await squeeze(row, [st.pick]);
      }
      await renderRow(row, toks(i + 1), ctx.anim);
    }, { hold: 700, autoplay: !player });
  }
  const all = [...D.toyEncode.filter((e) => e.label === '没见过的词'), ...D.encode];
  const addBtn = (ex, first) => {
    const b = h('button', 'chip-btn' + (first ? ' on' : ''), esc(ex.text));
    b.onclick = () => { pick.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b)); load.started = true; load(ex); };
    pick.append(b);
  };
  pick.append(h('span', 'tag', '用小语料的 8 条规则'));
  all.filter((e) => e.toy).forEach((ex, i) => addBtn(ex, i === 0));
  pick.append(h('span', 'sep'), h('span', 'tag', '用 Qwen3 的规则'));
  all.filter((e) => !e.toy).forEach((ex) => addBtn(ex, false));
  load(all[0]);
}
