// 图 2：同一句话按字节、字符、词、BPE 四种单位切
import { D, $, h, esc, fmt, spans, renderRow, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec), C = D.cuts;
  const row = h('div', 'row'), side = h('div', 'side');
  side.innerHTML = `<div class="stat"><div class="v n"></div><div class="k">个 token</div><div class="meter"><i></i></div></div>
    <div class="stat"><div class="v voc"></div><div class="k">词表大小</div><div class="k2 note"></div></div>`;
  stage.append(row, side);
  const cuts = [
    { id: 'bytes', name: '字节', toks: C.bytes, voc: '256', note: '所有文本都能表示',
      cap: '按<b>字节</b>切：词表最小，只有 256 项，也不会遇到不认识的字。但这句话变成了 57 个 token，一个汉字占 3 个，而且单个字节大多没有意义。' },
    { id: 'chars', name: '字符', toks: C.chars, voc: '十几万', note: '要覆盖 Unicode 已收录的 15 万多个字符',
      cap: '按<b>字符</b>切：43 个 token。中文一个字一块，英文单词拆成字母，英文部分的序列很长。想覆盖所有已收录的字符，起始词表就要十几万项。' },
    { id: 'words', name: '词', toks: C.words, voc: '收不全', note: 'run、runs、running 各占一项；新词、错别字、人名总有漏的',
      cap: '按<b>词</b>切（手工切的）：只要 10 个 token，单位接近我们说的词。但词表收不全，遇到没收的词只能换成“未知词”标记，原文的区别就丢了；中文没有空格，还得先做中文分词。' },
    { id: 'bpe', name: 'BPE', toks: C.bpe, voc: '151,643', note: '256 个字节 + 151,387 个合并出来的 token，不含直接加入的 token',
      cap: '<b>BPE</b>（Qwen3）：11 个 token，和按词切差不多短。“我喜欢”合成了一块，unbelievably 留成两块；没有可用规则的部分会停在更小的片段，最细是单个字节，所以任何输入都能表示。' },
  ];
  const ctl = $('.ctl', sec), seg = h('div', 'seg');
  const btns = cuts.map((c, i) => { const b = h('button', 'chip-btn', c.name); b.onclick = () => { auto = false; show(i, true); }; seg.append(b); return b; });
  ctl.append(h('span', 'label', '按什么单位切：'), seg);
  let cur = -1, auto = true;
  function show(i, anim) {
    if (i === cur) return;
    cur = i; const c = cuts[i];
    btns.forEach((b, j) => b.classList.toggle('on', j === i));
    renderRow(row, spans(c.toks), anim);
    $('.n', side).textContent = c.toks.length;
    $('.meter i', side).style.width = (c.toks.length / C.bytes.length) * 100 + '%';
    $('.voc', side).textContent = c.voc; $('.note', side).textContent = c.note;
    sec.querySelector('.cap').innerHTML = c.cap;
  }
  show(0, false);
  // 第一次滚到这里时自动走一遍四种切法；读者一点按钮就停
  if (!RM) {
    // 第一次滚到这里时自动走一遍四种切法；读者点了按钮、或者图滚出视野，就停下
    let started = false;
    const io = new IntersectionObserver(async (es) => {
      if (!es[0].isIntersecting) { if (started) { auto = false; io.disconnect(); } return; }
      if (started) return;
      started = true;
      for (let i = 1; i < cuts.length; i++) { await wait(Math.max(2600, cuts[i - 1].cap.replace(/<[^>]+>/g, '').length * 60)); if (!auto) return; show(i, true); }
    }, { threshold: 0.6 });
    io.observe(sec);
  }
}
