// 图 9：从分词推出来的几个现象（静态卡片，数据是 Qwen3 的实际切分）
import { D, $, h, esc, fmt, spans, renderRow, squeeze, Player, wait, dur, RM, SPEED } from './lib.js';
export default function mount(sec) {
  const stage = $('.stage', sec), F = D.facts;
  const disp = (t) => esc(t).replace(/␣/g, '<span class="sp">␣</span>');
  const cards = [
    ['前导空格会改变切分和编号', F.space, '预切分让空格进入后面单词所在的块，规则表又把它们合成了不同的 token：句首的 is、句中的 is、大写的 Is 是三个编号、三行向量。它们是同一个词，这一点模型要从训练里学。'],
    ['模型收到的不是字母', F.berry, '数 strawberry 里有几个 r 时，模型输入端拿到的是图里这一到三个编号，不是逐个展开的 10 个字母。分词结果里没有把每个字母单独列出来，所以 token 数不等于字母数。'],
    ['阿拉伯数字一位一个 token', F.digits, 'Qwen3 的预切分把数字一位一块，0–9 每个只占一个字节，BPE 又不能跨块合并，所以 2026 是 4 个 token。同一个数字永远是同一个编号；它在数里是个位还是千位，要看它在数字串里的位置。'],
    ['不同的字词，切分粗细不同', F.rare, '“苹果”是一个 token；魑魅魍魉每个字一个 token；“龘”在这里不能单独对应一个 token，被表示成两个字节片段，模型收到的是这两个片段各自的向量。'],
  ];
  for (const [title, exs, note] of cards) {
    const c = h('div', 'card show-ids');
    c.append(h('h3', '', title));
    for (const [src, toks] of exs) {
      const ex = h('div', 'ex'), row = h('div', 'row');
      ex.append(h('span', 'src', disp(src)), row);
      renderRow(row, spans(toks), false);
      c.append(ex);
    }
    c.append(h('p', '', note));
    stage.append(c);
  }
}
