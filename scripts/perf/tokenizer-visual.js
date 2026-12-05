async () => {
  const one = selector => document.querySelector(selector);
  const all = selector => [...document.querySelectorAll(selector)];
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const fail = [];
  const check = (ok, message) => { if (!ok) fail.push(message); };
  async function ready(selector) {
    const el = one(selector);
    el.scrollIntoView({ block: 'center', behavior: 'instant' });
    for (let i = 0; i < 50 && el.closest('astro-island')?.hasAttribute('ssr'); i++) await wait(50);
    check(!el.closest('astro-island')?.hasAttribute('ssr'), '没有水合：' + selector);
    return el;
  }
  async function click(selector, index = 0) {
    all(selector)[index].click();
    await wait(45);
  }
  function reveal(selector) {
    const element = one(selector);
    element.closest('details').open = true;
  }
  const ids = () => all('.token-result code').map(node => Number(node.textContent)).join(',');
  const lead = '.lead-figure .encoding-comparison';
  check(all(lead+' .encoding-count b').map(el => el.textContent).join('/') === '4/3/1', '「世界」首图数据有误');
  check(one(lead)?.textContent.includes('28428'), '首图缺少真实 ID');
  await ready(lead);
  for (const [index, expected] of [[1,'8/5/2'],[2,'2/2/1'],[0,'4/3/1']]) {
    await click(lead+' .samples button', index);
    check(all(lead+' .encoding-count b').map(el => el.textContent).join('/')===expected, '首屏样本未更新：'+expected);
    check(all(lead+' .samples button')[index].getAttribute('aria-pressed')==='true', '首屏样本选中状态');
  }

  const probability = await ready('#unigram-whole');
  check(one('.unigram .winner code').textContent==='a | bc', 'Unigram 默认路径不对');
  probability.value = '0.034';
  probability.dispatchEvent(new Event('input', {bubbles:true}));
  await wait(60);
  check(one('.unigram .winner code').textContent==='abc', 'Unigram 概率上调后未切换最优路径');
  check(all('.unigram .lattice > path.best').length===1, '已选中一块，但图中仍有多条高亮路径');
  probability.value = '0.033';
  probability.dispatchEvent(new Event('input', {bubbles:true}));
  await wait(60);
  check(one('.unigram .winner code').textContent==='a | bc', 'Unigram 概率调低后未恢复两块');

  await ready('.toy-bpe');
  for (const [index, total] of [43, 36, 29, 23, 17].entries()) {
    check(one('.toy-bpe .line-label strong').textContent === String(total), '第 '+index+' 步片段数有误');
    if (index < 4) await click('.toy-bpe .controls button', 1);
  }
  check(one('.toy-bpe .track-row:last-of-type .track').getAttribute('aria-label')==='low、e、s、t', '测试词切分错误');
  const seam = one('.toy-bpe .seam');
  check(seam && (getComputedStyle(seam).display==='none')===matchMedia('(prefers-reduced-motion: reduce)').matches, '演示需遵循减少动态效果');
  await click('.toy-bpe .controls button', 1);
  check(one('.toy-bpe .toy-toolbar strong').textContent.includes('4 / 4'), '末步仍可前进');
  await click('.toy-bpe .controls button');
  check(one('.toy-bpe .line-label strong').textContent==='23', '上一步没有恢复语料');

  await ready('#tokenizer-workbench');
  check(ids()==='26288,102064,104949', '默认 Qwen3 短词回归：'+ids());
  await click('.presets button', 5);
  check(all('.threads path').length===2, '罕见字应连到两个 token');
  await click('.token-result button', 1);
  check(one('.byte-ruler .active').textContent==='98', '未显示罕见字最后一个字节');

  await click('.presets button', 3);
  check(all('.token-result .cut').length===4, '预切分边界回归');
  reveal('#bpe-studio');
  await ready('#bpe-studio');
  await click('#bpe-studio [aria-label="下一步"]');
  check(one('#bpe-studio .operation strong').textContent==='刚刚合并', '真实 Qwen3 回放没有前进');
  await click('#bpe-studio [aria-label="上一步"]');
  check(one('#bpe-studio .operation strong').textContent==='刚刚拆开', '真实 Qwen3 回放不能后退');
  await click('#bpe-studio .ends button', 1);
  check(all('#bpe-studio .pieces button').length===all('.token-result button').length, '真实回放的终态与工作台不一致');
  reveal('figure .comparison');
  check(all('figure .comparison .difference').length>0, '缺少 WordPiece 差异边界');

  const input = one('#tokenizer-input');
  input.value = 'small tokenizer test 2026';
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.form.requestSubmit();
  for (let i = 0; i < 60 && !one('.original').textContent.includes('small'); i++) await wait(75);
  check(one('.original').textContent.includes('small'), '自由输入未完成：' + one('.feedback').textContent);
  check(one('figure .comparison').textContent.includes('small'), '对照未跟随输入');

  await ready('.predict');
  await click('.predict .options button', 1);
  check(one('.predict .explain')?.textContent.includes('猜对了'), '预测题未正确揭晓');

  const outline = all('nav[data-article-outline] a');
  check(outline.every(link => document.getElementById(decodeURIComponent(link.hash.slice(1)))), '本页目录有无效锚点');
  check(document.documentElement.scrollWidth === innerWidth, '整页发生横向溢出');
  return { fail };
}
