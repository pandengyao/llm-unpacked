async () => {
  const find = selector => document.querySelector(selector);
  const all = selector => [...document.querySelectorAll(selector)];
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const fail = [];
  function check(ok, message) { if (!ok) fail.push(message); }
  async function click(selector, index = 0) {
    const element = all(selector)[index];
    element.scrollIntoView({ block:'center', inline:'nearest', behavior:'instant' });
    await wait(100);
    element.click();
    await wait(80);
  }
  // These controls are reachable directly from the outline, before any scrolling.
  const guessButton = find('section[aria-label="预测罕见字的切分"] button');
  check(!guessButton.closest('astro-island').hasAttribute('ssr') && !guessButton.disabled,
    '从目录跳转前，罕见字测验应已就绪');
  for (const selector of ['figure.routes','details.compare','#bpe-advanced']) {
    check(!find(selector).closest('astro-island').hasAttribute('ssr'), '展开前应已就绪：' + selector);
  }
  const context = 'figure[aria-label^="比较同一组"]';
  const lookup = 'figure[aria-label^="从 token"]';
  const input = find('#tokenizer-input');
  const ids = () => all('.token-result code').map(e => Number(e.textContent)).join(',');
  const edit = text => { input.value = text; input.dispatchEvent(new Event('input',{ bubbles:true })); };
  await click(context+' .switch button', 1);
  await click(context+' .row', 2);
  check(ids()==='104949,104949' && find(lookup+' .matrix').children.length===1, '重复 ID 应共用一个词表行');
  check(find(lookup+' .position[aria-pressed=true]').textContent.includes('2'), '应追踪末尾的模型');
  await click(lookup+' .position');
  check(find(lookup+' .mask svg').getAttribute('aria-label').includes('1 至 1'), '换位置应改变因果遮罩');
  await click(lookup+' .vector button',7);
  check(find(lookup+' output').textContent.includes('0.07275'), '没有显示模型权重的第 7 维');
  edit('尚未提交的编辑');
  await click(context+' .row', 2);
  check(input.value==='模型模型', '重选当前上下文应恢复输入');
  edit('自定义请求 in flight');
  input.form.requestSubmit();
  find(context+' .row:last-child').click();
  await wait(1200);
  check(input.value==='模型模型' && ids()==='104949,104949', '迟到的 Worker 响应覆盖了上下文选择');

  await click('.presets button',0);
  const studio = '#bpe-studio';
  check(find(studio+' .child').textContent==='E8 AF', '初始特写应预告 E8 + AF');
  await click(studio+' [aria-label="下一步"]');
  check(find(studio+' .operation strong').textContent==='刚刚合并' && all(studio+' .pieces button').length===14,'前进后的合并与段数');
  const ghost = find(studio+' .ghost');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  check(ghost && (getComputedStyle(ghost).display==='none')===reduce, '合并动效应遵循系统减弱动态偏好');
  await click(studio+' [aria-label="上一步"]');
  check(find(studio+' .operation strong').textContent==='刚刚拆开' && all(studio+' .pieces button').length===15,'撤销应恢复同一对字节');
  await click(studio+' .ends button',1);
  const pieces = all(studio+' .pieces button');
  check(pieces.map(b => b.textContent).join('|')==='大|语言|模型','最终回放与首屏输出不一致');
  check(pieces.every((b,i) => b.style.getPropertyValue('--tone')===all('.token-result button')[i].style.getPropertyValue('--tone')),'最终 token 在两处的指代颜色应一致');
  await click(studio+' .pieces button',2);
  check(find(lookup+' .id').textContent.includes('104949'),'最终片段未联动查表');
  await click(studio+' .ends button');
  await click(studio+' .rules summary');
  await click(studio+' .rank-list button',1);
  check(!!find(studio+' .node.preview'),'候选规则应高亮两个片段');
  await click(studio+' .apply');
  await click(studio+' .lens summary');
  await click(studio+' .letters button',1);
  await click(studio+' .octets button',2);
  check(find(studio+' .assembly').textContent.includes('U+8BED'),'语的 UTF-8 解码错误');

  await click('.presets button',3);
  const map = find('.map-scroll');
  check(innerWidth < 1024 || map.scrollWidth<=map.clientWidth+1,'桌面预切分示例整图应可见');
  check(all('.token-result .cut').length===4,'正则预切分线应保留');
  await click('.presets button',5);
  check(all('.threads path').length===2,'罕见字应有两条连接线');
  await click('.token-result button',1);
  check(find('.byte-ruler .active').textContent==='98','应能查看不完整字符的最后一个字节');
  check(!!find(lookup+' .unsampled'),'无权重样本时应只显示查表地址');

  const routes = find('figure.routes');
  const fold = routes.closest('details');
  fold.open = true;
  routes.scrollIntoView({ block:'center' }); await wait(400);
  await click('.routes .inputs button',4);
  for (let m=0; m<4; m++) {
    await click('.routes .method',m);
    check(!!find('.routes .line.active .segment[aria-pressed=true]'), '切分方法 '+m+' 没有选中片段');
  }
  await click('.routes .matrix button',1);
  check(find('.routes .attention').textContent.includes('第 2 行'), '第二个位置的遮罩错误');
  fold.open = false;
  await click('details.compare summary');
  await click('details.compare .orders button',1);
  check(find('details.compare .cut code').textContent.includes('ab'), '教学规则顺序切换失败');
  await click('details.compare summary');

  const advanced = find('#bpe-advanced').closest('details.aside');
  advanced.open = true;
  advanced.scrollIntoView(); await wait(350);
  await click('.extra button',1);
  await click('#bpe-advanced .ends button',1);
  check(all('#bpe-advanced .pieces button').length===3,'U+20000 进阶回放应得到三个 token');
  advanced.open = false;
  for (const item of all('.predict')) {
    const island = item.closest('astro-island');
    item.scrollIntoView({ block:'center', behavior:'instant' });
    for (let attempt=0; island.hasAttribute('ssr') && attempt<50; attempt++) await wait(60);
    check(!island.hasAttribute('ssr'), '可视区内的预测题没有完成水合');
    const quiz = island.querySelector('.predict');
    quiz.querySelector('.options button').click();
    await wait(250);
    check(!!quiz.querySelector('.explain'), '预测题没有揭晓：' + quiz.querySelector('.prompt').textContent);
    quiz.querySelector('.again')?.click();
  }
  const outline = all('nav[data-article-outline] a').find(a => a.offsetWidth>0) ?? find('.inline-toc a');
  if (outline) {
    if (outline.closest('details')) outline.closest('details').open=true;
    outline.click(); await wait(180);
    check(!!document.getElementById(decodeURIComponent(location.hash.slice(1))),'章节导航错误');
  }
  check(document.documentElement.scrollWidth===innerWidth,'整页发生横向溢出');
  return { fail };
}
