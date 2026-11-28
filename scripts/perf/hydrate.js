async () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const H = document.documentElement.scrollHeight;
  for (let y = 0; y < H; y += 600) { window.scrollTo(0, y); await sleep(120); }
  await sleep(1500);
  const islands = [...document.querySelectorAll('astro-island')];
  const fail = [];
  const list = islands.map((el) => {
    const url = el.getAttribute('component-url') || '';
    const name = url.split('/').pop().replace(/\?.*$/, '');
    const hydrated = !el.hasAttribute('ssr');
    const r = el.getBoundingClientRect();
    if (!hydrated) fail.push('not hydrated: ' + name);
    if (r.width > 0 && el.scrollWidth > el.clientWidth + 2 && el.clientWidth > 0) fail.push('overflow: ' + name);
    return { name, hydrated, w: Math.round(r.width), h: Math.round(r.height) };
  });
  // KaTeX 的根号 SVG 和 MathML 辅助元素本身很宽但被裁掉，读者看不到，不算溢出
  const wide = [...document.querySelectorAll('main *')].filter((e) => !e.closest('.katex') && e.getBoundingClientRect().right > innerWidth + 1).slice(0, 5).map((e) => e.tagName + '.' + e.className);
  if (wide.length) fail.push('page overflow: ' + wide.join(', '));
  return { H, islands: list, fail };
}
