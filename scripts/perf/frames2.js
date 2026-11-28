// 帧检查（和 scripts/perf/suite.js 同一标准）：每个操作先做一遍预热（第一次点击可能要下载新字的字体切片），
// 再量一遍；超过 20ms 时再量一次，两次都超才算失败。2026-11-27 实测空闲时无头 Chrome 的帧间隔中位 16.7ms、最长 17.7ms
// （垂直同步抖动），所以 17–20ms 不算掉帧；掉一帧会到 33ms 左右。减少动态效果时（REDUCE=1）另查有没有位移/缩放动画。
async () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  for (let y = 0; y < document.documentElement.scrollHeight; y += 700) { window.scrollTo(0, y); await sleep(100); }
  await sleep(800);
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const moving = new Set();
  const frames = async (fn, ms = 450) => {
    let last = performance.now(), worst = 0, going = true;
    const loop = (async () => {
      while (going) {
        await new Promise((r) => requestAnimationFrame(r)); const n = performance.now(); worst = Math.max(worst, n - last); last = n;
        if (reduce) for (const a of document.getAnimations()) {
          const dur = a.effect?.getComputedTiming?.().duration ?? 0; if (typeof dur === 'number' && dur <= 1) continue;
          const kf = a.effect?.getKeyframes ? a.effect.getKeyframes() : [];
          const tgt = a.effect?.target; const cls = tgt ? (typeof tgt.className === 'string' ? tgt.className : tgt.className?.baseVal) : '';
          if (kf.some((k) => (k.transform && k.transform !== 'none') || k.translate || k.scale)) moving.add('anim:' + cls);
          if (a.transitionProperty && /^(transform|translate|scale|rotate|width|height|left|top|right|bottom|x|y|cx|cy|r|inset)$/.test(a.transitionProperty)) moving.add('transition:' + a.transitionProperty + ':' + cls);
        }
      }
    })();
    await fn(); await sleep(ms); going = false; await loop;
    return Math.round(worst * 10) / 10;
  };
  const out = [], fail = [];
  for (const el of document.querySelectorAll('astro-island')) {
    const name = (el.getAttribute('component-url') || '').split('/').pop().replace(/\..*$/, '');
    if (/Search|Predict/.test(name)) continue;
    el.scrollIntoView({ block: 'center' }); await sleep(400);
    moving.clear();
    const acts = [];
    for (const b of [...el.querySelectorAll('button:not([disabled])')].filter((b) => b.offsetParent).slice(0, 14))
      acts.push({ label: 'click ' + (b.textContent || b.getAttribute('aria-label') || '').trim().slice(0, 16), fn: async () => b.click() });
    for (const s of el.querySelectorAll('input[type=range]')) {
      const rc = s.getBoundingClientRect(); if (!rc.width) continue; const y = rc.top + rc.height / 2;
      acts.push({ label: 'drag', fn: async () => { await window.__drag(rc.left + 4, y, rc.right - 4, 24); await window.__drag(rc.right - 4, y, rc.left + 4, 24); } });
    }
    for (const a of acts) await frames(a.fn, 250); // 预热
    let worst = 0; const slow = [];
    for (const a of acts) {
      let w = await frames(a.fn);
      if (w > 20) { const w2 = await frames(a.fn); if (w2 > 20) slow.push(`${a.label} ${w}/${w2}ms`); w = Math.min(w, w2); }
      worst = Math.max(worst, w);
    }
    const rec = { name, actions: acts.length, worst };
    if (slow.length) { rec.slow = slow; fail.push(`${name}: ${slow.join('; ')}`); }
    if (reduce && moving.size) { rec.moving = [...moving].slice(0, 4); fail.push(`${name} 减少动态效果时仍有位移：${rec.moving.join(', ')}`); }
    out.push(rec);
  }
  return { reduce, out, fail };
}
