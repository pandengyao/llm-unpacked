// 一次跑完 KV cache 页上的主要状态变化，并检查结果。返回 { fail: [...], ... }，fail 为空才算通过。
// 用法：node scripts/perf/run.mjs http://localhost:4321/llm-unpacked/kv-cache/ scripts/perf/suite.js
async () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const fail = [];
  const check = (ok, msg) => { if (!ok) fail.push(msg); };
  // 帧检查：超过 17ms 时同样的操作再量一次，两次都超才算失败（无头 Chrome 的合成器偶尔会多出一帧，和页面无关）。
  // 用 frameCheck(label, fn, undo?)：fn 执行一次状态变化，undo 把它恢复，以便重量
  const retried = [];
  const frameCheck = async (label, fn, undo) => {
    let w = await frames(fn);
    if (w > 17 && undo) { await undo(); await sleep(300); retried.push(`${label} ${w.toFixed(1)}ms`); w = await frames(fn); }
    check(w <= 17, `${label}最长一帧 ${w.toFixed(1)}ms`);
  };
  const frames = async (fn, wait = 450) => {
    const ts = []; let on = true; const loop = (t) => { ts.push(t); if (on) requestAnimationFrame(loop); }; requestAnimationFrame(loop);
    await sleep(80); const start = ts.length; await fn(); await sleep(wait); on = false;
    const d = ts.slice(start).map((t, i) => t - ts[start + i - 1]); return Math.max(...d);
  };
  await sleep(1500);
  // 通过模型选择器选一个模型：常驻一行里有就直接点，没有就打开“全部模型”再点
  const pickIn = async (root, name) => {
    const b = [...root.querySelectorAll('.picker .row > .m-btn')].find((x) => x.textContent.trim() === name);
    if (b) { b.click(); return; }
    root.querySelector('.picker .more').click(); await new Promise((r) => setTimeout(r, 260));
    [...root.querySelectorAll('.picker .opt')].find((x) => x.textContent.trim() === name).click(); await new Promise((r) => setTimeout(r, 160));
  };
  const page = () => document.querySelector('.content .page');
  const side = document.getElementById('sidebar');
  const x = () => Math.round(page().getBoundingClientRect().left);

  // 侧栏收起、展开：满帧，位置连续（相邻两帧移动不超过 60px），最后落到对的位置
  const x0 = x();
  const track = []; let tr = true; const tl = () => { track.push(x()); if (tr) requestAnimationFrame(tl); };
  let w = await frames(async () => { requestAnimationFrame(tl); document.getElementById('side-toggle').click(); });
  tr = false;
  check(w <= 17, `收起侧栏最长一帧 ${w.toFixed(1)}ms`);
  const jumps = track.slice(1).map((v, i) => Math.abs(v - track[i]));
  check(Math.max(...jumps) <= 60, `收起时正文一帧跳了 ${Math.max(...jumps)}px`);
  check(document.documentElement.dataset.side === 'closed' && x() < x0, `收起后正文没有左移（${x0} → ${x()}）`);
  w = await frames(async () => document.getElementById('side-toggle').click());
  check(w <= 17, `展开侧栏最长一帧 ${w.toFixed(1)}ms`);
  check(Math.abs(x() - x0) <= 1, `展开后正文没回到原位（${x()} vs ${x0}）`);

  // 真实拖动侧栏宽度：跟手，松手才保存
  localStorage.removeItem('llmu-side-w');
  const rz = side.querySelector('.resizer').getBoundingClientRect();
  const sw0 = side.getBoundingClientRect().width;
  w = await frames(() => window.__drag(rz.left + 4, 300, rz.left + 4 + 100, 20), 200);
  const sw1 = side.getBoundingClientRect().width;
  check(Math.abs(sw1 - sw0 - 100) <= 2, `拖 100px 后宽度变了 ${Math.round(sw1 - sw0)}px`);
  check(localStorage.getItem('llmu-side-w') === String(Math.round(sw1)), '松手后没有保存宽度');
  check(w <= 17, `拖宽最长一帧 ${w.toFixed(1)}ms`);
  side.querySelector('.resizer').dispatchEvent(new MouseEvent('dblclick', { bubbles: true })); await sleep(400);
  check(Math.abs(side.getBoundingClientRect().width - sw0) <= 1, '双击没有恢复默认宽度');

  // 逐步图连点：满帧，步数对
  const fig = document.querySelector('figure.kv'); fig.scrollIntoView({ block: 'start' }); await sleep(600);
  w = await frames(async () => { for (let i = 0; i < 4; i++) { fig.querySelector('.next-btn').click(); await sleep(80); } });
  check(w <= 17, `逐步图连点最长一帧 ${w.toFixed(1)}ms`);
  check(fig.querySelectorAll('.row.redo').length === 7, `第 4 步应有 7 行重算，实际 ${fig.querySelectorAll('.row.redo').length}`);

  // 计算器换模型：满帧；小数值按真实单位显示
  const calc = document.getElementById('kv-calc'); calc.scrollIntoView({ block: 'start' }); await sleep(600);
  w = await frames(async () => { for (const n of ['DeepSeek-V4.1-Flash', 'Kimi K3.1 Pro']) { await pickIn(calc, n); await sleep(120); } });
  check(w <= 17, `计算器换模型最长一帧 ${w.toFixed(1)}ms`);
  await frameCheck('计算器从“全部模型”选模型', () => pickIn(calc, 'DeepSeek-V4-Pro'), () => pickIn(calc, 'Kimi K3.1 Pro'));
  // V4.1-Flash 现在是常驻模型：直接点它，看小数值是否按真实单位显示
  await pickIn(calc, 'DeepSeek-V4.1-Flash'); await sleep(400);
  check([...calc.querySelectorAll('.legend li')].some((l) => /24\.0\s*KiB/.test(l.textContent)), 'V4.1-Flash 的压缩器缓冲应显示 24.0 KiB');

  // 正文折叠：可以展开、收起
  const d = document.querySelector('.prose details.aside'); d.scrollIntoView({ block: 'center' }); await sleep(300);
  d.querySelector('summary').click(); await sleep(300); check(d.open, '正文折叠没有展开');
  d.querySelector('summary').click(); await sleep(300); check(!d.open, '正文折叠没有收起');

  return { fail, retried };
}
