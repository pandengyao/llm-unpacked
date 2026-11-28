// 首页模型选择器：常驻按钮、“全部模型”面板的打开、搜索、键盘选择、关上后焦点和常驻行。返回 { fail: [...] }
async () => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const fail = []; const check = (ok, msg) => { if (!ok) fail.push(msg); };
  const frames = async (fn, wait = 400) => { const ts = []; let on = true; const loop = (t) => { ts.push(t); if (on) requestAnimationFrame(loop); }; requestAnimationFrame(loop); await sleep(80); const s0 = ts.length; await fn(); await sleep(wait); on = false; const d = ts.slice(s0).map((t, i) => t - ts[s0 + i - 1]); return Math.max(...d); };
  await sleep(1500);
  // 帧检查：超过 17ms 时同样的操作再量一次，两次都超才算失败（无头 Chrome 的合成器偶尔会多出一帧，和页面无关）
  const retried = [];
  const frameCheck = async (label, fn, undo) => {
    let w = await frames(fn);
    if (w > 17 && undo) { await undo(); await sleep(300); retried.push(`${label} ${w.toFixed(1)}ms`); w = await frames(fn); }
    check(w <= 17, `${label}最长一帧 ${w.toFixed(1)}ms`);
  };
  const root = document.querySelector('.diagram .picker');
  const more = root.querySelector('.more');
  const h0 = document.querySelector('.diagram').getBoundingClientRect().height;
  await frameCheck('打开面板', async () => more.click(), async () => { root.querySelector('.panel')?.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })); });
  const panel = root.querySelector('.panel');
  check(!!panel, '面板没有打开');
  check(document.activeElement === panel?.querySelector('input'), '打开后焦点不在搜索框');
  check(Math.abs(document.querySelector('.diagram').getBoundingClientRect().height - h0) < 1, '打开面板把结构图撑高了');
  const input = panel.querySelector('input');
  input.value = 'mistral'; input.dispatchEvent(new Event('input', { bubbles: true })); await sleep(60);
  const opts = [...panel.querySelectorAll('.opt')].map((o) => o.textContent.trim());
  check(opts.length === 1 && opts[0] === 'Mistral Large 4', `搜索 mistral 结果是 ${opts.join(',')}`);
  input.value = ''; input.dispatchEvent(new Event('input', { bubbles: true })); await sleep(60);
  const key = (k) => panel.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }));
  key('ArrowDown'); key('ArrowDown'); await sleep(30);
  const act = panel.querySelector('.opt.act')?.textContent.trim();
  key('Enter'); await sleep(350);
  check(!root.querySelector('.panel'), 'Enter 以后面板没有关上');
  check(document.activeElement === more, '关上以后焦点没回到“全部模型”');
  const sel = root.querySelector('.m-btn[aria-checked="true"]')?.textContent.trim();
  check(sel === act, `选中的是 ${sel}，键盘停在 ${act}`);
  // 选一个不在常驻里的：它补在常驻一行最后
  more.click(); await sleep(250);
  [...root.querySelectorAll('.opt')].find((o) => o.textContent.trim() === 'Hy4').click(); await sleep(350);
  const rowNames = [...root.querySelectorAll('.row > .m-btn')].map((b) => b.textContent.trim());
  check(rowNames.includes('Hy4'), '选了 Hy4 以后常驻一行里看不到它');
  check(document.querySelector('.diagram .detail') !== null, '选了模型以后结构图下面没有出现层条');
  // Esc 关上
  more.click(); await sleep(250); panel && root.querySelector('.panel').dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })); await sleep(250);
  check(!root.querySelector('.panel'), 'Esc 没有关上面板');
  // 点外面关上
  more.click(); await sleep(250); document.body.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true })); await sleep(250);
  check(!root.querySelector('.panel'), '点面板外面没有关上');
  return { fail, retried, act, rowNames };
}
