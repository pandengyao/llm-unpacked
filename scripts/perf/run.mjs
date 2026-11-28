// 动效验收：在无头 Chrome 里打开页面，等 2.5 秒，执行一段测量脚本（返回 Promise），打印结果。
// 用法（先 npm run dev 或 npx astro preview）：
//   node scripts/perf/run.mjs http://localhost:4321/llm-unpacked/kv-cache/ scripts/perf/toggle2.js
//   REDUCE=1 node scripts/perf/run.mjs ...   # 模拟“减少动态效果”
// 只用 Node 自带的 WebSocket 和 fetch，不需要装依赖。Chrome 路径按 macOS 写，别的系统改 CH
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
const [url, file, w = '1440', h = '900'] = process.argv.slice(2);
const CH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = 9300 + Math.floor(Math.random() * 500);
const proc = spawn(CH, ['--headless=new', `--remote-debugging-port=${port}`, `--window-size=${w},${h}`, '--user-data-dir=' + (process.env.TMPDIR || '/tmp') + '/llmu-perf-' + port, 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ver;
for (let i = 0; i < 50; i++) { try { ver = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (ver.length) break; } catch {} await sleep(100); }
const target = ver.find((t) => t.type === 'page');
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let id = 0; const pending = new Map();
ws.addEventListener('message', (ev) => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
await send('Page.enable'); await send('Runtime.enable');
await send('Page.bringToFront'); await send('Emulation.setFocusEmulationEnabled', { enabled: true });
if (process.env.REDUCE) await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-reduced-motion", value: "reduce" }] });
await send("Page.navigate", { url });
await sleep(2500);
// 页面里抛出的异步错误也收集起来：任何一个都算失败
const thrown = [];
ws.addEventListener('message', (ev) => { const m = JSON.parse(ev.data); if (m.method === 'Runtime.exceptionThrown') thrown.push(m.params.exceptionDetails?.exception?.description ?? m.params.exceptionDetails?.text); });
// 真实的鼠标拖动（走浏览器的输入管线，不是脚本合成的事件）：页面里调用 window.__drag(x0, y, x1, steps)
await send('Runtime.addBinding', { name: '__dragReq' });
ws.addEventListener('message', async (ev) => {
  const m = JSON.parse(ev.data);
  if (m.method !== 'Runtime.bindingCalled' || m.params.name !== '__dragReq') return;
  const { x0, y, x1, steps } = JSON.parse(m.params.payload);
  const mouse = (type, x, buttons) => send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons, clickCount: 1 });
  await mouse('mousePressed', x0, 1);
  for (let i = 1; i <= steps; i++) { await mouse('mouseMoved', x0 + ((x1 - x0) * i) / steps, 1); await sleep(16); }
  await mouse('mouseReleased', x1, 0);
  await send('Runtime.evaluate', { expression: 'window.__dragDone && window.__dragDone()' });
});
await send('Runtime.evaluate', { expression: `window.__drag = (x0, y, x1, steps = 20) => new Promise((r) => { window.__dragDone = r; __dragReq(JSON.stringify({ x0, y, x1, steps })); })` });
const expr = readFileSync(file, 'utf8');
const res = await send('Runtime.evaluate', { expression: `(${expr})()`, awaitPromise: true, returnByValue: true });
const val = res.result?.exceptionDetails ? { error: res.result.exceptionDetails.exception?.description ?? res.result.exceptionDetails.text } : res.result?.result?.value;
console.log(JSON.stringify(val, null, 1));
if (thrown.length) console.log('页面错误：', thrown);
// 测量脚本可以返回 { fail: [...] } 列出没通过的断言
const failed = (val && val.error) || thrown.length || (val && Array.isArray(val.fail) && val.fail.length);
ws.close(); proc.kill();
process.exit(failed ? 1 : 0);
