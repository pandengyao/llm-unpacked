// 分词页九张图的截图和检查：node scripts/perf/bpe-shots.mjs <url> <输出前缀> [宽=1280] [dark]
// 关掉动画（prefers-reduced-motion），每张图跳到几个关键步骤截图；最后报告舞台溢出和页面报错。
import { spawn } from 'node:child_process';
import { writeFileSync } from 'node:fs';
const [url, prefix, w = '1280', dark] = process.argv.slice(2);
const CH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const port = 9800 + Math.floor(Math.random() * 150);
const proc = spawn(CH, ['--headless=new', `--remote-debugging-port=${port}`, `--window-size=${w},1000`, '--hide-scrollbars', '--user-data-dir=' + (process.env.TMPDIR || '/tmp') + '/bpe-shot-' + port, 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let list;
for (let i = 0; i < 50; i++) { try { list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (list.length) break; } catch {} await sleep(100); }
const ws = new WebSocket(list.find((t) => t.type === 'page').webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r));
let id = 0; const pend = new Map(); const errs = [];
ws.addEventListener('message', (e) => { const m = JSON.parse(e.data);
  if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); }
  if (m.method === 'Runtime.exceptionThrown') errs.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') errs.push(m.params.args.map((a) => a.value ?? a.description).join(' '));
});
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
await send('Page.enable'); await send('Runtime.enable');
const media = [{ name: 'prefers-reduced-motion', value: 'reduce' }];
if (dark) media.push({ name: 'prefers-color-scheme', value: 'dark' });
await send('Emulation.setEmulatedMedia', { features: media });
await send('Page.navigate', { url }); await sleep(2500);
const ev = async (expr) => (await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
if (dark) await ev(`document.documentElement.dataset.theme='dark'`);
await ev(`(async()=>{for(let y=0;y<document.documentElement.scrollHeight;y+=600){scrollTo(0,y);await new Promise(r=>setTimeout(r,120));}await new Promise(r=>setTimeout(r,1500));})()`);
const fig = (s) => `document.querySelector('.bpe-${s}')`;
const jump = (s, k) => `(async()=>{const r=${fig(s)}.querySelector('.ctl input[type=range]');r.value=${k};r.dispatchEvent(new Event('input'));await new Promise(r=>setTimeout(r,300));})()`;
const click = (s, i) => `(async()=>{${fig(s)}.querySelectorAll('.ctl .seg button')[${i}].click();await new Promise(r=>setTimeout(r,300));})()`;
async function shot(s, tag) {
  const b = await ev(`(()=>{const r=${fig(s)}.getBoundingClientRect();return {x:r.left+scrollX,y:r.top+scrollY,w:r.width,h:r.height}})()`);
  const res = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip: { x: b.x - 8, y: b.y - 8, width: b.w + 16, height: b.h + 16, scale: 1 } });
  writeFileSync(`${prefix}-${s}-${tag}.png`, Buffer.from(res.result.data, 'base64'));
}
const plan = { s0: [2], sc: ['b0', 'b3'], s1: [5], s2: [6, 17], s3: [9], s4: [1, 6, 18], s5: [120, 420, 1000], s6: [1, 6], s7: ['x'] };
for (const [s, ks] of Object.entries(plan)) for (const k of ks) {
  if (typeof k === 'number') await ev(jump(s, k)); else if (k[0] === 'b') await ev(click(s, +k.slice(1)));
  await shot(s, k);
}
await ev(`(async()=>{const b=[...${fig('s3')}.querySelectorAll('.pick button')].find(x=>x.textContent.includes('苹果'));b.click();await new Promise(r=>setTimeout(r,300));})()`);
await ev(jump('s3', 20)); await shot('s3', 'zh20');
const over = await ev(`[...document.querySelectorAll('.bpe .stage')].map(s=>({f:s.closest('.bpe').className.split(' ').pop(),sw:s.scrollWidth,cw:s.clientWidth})).filter(x=>x.sw>x.cw+1)`);
const page = await ev(`({sw:document.documentElement.scrollWidth,cw:document.documentElement.clientWidth})`);
console.log('overflow', JSON.stringify(over), 'page', JSON.stringify(page));
console.log('errors', JSON.stringify(errs));
ws.close(); proc.kill();
