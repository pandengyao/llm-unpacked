// 全站动效的 JS 一侧：和 global.css 里的 --dur-* / --ease-* 同一套数值。
// 用 Web Animations API 做的动画都从这里取时长和曲线，并且都要尊重“减少动态效果”。
export const DUR = { 1: 120, 2: 200, 3: 320 } as const;
export const EASE = {
  out: 'cubic-bezier(0.22, 1, 0.36, 1)',
  move: 'cubic-bezier(0.4, 0, 0.2, 1)',
  in: 'cubic-bezier(0.4, 0, 1, 1)',
} as const;

export const reduced = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches;

// 动画途中读者打开了“减少动态效果”：正在播放的动画直接跳到终点（Svelte 的过渡和页面脚本的 WAAPI 都是 Web Animations）
if (typeof matchMedia !== 'undefined') {
  matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change', (e) => {
    if (e.matches) document.getAnimations().forEach((a) => { try { a.finish(); } catch { a.cancel(); } });
  });
}

// Svelte transition 用的参数：减少动态效果时只留 80ms 淡入淡出，不位移
export const t = (d: 1 | 2 | 3) => ({ duration: reduced() ? Math.min(80, DUR[d]) : DUR[d] });

// 曲线函数（给 Svelte 的 transition 和 tweened 用），和 CSS 的 cubic-bezier 一致
function bezier(x1: number, y1: number, x2: number, y2: number) {
  const cx = 3 * x1, bx = 3 * (x2 - x1) - cx, ax = 1 - cx - bx;
  const cy = 3 * y1, by = 3 * (y2 - y1) - cy, ay = 1 - cy - by;
  const sx = (t: number) => ((ax * t + bx) * t + cx) * t;
  const sy = (t: number) => ((ay * t + by) * t + cy) * t;
  const dx = (t: number) => (3 * ax * t + 2 * bx) * t + cx;
  return (x: number) => {
    if (x <= 0) return 0; if (x >= 1) return 1;
    let t = x;
    for (let i = 0; i < 6; i++) { const d = dx(t); if (Math.abs(d) < 1e-6) break; t -= (sx(t) - x) / d; }
    return sy(Math.min(1, Math.max(0, t)));
  };
}
export const easeOut = bezier(0.22, 1, 0.36, 1);
export const easeMove = bezier(0.4, 0, 0.2, 1);
export const easeIn = bezier(0.4, 0, 1, 1);

// 淡入：出现时用。y 是起点的竖直偏移（像素），减少动态效果时为 0
export function appear(_node: Element, { d = 2, y = 0 }: { d?: 1 | 2 | 3; y?: number } = {}) {
  const r = reduced();
  return { duration: r ? 80 : DUR[d], easing: r ? (x: number) => x : easeOut, css: (k: number) => `opacity: ${k}; ${y && !r ? `transform: translateY(${(1 - k) * y}px);` : ''}` };
}
// 展开、收起高度：给“揭晓解释”“详情区”这类在正文里插入的块，下面的内容平滑让位
export function reveal(node: HTMLElement, { d = 2 }: { d?: 1 | 2 | 3 } = {}) {
  const r = reduced();
  const h = node.offsetHeight;
  const cs = getComputedStyle(node);
  const mt = parseFloat(cs.marginTop), mb = parseFloat(cs.marginBottom);
  return {
    duration: r ? 80 : DUR[d], easing: r ? (x: number) => x : easeMove,
    css: (k: number) => r ? `opacity: ${k}` : `overflow: hidden; height: ${k * h}px; margin-top: ${k * mt}px; margin-bottom: ${k * mb}px; opacity: ${Math.min(1, k * 1.6)};`,
  };
}
