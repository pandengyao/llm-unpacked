// 界面文字里的 √d：宋体和部分无衬线字体里，√ 的横线盖不住后面的字母，看起来是断开的。
// 把“√x”换成带上横线的写法，任何字体下都连在一起。输出 HTML，用 set:html 渲染。
const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export function rich(s: string): string {
  return esc(s).replace(/√\s?([a-zA-Z0-9]+)/g, '<span class="sqrt"><span class="sqrt-sign">√</span><span class="sqrt-arg">$1</span></span>');
}
