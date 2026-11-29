// 在任意独立实验页运行。重播应保留读者选的参数，恢复默认才重置输入。
async () => {
  const frame = () => new Promise(requestAnimationFrame);
  const controls = document.querySelector('.lab-buttons');
  const [play, back, next, reset] = controls.querySelectorAll('button');
  const input = document.querySelector('.lab-params select');
  const initial = input.selectedIndex;
  const chosen = (initial + 1) % input.options.length;
  input.selectedIndex = chosen;
  input.dispatchEvent(new Event('change', { bubbles: true }));
  await frame();
  let steps = 0;
  while (!next.disabled && steps < 200) {
    next.click();
    await frame();
    steps++;
  }
  const fail = [];
  if (!next.disabled || play.textContent.trim() !== '重播') fail.push('末步没有提供重播');
  play.click();
  await frame();
  if (!back.disabled || play.textContent.trim() !== '暂停' || input.selectedIndex !== chosen) fail.push('重播没有保留参数并从起点播放');
  play.click();
  await frame();
  if (play.textContent.trim() !== '播放') fail.push('无法暂停');
  reset.click();
  await frame();
  if (!back.disabled || input.selectedIndex !== initial) fail.push('恢复默认没有还原输入与步骤');
  return { steps, fail };
}
