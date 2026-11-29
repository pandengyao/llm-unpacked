// 由图的岛屿在完成 hydration 后注册复位。具体的初始状态仍由图自己管理。
export function experimentReset(figure: HTMLElement, reset: () => void) {
  const experiment = figure.closest('[data-experiment]');
  const button = experiment?.querySelector<HTMLButtonElement>('[data-experiment-reset]');
  const feedback = experiment?.querySelector<HTMLElement>('[data-experiment-feedback]');
  if (!button || !feedback) return;

  const label = button.textContent;
  const clearFeedback = () => {
    button.textContent = label;
    feedback.textContent = '';
  };
  let timer = 0;
  const restore = () => {
    reset();
    button.textContent = '已恢复';
    feedback.textContent = '已恢复默认设置。';
    window.clearTimeout(timer);
    timer = window.setTimeout(clearFeedback, 1800);
  };

  button.hidden = false;
  button.addEventListener('click', restore);
  return {
    destroy() {
      window.clearTimeout(timer);
      button.removeEventListener('click', restore);
      button.hidden = true;
      clearFeedback();
    },
  };
}
