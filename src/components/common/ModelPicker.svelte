<script lang="ts">
  // 模型选择器：首页结构图和 KV cache 计算器共用。
  // 外面常驻几个最热门、最新的模型（models.ts 的 featured，按数字排）和“全部模型”按钮；当前选中的模型不在常驻里时，
  // 也补在常驻那一行的最后，读者随时看得到现在选的是谁。
  // “全部模型”打开一个面板：按处理前文的方式分组，顶上有搜索框，键盘上下左右移动、Enter 选中、Esc 关上。
  // 模型再多，正文里也只占一行，结果不会被推到下面。
  // 状态变化：面板从按钮下方 4px 落下、淡入（dur-2）；关上更快（dur-1）；选中后面板关上，焦点回到按钮。
  import { models, archGroups, type Model } from '../../data/models';
  import { appear, t } from '../../lib/motion';
  import { fade } from 'svelte/transition';

  interface Props {
    value: string;                       // 当前选中的模型 id；'' 表示“通用结构”
    onpick: (id: string) => void;
    ids?: string[];                      // 只列这些模型（计算器只列有 KV 数据的）；默认全部
    general?: boolean;                   // 有没有“通用结构”这一项
    label?: string;                      // 左边的标题
  }
  let { value, onpick, ids, general = false, label = '换成一个真实模型' }: Props = $props();

  let pool = $derived(ids ? models.filter((m) => ids.includes(m.id)) : models);
  const nameOf = (m: Model) => m.short ?? m.name;
  let featured = $derived(pool.filter((m) => m.featured).sort((a, b) => (a.featured ?? 0) - (b.featured ?? 0)));
  let current = $derived(pool.find((m) => m.id === value));
  // 常驻一行：代表模型，再加上当前选中、但不是代表的那个
  let row = $derived(current && !current.featured ? [...featured, current] : featured);
  let compactCount = $derived(current && !featured.slice(0, 2).includes(current) ? 1 : 2);

  let open = $state(false);
  let q = $state('');
  let btn: HTMLButtonElement | undefined = $state();
  let panel: HTMLDivElement | undefined = $state();
  let input: HTMLInputElement | undefined = $state();
  let active = $state(-1);

  let hits = $derived.by(() => {
    const s = q.trim().toLowerCase();
    return s ? pool.filter((m) => (m.name + ' ' + (m.short ?? '') + ' ' + m.family).toLowerCase().includes(s)) : pool;
  });
  // 面板里每组按发布时间从新到旧排，最新的模型在最前面
  let groups = $derived(archGroups.map((g) => ({ ...g, items: hits.filter((m) => m.arch === g.id).sort((a, b) => b.released.localeCompare(a.released)) })).filter((g) => g.items.length));
  let flat = $derived(groups.flatMap((g) => g.items));

  const uid = $props.id();
  const listId = `${uid}-models`;
  const optionId = (id: string) => `${uid}-${id}`;

  // 浮层放在浏览器顶层，嵌在窄屏实验画布里也不会被裁切。
  let place = $state({ left: 0, edge: 0, height: 384, up: false });
  function measure() {
    if (!btn) return;
    const b = btn.getBoundingClientRect();
    const width = Math.min(34 * parseFloat(getComputedStyle(document.documentElement).fontSize), innerWidth * 0.88);
    const left = Math.max(12, Math.min(b.left, innerWidth - 12 - width));
    const bottom = innerHeight - b.bottom - 20;
    const top = b.top - 20;
    const targetHeight = Math.min(384, innerHeight * 0.72);
    const up = bottom < targetHeight && top > bottom;
    place = { left, edge: up ? innerHeight - b.top + 6 : b.bottom + 6, height: Math.max(110, Math.min(targetHeight, up ? top : bottom)), up };
  }
  function followTrigger() {
    if (!open || !btn) return;
    const { top, bottom } = btn.getBoundingClientRect();
    if (bottom <= 0 || top >= innerHeight) hide(false);
    else measure();
  }
  function show() {
    measure();
    open = true;
    q = '';
    queueMicrotask(() => {
      panel?.showPopover?.();
      input?.focus({ preventScroll: true });
    });
  }
  function hide(back = true) { open = false; if (back) queueMicrotask(() => btn?.focus()); }
  function choose(id: string) { onpick(id); hide(); }
  function radioKey(e: KeyboardEvent) {
    const step = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
    if (!step) return;
    const radios = [...(e.currentTarget as HTMLElement).querySelectorAll<HTMLButtonElement>('[role="radio"]')].filter((button) => button.getClientRects().length);
    const index = radios.indexOf(e.target as HTMLButtonElement);
    if (index < 0) return;
    e.preventDefault();
    const next = radios[(index + step + radios.length) % radios.length];
    next.click();
    next.focus();
  }
  $effect(() => { q; active = q ? 0 : Math.max(0, flat.findIndex((m) => m.id === value)); });

  // 面板里的键盘：上下在整个列表里走，左右在同一行里走；Enter 选中；Esc 关上
  function onKey(e: KeyboardEvent) {
    if (e.isComposing || e.keyCode === 229) return;
    if (e.key.toLowerCase() === 'k' && (e.metaKey || e.ctrlKey)) { hide(false); return; }
    if (e.key === 'Escape') { e.preventDefault(); hide(); return; }
    if (e.key === 'Enter' && flat[active]) { e.preventDefault(); choose(flat[active].id); return; }
    const step = e.key === 'ArrowDown' || e.key === 'ArrowRight' ? 1 : e.key === 'ArrowUp' || e.key === 'ArrowLeft' ? -1 : 0;
    if (step) { e.preventDefault(); active = Math.min(flat.length - 1, Math.max(0, active + step)); panel?.querySelector(`[data-i="${active}"]`)?.scrollIntoView({ block: 'nearest' }); }
    if (e.key === 'Tab') { e.preventDefault(); input?.focus(); }
  }
  // 点面板外面关上（不把焦点抢回按钮：读者可能是去点页面上别的东西）
  function outside(e: PointerEvent) {
    if (!open) return;
    const n = e.target as Node;
    if (panel?.contains(n) || btn?.contains(n)) return;
    hide(false);
  }
  const idx = (m: Model) => flat.indexOf(m);
</script>

<svelte:document onpointerdown={outside} />
<svelte:window onresize={followTrigger} onscroll={followTrigger} />

<div class="picker">
  <span class="p-title">{label}</span>
  <div class="row" role="radiogroup" aria-label="选择模型" onkeydown={radioKey}>
    {#if general}<button type="button" class="m-btn" role="radio" aria-checked={value === ''} tabindex={value === '' ? 0 : -1} onclick={() => onpick('')}>通用结构</button><span class="sep" aria-hidden="true"></span>{/if}
    {#each row as m, i (m.id)}
      <button type="button" class="m-btn" class:compact-hidden={i >= compactCount && value !== m.id} role="radio" aria-checked={value === m.id} tabindex={value === m.id || (!general && !current && m === row[0]) ? 0 : -1} title={m.name} onclick={() => onpick(m.id)} in:fade={t(2)}>{nameOf(m)}</button>
    {/each}
    <span class="more-wrap">
      <button type="button" class="m-btn more" bind:this={btn} aria-haspopup="dialog" aria-expanded={open} onclick={() => (open ? hide() : show())}>
        全部模型<span class="n">{pool.length}</span><span class="chev" class:up={open} aria-hidden="true"></span>
      </button>
      {#if open}
        <div class="panel" popover="manual" style="left: {place.left}px; {place.up ? 'bottom' : 'top'}: {place.edge}px; max-height: {place.height}px" bind:this={panel} role="dialog" aria-label="全部模型" tabindex="-1" onkeydown={onKey} in:appear={{ d: 2, y: place.up ? 4 : -4 }} out:fade={t(1)}>
          <div class="search">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></svg>
            <input bind:this={input} bind:value={q} placeholder="搜索模型或厂商" aria-label="搜索模型"
              role="combobox" aria-expanded="true" aria-controls={listId} aria-autocomplete="list" aria-activedescendant={flat[active] ? optionId(flat[active].id) : undefined} />
          </div>
          <div class="list" id={listId} role="listbox" aria-label="模型">
            {#each groups as g (g.id)}
              <div class="g">
                <p class="g-t">{g.title}</p>
                <div class="g-items">
                  {#each g.items as m (m.id)}
                    <button type="button" id={optionId(m.id)} role="option" tabindex="-1" data-i={idx(m)} class="opt" class:on={value === m.id} class:act={idx(m) === active}
                      aria-selected={value === m.id} onmouseenter={() => (active = idx(m))} onclick={() => choose(m.id)}>
                      {nameOf(m)}
                    </button>
                  {/each}
                </div>
              </div>
            {:else}
              <p class="empty">没有找到“{q}”。</p>
            {/each}
          </div>
        </div>
      {/if}
    </span>
  </div>
</div>

<style>
  /* 按钮和结构图里的方框同一种样子：小圆角、细线、12.5px */
  .picker { display: flex; align-items: center; flex-wrap: wrap; gap: 0.5rem 0.9rem; }
  .p-title { font-size: 0.8rem; font-weight: 650; color: var(--ink); white-space: nowrap; }
  .row { display: flex; align-items: center; flex-wrap: wrap; gap: 0.35rem; }
  .sep { width: 1px; height: 18px; margin: 0 0.3rem; background: var(--line); }
  .m-btn { font: inherit; font-size: 0.81rem; min-height: 32px; padding: 0 0.65rem; border: 1px solid var(--line); border-radius: var(--r-sm); background: var(--surface); color: var(--text); white-space: nowrap; cursor: pointer;
    transition: border-color var(--dur-1) var(--ease-out), background-color var(--dur-2) var(--ease-out), color var(--dur-2) var(--ease-out), transform var(--dur-1) var(--ease-out); }
  .m-btn:hover { border-color: var(--soft); color: var(--ink); }
  .m-btn:active { transform: scale(0.97); }
  .m-btn[aria-checked='true'] { background: var(--brand-wash); border-color: var(--brand); color: var(--brand); }
  .more { display: inline-flex; align-items: center; gap: 0.4rem; color: var(--ink); }
  .more[aria-expanded='true'] { border-color: var(--soft); background: var(--wash); }
  .n { font-size: 0.72rem; color: var(--soft); font-variant-numeric: tabular-nums; }
  .chev { width: 5px; height: 5px; margin-left: 0.1rem; border-right: 1.5px solid currentColor; border-bottom: 1.5px solid currentColor; transform: translateY(-1px) rotate(45deg); opacity: 0.7; transition: transform var(--dur-2) var(--ease-move); }
  .chev.up { transform: translateY(1px) rotate(-135deg); }

  .more-wrap { position: relative; }
  .panel { position: fixed; z-index: 30; inset: auto; margin: 0; padding: 0; width: min(34rem, 88vw); color: var(--text); display: flex; flex-direction: column;
    border: 1px solid var(--line); border-radius: var(--r-md); background: var(--surface); box-shadow: var(--shadow); overflow: hidden; outline: none; }
  .search { display: flex; align-items: center; gap: 0.5rem; padding: 0 0.8rem; height: 2.6rem; border-bottom: 1px solid var(--line); color: var(--soft); flex: none; }
  .search input { flex: 1; min-width: 0; border: none; outline: none; background: transparent; font: inherit; font-size: 0.88rem; color: var(--ink); }
  .list { overflow-y: auto; padding: 0.4rem 0.6rem 0.7rem; }
  .g + .g { margin-top: 0.35rem; }
  .g-t { margin: 0.45rem 0.2rem 0.3rem; font-size: 0.72rem; font-weight: 600; color: var(--soft); }
  .g-items { display: flex; flex-wrap: wrap; gap: 0.3rem; }
  .opt { font: inherit; font-size: 0.82rem; min-height: 32px; padding: 0 0.65rem; border: 1px solid transparent; border-radius: var(--r-sm); background: none; color: var(--text); cursor: pointer; white-space: nowrap;
    transition: background-color var(--dur-1) var(--ease-out), border-color var(--dur-1) var(--ease-out), color var(--dur-1) var(--ease-out); }
  .opt.act { background: var(--wash); color: var(--ink); }
  /* 当前选中：墨色边线，不加粗（加粗会让同一行的按钮移位） */
  .opt.on { border-color: var(--ink); color: var(--ink); }
  .empty { margin: 0.6rem 0.2rem; font-size: 0.85rem; color: var(--soft); }
  @media (max-width: 39rem) {
    .m-btn.compact-hidden { display: none; }
    .picker { align-items: start; }
    .p-title { width: 100%; }
    .row { display: grid; width: 100%; grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .sep { display: none; }
    .m-btn { width: 100%; min-height: 34px; white-space: normal; }
    .more { justify-content: center; }
  }
</style>
