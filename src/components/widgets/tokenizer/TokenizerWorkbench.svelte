<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { bytes, formatBytes, lesson, presets, presetResult, type Result } from './tutorial';

  let text = $state($lesson.result.input);
  let ready = $state(false);
  let composing = false;
  let revision = 0;
  let worker: Worker | undefined;
  let status = $state('');
  let pending = $state(false);
  let detail: HTMLDetailsElement;
  let ruler: HTMLDivElement;
  const octets = $derived(Array.from(encoder.encode(result.sample.text), b => b.toString(16).toUpperCase().padStart(2, '0')));
  let result = $derived($lesson.result);
  let token = $derived(result.tokens[$lesson.selected]);
  const encoder = new TextEncoder();
  const graphemes = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter('zh', { granularity: 'grapheme' }) : null;
  let units = $derived.by(() => {
    let start = 0;
    const text = result.sample.text;
    const segments = graphemes ? Array.from(graphemes.segment(text), item => item.segment) : Array.from(text);
    return segments.map(char => {
      const end = start + encoder.encode(char).length;
      const unit = { text: char, start, end };
      start = end;
      return unit;
    });
  });

  onMount(() => {
    ready = true;
    return () => worker?.terminate();
  });

  function apply(next: Result) {
    pending = false;
    status = `${next.tokens.length} 个 token`;
    lesson.set({ result: next, selected: -1, revision });
    if (detail) detail.open = false;
  }
  function inputChanged() {
    revision++;
    pending = false;
    status = '编辑中 · 下方为上次结果';
  }
  function run(input: string) {
    revision++;
    text = input;
    if (bytes(input) > 128) {
      pending = false;
      status = '请输入 128 个 UTF-8 字节以内的文本。下方为上次结果。';
      return;
    }
    const preset = presetResult(input);
    if (preset) { apply(preset); return; }

    pending = true;
    status = '正在分词 · 下方为上次结果';
    try {
      if (!worker) {
        worker = new Worker(new URL('./tokenizer.worker.ts', import.meta.url), { type: 'module' });
        worker.onmessage = ({data}) => {
          if (data.revision !== revision) return;
          if (data.result) apply(data.result);
          else failed();
        };
        worker.onerror = failed;
      }
      worker.postMessage({ input, revision });
    } catch { failed(); }
  }
  function failed() {
    worker?.terminate();
    worker = undefined;
    if (pending) status = '加载失败。可重试分词，或直接点选预设。';
    pending = false;
  }
  async function pick(index: number) {
    lesson.update(old => ({ ...old, selected: index }));
    detail.open = true;
    await tick();
    const first = ruler?.querySelector<HTMLElement>('.byte.active');
    if (first) ruler.scrollLeft = first.offsetLeft;
  }

  function display(char: string) {
    return char === ' ' ? '␣' : char === '\n' ? '↵\n' : char === '\t' ? '⇥' : char;
  }
</script>

<section id="tokenizer-workbench" aria-labelledby="workbench-title">
  <h2 id="workbench-title">试着切一段文字</h2>
  <p class="intro">改几个字，或点一个片段看它占了哪些字节。</p>
  <form onsubmit={event => { event.preventDefault(); if (!composing) run(text); }}>
    <label for="tokenizer-input">输入文本</label>
    <div class="input-row">
      <input id="tokenizer-input" type="text" bind:value={text} spellcheck="false" autocomplete="off"
        disabled={!ready} oninput={inputChanged} oncompositionstart={() => composing=true}
        oncompositionend={() => composing=false} onkeydown={event => {
          if (event.key === 'Enter' && (event.isComposing || composing)) event.preventDefault();
        }} />
      <button class="submit" type="submit" disabled={!ready}>分词</button>
    </div>
  </form>
  <div class="presets" role="group" aria-label="试用预设">
    {#each presets as preset}
      <button type="button" aria-pressed={result.input===preset.input} aria-label={preset.label+' · '+preset.input}
        disabled={!ready} onclick={() => run(preset.input)}>{preset.label}</button>
    {/each}
  </div>
  <div class="readout">
    <div class="result-heading">
      <span>Qwen3 · <b>{result.tokens.length}</b> 个 token</span>
      <small role="status">{status}</small>
    </div>
    <div class="original" aria-label="分词结果对应的原文">
      {#each units as unit}<span class:active={token && unit.start < token.end && unit.end > token.start}>{display(unit.text)}</span>{/each}
    </div>
    {#if result.input!==result.sample.text}<small class="normalized">字节范围以 NFC 规范化后的文本为准。</small>{/if}
    <div class="token-result" role="group" aria-label="选择 token 查看字节">
      {#each result.tokens as part,i}
        {@const boundary = i>0 && part.segment!==result.tokens[i-1].segment}
        <button type="button" aria-pressed={i===$lesson.selected} disabled={!ready} onclick={() => pick(i)}
          class:cut={boundary} aria-label={(boundary ? '预切分边界后，' : '')+part.text+'，ID '+part.id}
          style:--tone={'var(--c-obj-'+(part.segment%4+1)+')'}>
          <b>{part.text}</b><code>{part.id}</code>
        </button>
      {/each}
    </div>
    {#if result.tokens.length===0}<p class="intro">输入为空。</p>{/if}
    {#if result.sample.segments.length > 1}<small class="legend">虚线为正则预切分边界 · ␣ 表示空格</small>{/if}
    {#if result.input==='Hello, 世界! 👋'}
      <button class="related" type="button" disabled={!ready} onclick={() => run('👋')}>单独切一下 👋</button>
    {/if}
    <details class="inspect" bind:this={detail} data-instant>
      <summary>Token 字节详情</summary>
      {#if token}
        <dl>
          <div><dt>Token ID</dt><dd>{token.id}</dd></div>
          <div><dt>UTF-8 字节范围</dt><dd>[{token.start}, {token.end})</dd></div>
          <div><dt>UTF-8 字节</dt><dd>{formatBytes(token.hex)}</dd></div>
        </dl>
        <div class="byte-ruler" bind:this={ruler} role="region" aria-label="原文 UTF-8 字节轴" tabindex="0">
          {#each octets as octet, i}
            <span class="byte" class:active={i>=token.start && i<token.end}>{octet}</span>
          {/each}
        </div>
      {:else}<p class="intro">点一个片段查看它的字节。</p>{/if}
    </details>
  </div>
  <noscript>
    <p>下表保留了每个示例的真实分词结果。</p>
    <dl>
      {#each presets as preset}
        <div><dt>{preset.input}</dt><dd>{presetResult(preset.input)?.tokens.map(t => t.text).join(' ｜ ')}</dd></div>
      {/each}
    </dl>
  </noscript>
</section>

<style>
  section { border:1px solid var(--rule); border-radius:var(--r-lg); background:var(--surface); color:var(--ink);
    margin:0 0 1.1rem; padding:clamp(.8rem,2.4vw,1.3rem); font:.88rem/1.5 var(--font-ui); min-width:0; }
  h2 { margin:0; font:650 1.25rem/1.3 var(--font-display); }
  .intro { margin:.2rem 0 .55rem; color:var(--soft); font-size:.85rem; }
  label { display:block; margin-bottom:.24rem; font-weight:650; font-size:.79rem; }
  .input-row { display:flex; gap:.4rem; }
  input,button,summary { min-height:44px; font:inherit; }
  input,button { color:var(--ink); border:1px solid var(--rule); border-radius:var(--r-sm); background:var(--bg); }
  input { min-width:0; flex:1; padding:.4rem .65rem; font-size:1rem; }
  button { min-width:44px; cursor:pointer; padding:.35rem .62rem; }
  button:disabled { cursor:default; }
  .submit { color:var(--surface); background:var(--brand); border-color:var(--brand); padding-inline:.95rem; font-weight:650; }
  .presets { display:flex; gap:.35rem; overflow-x:auto; overscroll-behavior-inline:contain; scrollbar-width:thin; padding:.55rem 2px .45rem; }
  .presets button { flex:none; font-size:.81rem; background:var(--surface); }
  button[aria-pressed=true] { border-color:var(--brand); background:var(--brand-wash); }
  .readout { border-top:1px solid var(--line); margin-top:.25rem; padding-top:.55rem; }
  .result-heading { display:flex; align-items:center; gap:.35rem .8rem; flex-wrap:wrap; font-weight:600; }
  .result-heading b { font-family:var(--font-code); }
  small { color:var(--soft); font-size:.75rem; font-weight:400; }
  .original { white-space:pre-wrap; overflow-wrap:anywhere; color:var(--text); font:.88rem/1.75 var(--font-ui); }
  .original .active { text-decoration:underline 2px var(--fig-ink); text-underline-offset:.18em; }
  .token-result { display:flex; align-items:stretch; flex-wrap:wrap; gap:.32rem; margin:.35rem 0; }
  .token-result button { display:grid; place-items:center; align-content:center; gap:1px; min-width:3rem; max-width:100%;
    background:color-mix(in srgb,var(--tone) 12%,var(--surface)); border-color:color-mix(in srgb,var(--tone) 65%,var(--surface)); }
  .token-result b { white-space:pre-wrap; overflow-wrap:anywhere; line-height:1.2; }
  .token-result code { font:.7rem var(--font-code); color:var(--soft); }
  .token-result button[aria-pressed=true] { border-color:var(--fig-ink); box-shadow:inset 0 0 0 1px var(--fig-ink); }
  .token-result .cut { position:relative; margin-inline-start:.3rem; }
  .cut::before { content:''; position:absolute; inset-block:0; left:-.35rem; border-left:2px dashed var(--fig-soft); }
  .legend { display:block; }
  .related { margin-top:.4rem; }
  .inspect { margin-top:.25rem; }
  .byte-ruler { position:relative; display:flex; gap:.15rem; overflow-x:auto; overscroll-behavior-inline:contain; scrollbar-width:thin; padding:2px; }
  .byte { border:1px solid var(--line); border-radius:3px; padding:.22rem .3rem; font:.74rem var(--font-code); color:var(--soft); }
  .byte.active { border-color:var(--fig-ink); color:var(--ink); font-weight:700; }
  summary { display:list-item; line-height:44px; width:fit-content; color:var(--brand); cursor:pointer; }
  dl { display:flex; gap:.45rem 1.25rem; flex-wrap:wrap; margin:0 0 .3rem; }
  dt { color:var(--soft); font-size:.74rem; }
  dd { margin:0; font:.85rem var(--font-code); overflow-wrap:anywhere; }
  dl > div { max-width:100%; }
</style>
