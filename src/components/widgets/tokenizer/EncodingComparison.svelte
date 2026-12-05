<script lang="ts">
  import { onMount } from 'svelte';
  import data from '../../../data/tokenizer-evolution.json';
  import { hexBytes, label } from './trace';

  type Example = keyof typeof data.examples;
  let { input, showBytes = false, interactive = false }:
    { input: Example; showBytes?: boolean; interactive?: boolean } = $props();
  const choices = ['世界', '人工智能', '🙂'] as const;
  let selected = $state<Example>();
  let ready = $state(false);
  const active = $derived(selected ?? input);
  const octets = $derived(hexBytes(active).toUpperCase().match(/../g)!);
  const rows = $derived(data.examples[active].map((items, row) => ({
    name: row === 0 ? 'GPT-2' : data.encodings[row],
    items: items.map(token => ({ ...token, text: label(token.hex), width: token.hex.length / 2 })),
  })));
  onMount(() => { ready = true; });
</script>

<figure class="encoding-comparison" aria-label={`「${active}」在三种真实编码中的切分`}>
  <div class="encoding-head">
    <div class="source"><strong>{active}</strong><span>{octets.length} 个 UTF-8 字节</span></div>
    {#if interactive}
      <div class="samples" role="group" aria-label="切换要比较的原文">
        {#each choices as item}
          <button type="button" disabled={!ready} aria-pressed={item===active} onclick={() => selected=item}>{item === '🙂' ? '🙂 表情' : item}</button>
        {/each}
      </div>
    {/if}
  </div>
  <div class="encoding-tracks" aria-live={interactive ? "polite" : undefined} style={`--bytes:${octets.length}`}>
    {#if showBytes}<div class="byte-row">
      <span class="encoding-name">原始字节</span>
      <span class="byte-axis">{#each octets as octet}<span>{octet}</span>{/each}</span>
    </div>{/if}
    {#each rows as {name, items}}<div class="encoding-row">
      <span class="encoding-name">{name}</span>
      <div class="lane" aria-label={name + ' 的 token'}>
        {#each items as token, index}<div class="region" role="group" aria-label={token.text + " · ID " + token.id} style={`--size:${token.width};--tone:var(--c-obj-${index % 4 + 1})`}>
          <span class="piece" aria-hidden="true">{token.text}</span>
          <span class="token-id" aria-hidden="true">{token.id}</span>
        </div>{/each}
      </div>
      <span class="encoding-count"><b>{items.length}</b><span> token</span></span>
    </div>{/each}
  </div>
  <figcaption>一块就是一个 token，宽度对应字节跨度。<span>十六进制表示无法单独解码的字节。</span></figcaption>
</figure>

<style>
  .encoding-comparison {
    margin: 0;
    padding: clamp(.75rem, 2.5vw, 1.6rem);
    border: 1px solid var(--rule);
    border-radius: var(--r-lg);
    background: var(--surface);
    color: var(--ink);
    font: .88rem/1.4 var(--font-ui);
  }
  .encoding-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: .4rem .8rem; margin-bottom: .9rem; }
  .source { display:flex; gap:.3rem .7rem; flex-wrap:wrap; align-items:baseline; }
  .samples { display:flex; flex-wrap:wrap; gap:.35rem; }
  .samples button {
    min-height:44px; padding:.22rem .65rem; border:1px solid var(--rule); border-radius:var(--r-sm);
    background:transparent; color:var(--ink); font:inherit; cursor:pointer;
  }
  .samples button[aria-pressed=true] { background:var(--brand-wash); border-color:var(--brand-line); color:var(--brand); }
  .samples button:hover:not(:disabled) { border-color:var(--brand); }
  .encoding-head strong { font: 650 clamp(1.35rem, 3.4vw, 2rem)/1.3 var(--font-display); }
  .encoding-head span, figcaption { color: var(--soft); font-size: .81rem; }
  .encoding-tracks { display: grid; gap: .5rem; }
  .encoding-row, .byte-row {
    display: grid;
    align-items: center;
    gap: .6rem;
    grid-template-columns: 7.5rem minmax(0, 1fr) 4rem;
  }
  .encoding-name { font: .83rem var(--font-code); overflow-wrap: anywhere; }
  .lane, .byte-axis { display: grid; grid-template-columns: repeat(var(--bytes), minmax(0,1fr)); }
  .byte-axis span { text-align: center; color: var(--soft); font: .77rem var(--font-code); }
  .region {
    display: grid;
    align-content: center;
    justify-items: center;
    grid-column: span var(--size);
    min-height: 3.1rem;
    margin-inline: 2px;
    padding: .25rem .15rem;
    background: color-mix(in srgb, var(--surface) 86%, var(--tone));
    border: 1px solid color-mix(in srgb, var(--fig-line) 68%, var(--tone));
    border-radius: var(--r-sm);
    overflow-wrap: anywhere;
    text-align: center;
    font-family: var(--font-code);
  }
  .piece { font-size: .85rem; font-weight: 650; }
  .token-id { color: var(--text); font-size: .74rem; }
  .encoding-count { display:inline-flex; justify-content:flex-end; align-items:baseline; gap:.22rem; white-space:nowrap; color:var(--soft); }
  .encoding-count b { font: 650 1.05rem var(--font-code); color: var(--ink); }
  .encoding-count span { font-size: .73rem; }
  figcaption { margin: .8rem 0 0; }
  figcaption span { display: inline-block; }
  @media (max-width: 44rem) {
    .encoding-tracks { gap: .75rem; }
    .encoding-row, .byte-row { grid-template-columns: 1fr auto; gap: .28rem .5rem; }
    .encoding-row .lane, .byte-axis { grid-column: 1 / -1; grid-row: 2; }
    .encoding-count { grid-column: 2; grid-row: 1; }
    .region { margin-inline:1px; padding-inline:0; }
    .token-id { font-size:.7rem; }
  }
</style>
