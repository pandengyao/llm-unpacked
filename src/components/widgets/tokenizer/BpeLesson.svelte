<script lang="ts">
  import ReadyControls from './ReadyControls.svelte';
  import TokenBpe from '../TokenBpe.svelte';
  import { commonPhrases, longSentence, routesFor, sampleFor, selection, selectPhrase, tokenColor } from './examples';
  let { advanced = false }: { advanced?: boolean } = $props();
  let extra = $state('龘');
  const cases = commonPhrases.map(text => ({ text, tokens: routesFor(text)[3], bytes: new TextEncoder().encode(text).length }));
  const extent = Math.max(...cases.map(c => c.bytes));
  const text = $derived(advanced ? extra : $selection.text);
</script>

<ReadyControls>

{#if advanced}
  <div class="extra" role="group" aria-label="进阶分词样本">
    {#each ['龘','𠀀',longSentence] as name}
      <button type="button" aria-pressed={extra===name} onclick={() => extra=name}>{name===longSentence ? '完整例句' : name==='𠀀' ? 'U+20000' : name}</button>
    {/each}
  </div>
{:else}
  <div class="comparison" role="group" aria-label="比较常见短语，选择一个查看合并过程" style:--extent={extent}>
    <div class="labels"><span>原文</span><span>每块一个 token · 宽度按字数</span><span>段数</span></div>
    {#each cases as c}
      <button class="phrase" type="button" aria-pressed={text===c.text} aria-label={c.text+'，'+c.tokens.length+' 个 token，查看合并过程'} onclick={() => selectPhrase(c.text)}>
        <b>{c.text}</b><span class="axis">{#each c.tokens as token}
          <span class="token" style:grid-column={'span '+(token.end-token.start)} style:--tone={tokenColor(token.id)}>{token.text}</span>
        {/each}</span><strong>{c.tokens.length}</strong>
      </button>
    {/each}
  </div>
{/if}
{#key text}
  <TokenBpe sample={sampleFor(text)} id={advanced ? 'bpe-advanced' : 'bpe-studio'} onToken={advanced ? undefined : offset => selectPhrase(text,offset)} />
{/key}

</ReadyControls>

<style>
  .comparison { padding:.65rem clamp(.55rem,1.7vw,1.15rem); background:var(--surface); border:1px solid var(--rule); border-radius:var(--r-lg); font:.85rem/1.4 var(--font-ui); }
  .labels,.phrase { display:grid; grid-template-columns:minmax(4.7rem,.22fr) 1fr 3rem; align-items:center; gap:.55rem; text-align:left; }
  .labels { padding:.15rem .35rem .5rem; color:var(--soft); font-size:.74rem; }
  .labels span:last-child,.phrase strong { text-align:right; }
  .phrase { width:100%; padding:.3rem .35rem; border:1px solid transparent; border-radius:var(--r-sm); background:transparent; cursor:pointer; color:var(--ink); font:inherit; }
  .phrase[aria-pressed=true] { border-color:var(--brand-line); background:var(--brand-wash); }
  .phrase strong { font:600 1.1rem var(--font-code); }
  .axis { display:grid; grid-template-columns:repeat(var(--extent),minmax(0,1fr)); background:repeating-linear-gradient(to right,var(--line) 0 1px,transparent 1px 20%); }
  .token { padding:.28rem 0; margin-inline:1px; border-radius:4px; text-align:center; border:1px solid color-mix(in srgb,var(--tone) 55%,var(--surface)); background:color-mix(in srgb,var(--tone) 12%,var(--surface)); }
  .extra { display:flex; gap:.4rem; margin-block:.7rem; }
  .extra button { padding:.4rem .75rem; cursor:pointer; color:var(--ink); background:var(--surface); font:inherit; border:1px solid var(--rule); border-radius:var(--r-sm); }
  .extra [aria-pressed=true] { border-color:var(--brand); color:var(--brand); }
  @media(max-width:40rem) {
    .labels,.phrase { grid-template-columns:4.5rem 1fr 2.65rem; gap:.25rem; }
    .comparison { font-size:.8rem; } .labels { font-size:.68rem; }
  }
</style>
