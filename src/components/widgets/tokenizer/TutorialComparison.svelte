<script lang="ts">
  import { bytes, lesson, type Token } from './tutorial';
  import type { Span } from './encode';
  const result = $derived($lesson.result);
  const extent = $derived(bytes(result.sample.text));
  const boundaries = (tokens: Span[]) => new Set(tokens.flatMap(p => [p.start,p.end]));
  const qwenCuts = $derived(boundaries(result.tokens));
  const bertCuts = $derived(boundaries(result.wordpieces));
  function track(tokens: Span[], other: Set<number>) {
    const cuts = [...boundaries(tokens)].filter(pos => pos>0 && pos<extent && !other.has(pos));
    return { tokens, cuts };
  }
  const left = $derived(track(result.tokens, bertCuts));
  const right = $derived(track(result.wordpieces, qwenCuts));
</script>

{#snippet lane(name: string, row: {tokens:Span[];cuts:number[]})}
  <section>
    <header><b>{name}</b><small>{row.tokens.length} 个 token</small></header>
    <div class="axis" aria-label={name+'，切分结果'}>
      {#each row.tokens as span}
        <span class="tile" style:grid-column={(span.start+1)+' / '+(span.end+1)}
          style:--tone={'segment' in span ? 'var(--c-obj-'+((span as Token).segment%4+1)+')' : 'var(--fig-soft)'}>
          {span.text}
        </span>
      {/each}
      {#each row.cuts as offset}
        <i class="difference" aria-label={'独有边界，字节 '+offset} role="img" style:left={offset/extent*100+'%'}></i>
      {/each}
    </div>
  </section>
{/snippet}

<figure>
  {#if extent}
    <div class="pan" role="region" aria-label="对齐的分词对照，可横向滚动" tabindex="0">
      <div class="comparison" style:--extent={extent}>
        {@render lane('Qwen3 · BPE',left)}
        {@render lane('多语 BERT · WordPiece',right)}
      </div>
    </div>
    <figcaption><i></i>一侧独有的字节边界 <span>空白位置表示该分词器跳过了对应字节。</span></figcaption>
  {:else}<p>输入文字后查看两种切分。</p>{/if}
</figure>

<style>
  figure { margin:.75rem 0; background:var(--surface); border:1px solid var(--rule); border-radius:var(--r-lg); padding:.9rem; font:.85rem/1.45 var(--font-ui); }
  .pan { overflow:auto; scrollbar-width:thin; overscroll-behavior-inline:contain; padding:2px; }
  .comparison { display:grid; grid-template-columns:repeat(2,minmax(calc(var(--extent)*.94rem),1fr)); gap:.85rem; }
  header { display:flex; align-items:baseline; justify-content:space-between; gap:.35rem 1rem; flex-wrap:wrap; margin-bottom:.45rem; }
  small,figcaption { color:var(--soft); font-size:.74rem; }
  .axis { display:grid; grid-template-columns:repeat(var(--extent),minmax(0,1fr)); grid-template-rows:minmax(44px,auto); position:relative; border-block-end:1px solid var(--line); background:var(--diagram-bg); }
  .tile { grid-row:1; display:grid; place-items:center; word-break:break-all; min-width:0; padding-block:.2rem;
    font:.79rem/1.3 var(--font-code); border:1px solid color-mix(in srgb,var(--tone) 62%,var(--surface));
    border-radius:3px; background:color-mix(in srgb,var(--tone) 13%,var(--surface)); }
  .difference { position:absolute; top:-2px; bottom:-2px; border-left:2px solid var(--fig-ink); pointer-events:none; }
  figcaption { margin-top:.6rem; display:flex; flex-wrap:wrap; align-items:center; gap:.4rem; }
  figcaption i { border-left:2px solid var(--fig-ink); height:.8rem; }
  figcaption span { margin-inline-start:.3rem; }
  @media(max-width:48rem) {
    .comparison { grid-template-columns:minmax(calc(var(--extent)*1.12rem),1fr); }
  }
</style>
