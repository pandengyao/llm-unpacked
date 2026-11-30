<script lang="ts">
  import { bytes, lesson, presetResult, showResult } from './tutorial';
  import { contextPairs } from './examples';
  let group = $state(0);
  const pair = $derived(contextPairs[group]);
  const examples = $derived(pair.texts.map(input => presetResult(input)!));
  const extent = $derived(Math.max(...examples.map(example => bytes(example.input))));
  function choose(index: number) {
    const example = examples[index];
    const anchor = bytes(example.input) - bytes(pair.focus);
    showResult(example, example.tokens.findIndex(t => t.start <= anchor && anchor < t.end));
  }
</script>

<figure aria-label="比较同一组字在不同上下文中的边界">
  <div class="switch" role="group" aria-label="选择要追踪的字">
    {#each contextPairs as entry,j}
      <button aria-pressed={j===group} onclick={() => group=j}>追踪「{entry.focus}」</button>
    {/each}
  </div>
  <div class="rows" style:--extent={extent}>
    {#each examples as example,j}
      <button class="row" aria-label={'用'+example.input+'分词并查表'} aria-pressed={$lesson.result.input===example.input} onclick={() => choose(j)}>
        <span class="track">
          {#each example.tokens as t}
            <span class="piece" class:watched={t.end > bytes(example.input)-bytes(pair.focus)}
              style:grid-column={(extent-bytes(example.input)+t.start+1)+' / '+(extent-bytes(example.input)+t.end+1)}>
              <b>{t.text}</b><code>{t.id}</code>
            </span>
          {/each}
        </span>
        <span class="count">{example.tokens.length} token</span>
      </button>
    {/each}
  </div>
  <figcaption>右端对齐「{pair.focus}」。点一行，在下方查它的 Embedding。</figcaption>
</figure>

<style>
  figure { margin:1rem 0 1.5rem; font:.87rem/1.5 var(--font-ui); }
  .switch { display:flex; gap:.2rem; margin-bottom:.55rem; }
  button { cursor:pointer; color:var(--ink); font:inherit; min-height:44px; }
  .switch button { background:transparent; border:0; padding:0 .75rem; border-bottom:2px solid transparent; }
  .switch [aria-pressed=true] { color:var(--brand); border-bottom-color:var(--brand); }
  .rows { border-block:1px solid var(--line); }
  .row { display:grid; grid-template-columns:minmax(0,1fr) 4.6rem; align-items:center; width:100%; gap:1rem; padding:.45rem .5rem;
    background:none; border:0; border-inline-start:2px solid transparent; }
  .row + .row { border-top:1px solid var(--line); }
  .row[aria-pressed=true] { background:var(--brand-wash); border-inline-start-color:var(--brand); }
  .track { display:grid; grid-template-columns:repeat(var(--extent),minmax(0,1fr)); }
  .piece { display:grid; align-content:center; min-width:0; margin-inline:2px; padding:.32rem .1rem; background:var(--surface); border:1px solid var(--line); border-radius:var(--r-sm); }
  .watched { border-color:var(--fig-soft); }
  .piece b { font:560 1.1rem/1.4 var(--font-ui); }
  code,.count { font:.77rem/1.4 var(--font-code); color:var(--soft); background:none; padding:0; }
  figcaption { margin-top:.45rem; color:var(--soft); font-size:.79rem; }
  @media(max-width:32rem) { .row { gap:.3rem; grid-template-columns:minmax(0,1fr) 3.6rem; padding-inline:.15rem; } }
</style>
