<script lang="ts">
  import { onMount } from 'svelte';
  import { corpus, example, frames } from './toy-bpe';

  let ready = $state(false);
  let step = $state(0);
  let direction = $state(0);
  const frame = $derived(frames[step]);
  const newest = $derived(frame.rule ? frame.rule.left + frame.rule.right : '');
  const last = frames.length - 1;

  onMount(() => { ready = true; });
  function move(delta: number) {
    if (step + delta < 0 || step + delta > last) return;
    direction = delta;
    step += delta;
  }
</script>

{#snippet lane(name: string, parts: string[], count?: number)}
  <div class="track-row">
    <span class="sample"><code>{name}</code>{#if count}<small> ×{count}</small>{/if}</span>
    <div class="track" role="group" aria-label={parts.join('、')}>
      {#each parts as part}
        <span class="cell" class:joined={part===newest} aria-hidden="true" style:grid-column={'span ' + part.length}>
          {part}
          {#if part === newest && direction > 0 && frame.rule}
            <i class="seam" style:left={(100 * frame.rule.left.length / part.length) + '%'}></i>
          {/if}
        </span>
      {/each}
    </div>
  </div>
{/snippet}

<figure class="toy-bpe" aria-label="BPE 小语料推演">
  <div class="toy-toolbar">
    <strong>已学 {step} / {last} 条规则</strong>
    <div class="controls" role="group" aria-label="调整可用的合并规则">
      <button type="button" onclick={() => move(-1)} aria-disabled={!ready || step===0} disabled={!ready}>上一步</button>
      <button type="button" class="advance" onclick={() => move(1)} aria-disabled={!ready || step===last} disabled={!ready}>下一步 <span aria-hidden="true">→</span></button>
    </div>
  </div>
  <div class="readout" aria-live="polite">
    <div class="line-label"><b>训练语料</b><span><strong>{frame.total}</strong> 个片段</span></div>
    {#key step}
      {#each corpus as {text, frequency}, index}
        {@render lane(text, frame.rows[index], frequency)}
      {/each}
      <div class="line-label second"><b>同一规则切新词</b><span><strong>{frame.encoding.length}</strong> 个片段</span></div>
      {@render lane(example, frame.encoding)}
    {/key}
    <p class="rule">
      {#if frame.rule}
        {direction < 0 ? '退回到' : '刚学到'} <code>{frame.rule.left} + {frame.rule.right} → {newest}</code>
        <span>合并 {frame.rule.count} 处</span>
      {:else}
        起点 <span>下一对 <code>{frames[1].rule?.left} + {frames[1].rule?.right}</code> · {frames[1].rule?.count} 次</span>
      {/if}
    </p>
  </div>
  <details class="all-steps" data-instant>
    <summary>查看四轮完整结果</summary>
    <ol>
      {#each frames.slice(1) as {rule, total, encoding}}
        <li><code>{rule?.left} + {rule?.right}</code> 合并 {rule?.count} 处，语料剩 {total} 块，<code>{example} → {encoding.join(' | ')}</code></li>
      {/each}
    </ol>
  </details>
</figure>

<style>
  .toy-bpe { margin: 1.25rem 0; padding: clamp(.75rem,2.5vw,1.6rem); border: 1px solid var(--rule); border-radius: var(--r-lg); background: var(--surface); color: var(--ink); font: .9rem/1.5 var(--font-ui); }
  .toy-toolbar, .line-label { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.4rem .8rem; }
  .toy-toolbar { border-bottom: 1px solid var(--line); padding-bottom:.65rem; }
  .controls { display:flex; flex-wrap:wrap; gap:.4rem; }
  button { border: 1px solid var(--rule); border-radius: var(--r-sm); padding: .3rem .65rem; min-height: 44px; color: var(--ink); background: transparent; font: inherit; cursor: pointer; }
  button.advance { color:var(--brand); background:var(--brand-wash); border-color:var(--brand-line); }
  button[aria-disabled=true] { color:var(--soft); background:transparent; border-color:var(--line); cursor:default; }
  button:not([aria-disabled=true]):hover { border-color:var(--ink); }
  .line-label { margin-block:.62rem .22rem; }
  .line-label span, .sample small { color:var(--soft); }
  .line-label strong { color:var(--ink); font-family:var(--font-code); }
  .line-label.second { border-top:1px solid var(--line); padding-top:.62rem; margin-top:.65rem; }
  .track-row { display:grid; grid-template-columns:minmax(4.6rem,1fr) minmax(0,4.5fr); gap:.5rem; align-items:center; margin:.2rem 0; }
  .track { display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:.18rem; }
  .cell { position:relative; display:grid; place-items:center; min-height:2rem; overflow:hidden; border:1px solid var(--fig-line); border-radius:var(--r-sm); background:var(--diagram-bg); font: .89rem var(--font-code); }
  .cell.joined { border-color:color-mix(in srgb,var(--c-obj-1) 56%,var(--fig-line)); background:color-mix(in srgb,var(--c-obj-1) 14%,var(--surface)); font-weight:650; }
  .seam { display:none; position:absolute; width:2px; inset-block:0; background:var(--fig-line); }
  .rule { display:flex; flex-wrap:wrap; align-items:baseline; gap:.18rem .65rem; margin:.7rem 0 0; }
  .rule span { color:var(--soft); }
  .all-steps { margin:.45rem 0 0; }
  .all-steps summary { display:flex; align-items:center; gap:.35rem; min-height:44px; cursor:pointer; color:var(--brand); }
  .all-steps ol { margin:0; padding-inline-start:1.5rem; }
  .all-steps li { margin:.25rem 0; }
  @media (prefers-reduced-motion: no-preference) {
    .seam { display:block; animation:join var(--dur-3) var(--ease-out) both; }
    @keyframes join { from { opacity:1; } to { opacity:0; } }
  }
</style>
