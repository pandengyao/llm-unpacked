<script lang="ts">
  import TokenBpe from '../TokenBpe.svelte';
  import { bytes, lesson, pieceTone } from './tutorial';

  const result = $derived($lesson.result);
  let scope = $state({ revision: -1, segment: -1 });
  const scoped = $derived(scope.revision===$lesson.revision ? scope.segment : -1);
  const offset = $derived(scoped < 0 ? 0 : bytes(result.sample.segments.slice(0,scoped).join('')));
  const sample = $derived(scoped < 0 ? result.sample : {
    text: result.sample.segments[scoped],
    segments: [result.sample.segments[scoped]],
    expected: result.tokens.filter(t => t.segment===scoped).map(t => t.id),
    specials: result.sample.specials?.[scoped] === undefined ? undefined : { 0: result.sample.specials[scoped] },
  });

  function selectToken(start: number) {
    lesson.update(state => ({ ...state, selected: state.result.tokens.findIndex(t => t.start===start+offset) }));
  }
</script>

{#if result.sample.segments.length > 1}
  <div class="segments" role="group" aria-label="选择要回放的预切分段">
    <button aria-pressed={scoped<0} onclick={() => scope={revision:$lesson.revision,segment:-1}}>整段</button>
    {#each result.sample.segments as segment,i}
      <button aria-pressed={scoped===i} onclick={() => scope={revision:$lesson.revision,segment:i}}>{segment.replaceAll(' ','␣').replaceAll('\n','↵').replaceAll('\t','⇥')}</button>
    {/each}
  </div>
{/if}
{#if sample.text}
  {#key $lesson.revision + ':' + scoped}
    <TokenBpe {sample} rules={result.rules} ids={result.ids} onToken={selectToken} finalTone={id => pieceTone(result.tokens,result.tokens.findIndex(t => t.id===id))} />
  {/key}
{:else}
  <p>输入一段文字即可查看合并过程。</p>
{/if}

<style>
  .segments { display:flex; gap:.35rem; overflow:auto; scrollbar-width:thin; overscroll-behavior-inline:contain; }
  button { flex:none; min-width:44px; min-height:44px; padding:.25rem .65rem; color:var(--ink);
    cursor:pointer; font:.84rem var(--font-ui); background:var(--surface); border:1px solid var(--rule); border-radius:var(--r-sm); }
  button[aria-pressed=true] { color:var(--brand); border-color:var(--brand); background:var(--brand-wash); }
</style>
