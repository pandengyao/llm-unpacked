<script lang="ts">
  import { onMount } from 'svelte';
  import TokenBpe from '../TokenBpe.svelte';
  import { formatBytes, presetResult } from './tutorial';
  const caseData = presetResult('龘')!;
  const answer = caseData.tokens.map(token => formatBytes(token.hex)).join('｜');
  let ready = $state(false);
  onMount(() => { ready = true; });
  let picked = $state<number | null>(null);
</script>

<section aria-label="预测罕见字的切分">
  <p>先猜「龘」会占几格，再拆开它的 UTF-8 字节。</p>
  <div class="choices" role="group" aria-label="预测 token 数">
    {#each [1,2,3] as guess}
      <button disabled={!ready} aria-pressed={picked===guess} onclick={() => picked=guess}>{guess} 个</button>
    {/each}
  </div>
  {#if picked!==null}
    <p role="status">{picked===caseData.tokens.length ? '猜对了。' : '再看两块字节的边界。'} <code>{answer}</code>，共 {caseData.tokens.length} 个 token。</p>
    <TokenBpe sample={caseData.sample} rules={caseData.rules} ids={caseData.ids} id="rare-quiz-bpe" />
  {/if}
  <noscript><details><summary>查看答案</summary><p><code>{answer}</code>，共 {caseData.tokens.length} 个 token。</p></details></noscript>
</section>

<style>
  .choices { display:flex; gap:.4rem; }
  button { background:var(--surface); color:var(--ink); border:1px solid var(--rule); border-radius:var(--r-sm); font:inherit; cursor:pointer; min-width:44px; min-height:44px; padding-inline:.65rem; }
  button:disabled { opacity:.55; cursor:default; }
  button[aria-pressed=true] { border-color:var(--brand); color:var(--brand); background:var(--brand-wash); }
</style>
