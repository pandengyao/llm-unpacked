<script lang="ts">
  import { onMount } from 'svelte';
  const paths = [
    { label: 'a | b | c', edges: ['a','b','c'], weight: 0.12 * 0.10 * 0.08 },
    { label: 'ab | c', edges: ['ab','c'], weight: 0.05 * 0.08 },
    { label: 'a | bc', edges: ['a','bc'], weight: 0.12 * 0.28 },
    { label: 'abc', edges: ['abc'], weight: 0 },
  ];
  const edges = [
    ['a', 'M44 70H132', 88, 61],
    ['b', 'M160 70H248', 203, 61],
    ['c', 'M276 70H392', 335, 61],
    ['ab', 'M32 57V24H262V57', 147, 16],
    ['bc', 'M146 83V113H391Q405 113 405 83', 266, 106],
    ['abc', 'M32 83V139H421V91L415 78', 147, 132],
  ] as const;
  const fmt = (value: number) => value.toFixed(5).replace(/\.?0+$/, '');
  let whole = $state(0.02);
  let ready = $state(false);
  const scores = $derived(paths.map(path => path.label==='abc' ? whole : path.weight));
  const winner = $derived(scores.indexOf(Math.max(...scores)));
  onMount(() => { ready = true; });
</script>

<figure class="unigram" aria-label="调整整段概率，探索 Unigram 的最佳切分">
  <div class="readout">
    <label for="unigram-whole">整段 <code>abc</code> 的概率 <strong>{whole.toFixed(3)}</strong></label>
    <span class="winner" role="status">最佳切分 <code>{paths[winner].label}</code></span>
  </div>
  <input id="unigram-whole" type="range" min="0" max="0.08" step="0.001" bind:value={whole} disabled={!ready}
    aria-describedby="unigram-budget" />
  <small id="unigram-budget">从与本例无关的片段中拨出概率。其余候选片段的概率保持固定。</small>

  <svg class="lattice" viewBox="0 0 450 150" role="img" aria-label={'最佳路径 ' + paths[winner].label}>
    <defs>
      <marker id="piece-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" fill="var(--fig-soft)" /></marker>
      <marker id="best-piece-arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" fill="var(--fig-ink)" /></marker>
    </defs>
    {#each edges as [name, d, x, y]}
      <path class:best={paths[winner].edges.includes(name)} {d} /><text {x} {y}>{name}</text>
    {/each}
    {#each [32,146,262,405] as x, i}
      <g><circle cx={x} cy="70" r="12" /><text {x} y="75">{i}</text></g>
    {/each}
  </svg>

  <dl class="paths" aria-label="各路径当前分数">
    {#each paths as path, index}
      <div class:best={winner===index}>
        <dt><code>{path.label}</code></dt>
        <dd>{fmt(scores[index])}</dd>
      </div>
    {/each}
  </dl>
  <figcaption>每条箭头消耗一个片段。粗线连出的切分得分最高。</figcaption>
</figure>

<style>
  figure { margin: 1.25rem 0; padding: clamp(.75rem,2.5vw,1.35rem); border: 1px solid var(--rule); border-radius: var(--r-lg); background: var(--surface); color:var(--ink); font: .87rem/1.5 var(--font-ui); }
  .readout { display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:.3rem 1rem; }
  .readout strong, .winner code { font:650 .92rem var(--font-code); }
  .winner { color:var(--text); }
  input[type=range] { width:100%; margin:0; min-height:44px; accent-color:var(--brand); }
  small, figcaption { color: var(--soft); font-size: .83rem; }
  .lattice { display:block; width: min(100%,34rem); height:auto; margin:.7rem auto; }
  .lattice > path { fill:none; stroke:var(--fig-soft); stroke-width:1.1; marker-end:url(#piece-arrow); }
  .lattice > path.best { stroke:var(--fig-ink); stroke-width:1.9; marker-end:url(#best-piece-arrow); }
  .lattice text { fill:var(--ink); font:15px var(--font-code); text-anchor:middle; }
  .lattice circle { fill:var(--diagram-bg); stroke:var(--fig-line); }
  .paths { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:.35rem; margin:.6rem 0; }
  .paths > div { padding:.35rem .45rem; background:var(--diagram-bg); border-top:2px solid var(--line); }
  .paths > .best { border-top-color:var(--fig-ink); font-weight:650; }
  .paths dd { margin:0; font: .81rem var(--font-code); color:var(--text); }
  @media(max-width:36rem) { .paths { grid-template-columns:repeat(2,minmax(0,1fr)); } }
</style>
