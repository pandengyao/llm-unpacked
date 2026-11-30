<script lang="ts">
  import { lesson } from './tutorial';
  import known from './embedding-rows.json';
  const rows = known.rows as Record<string,number[]>;
  const tokens = $derived($lesson.result.tokens);
  const n = $derived(tokens.length);
  const i = $derived(Math.max(0,$lesson.selected));
  const token = $derived(tokens[i]);
  const vector = $derived(token && rows[token.id]);
  let dim = $state(0);
  function select(index: number) {
    lesson.update(state => ({ ...state, selected:index }));
  }
</script>

{#if token}
  <figure aria-label="从 token 到 Embedding 与因果注意力">
    <div class="positions" role="group" aria-label="选择输入序列位置">
      {#each tokens as piece,j}
        <button class="position" aria-pressed={i===j} class:same={i!==j && piece.id===token.id} onclick={() => select(j)}>
          <small>位置 {j+1}</small><b>{piece.text}</b>
        </button>
      {/each}
    </div>
    <div class="path">
      <section>
        <h3>查 Embedding</h3>
        <p class="id"><b>{token.text}</b> → <code>E[{token.id}]</code></p>
        {#if vector}
          <div class="vector" role="group" aria-label="选择已采样的 Embedding 分量">
            {#each vector as value,j}
              <button aria-pressed={dim===j} aria-label={'分量 '+j+'，'+value} onclick={() => dim=j}>
                <span style:--size={Math.abs(value)/.08*49+'%'} style:--top={value<0 ? '50%' : (50-value/.08*49)+'%'}></span>
                <small>{j}</small>
              </button>
            {/each}
          </div>
          <small>前 8／1,024 维 · 第 {dim} 维 {vector[dim].toFixed(5)}</small>
        {:else}
          <small>按 ID 取一行，共 1,024 维。</small>
        {/if}
      </section>
      <section>
        <h3>排入序列</h3>
        <strong class="size">{n} × 1,024</strong>
        <small>当前 token 在第 {i+1} 个位置</small>
      </section>
      <section>
        <h3>因果遮罩</h3>
        <svg viewBox="0 0 100 100" role="img" aria-label={'位置 '+(i+1)+' 可查看位置 1 至 '+(i+1)}>
          {#if n<=20}
            {#each tokens as _,row}{#each tokens as _,col}
              <rect x={col*100/n} y={row*100/n} width={100/n} height={100/n} class:allowed={col<=row} class:highlight={row===i && col<=i} />
            {/each}{/each}
          {:else}
            <path d="M0 0 L100 100 H0 Z" class="allowed" />
            <rect width={(i+1)*100/n} height={100/n} y={i*100/n} class="highlight" />
          {/if}
        </svg>
        <small>允许 {n*(n+1)/2} 个位置对 · 含自身</small>
      </section>
    </div>
    <figcaption>Embeddings 来自 Qwen3-0.6B。因果遮罩示意允许访问的位置。<a href={'https://huggingface.co/Qwen/Qwen3-0.6B/tree/'+known.revision}>模型权重</a></figcaption>
  </figure>
{/if}

<style>
  figure { margin:.75rem 0 1.4rem; border:1px solid var(--rule); border-radius:var(--r-lg); background:var(--surface); font:.85rem/1.5 var(--font-ui); overflow:hidden; }
  .positions { display:flex; gap:.35rem; overflow:auto; padding:.75rem 1rem; overscroll-behavior-inline:contain; scrollbar-width:thin; }
  button { min-height:44px; min-width:44px; border:1px solid var(--rule); border-radius:var(--r-sm); padding:.2rem .55rem; font:inherit; color:var(--ink); background:var(--bg); cursor:pointer; }
  .position { flex:none; display:grid; }
  .position[aria-pressed=true] { background:var(--brand-wash); border-color:var(--brand); }
  .same { border-style:dashed; border-color:var(--brand); }
  .path { display:grid; grid-template-columns:1.65fr 1fr 1fr; gap:.85rem; background:var(--diagram-bg); border-top:1px solid var(--line); padding:.85rem 1rem; }
  .path section { min-width:0; }
  h3 { margin:0 0 .3rem; font:650 .9rem var(--font-ui); }
  .id { margin:.25rem 0; }
  .size { display:block; font:650 1.2rem var(--font-display); }
  small,figcaption { font-size:.74rem; color:var(--soft); }
  svg { display:block; width:4.15rem; height:4.15rem; background:var(--surface); }
  rect { fill:transparent; stroke:var(--rule); stroke-width:.65; }
  .allowed { fill:var(--fig-line); }
  rect.highlight { fill:var(--fig-soft); stroke:var(--fig-ink); }
  .vector { display:flex; gap:2px; overflow-x:auto; margin:.3rem 0; padding-block-end:.22rem; scrollbar-width:thin; }
  .vector button { position:relative; padding:0; min-width:44px; height:48px; flex:1;
    background:linear-gradient(transparent calc(50% - .5px),var(--fig-line) calc(50% - .5px) calc(50% + .5px),transparent calc(50% + .5px)); }
  .vector span { width:50%; position:absolute; left:25%; top:var(--top); height:var(--size); background:var(--fig-soft); }
  .vector [aria-pressed=true] span { background:var(--fig-ink); }
  .vector small { position:absolute; inset:auto 0 0; line-height:1; }
  figcaption { padding:.5rem 1rem; border-top:1px solid var(--line); }
  @media(max-width:45rem) {
    .path { grid-template-columns:1fr 1fr; }
    .path section:first-child { grid-column:1/-1; }
  }
</style>
