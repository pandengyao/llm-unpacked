<script lang="ts">
  import { lesson, pieceTone } from './tutorial';
  import known from './embedding-rows.json';
  const rows = known.rows as Record<string, number[]>;
  const tokens = $derived($lesson.result.tokens);
  const n = $derived(tokens.length);
  const i = $derived(Math.max(0, $lesson.selected));
  const token = $derived(tokens[i]);
  const vector = $derived(token && rows[token.id]);
  const addresses = $derived([...new Set(tokens.map(t => t.id))].sort((a,b) => a-b));
  let dim = $state(0);
  let table: HTMLDivElement;
  $effect(() => {
    if (!token || !table) return;
    const row = table.querySelector<HTMLElement>('[data-row="'+token.id+'"]');
    if (row && (row.offsetTop < table.scrollTop || row.offsetTop + row.offsetHeight > table.scrollTop + table.clientHeight))
      table.scrollTop = row.offsetTop - (table.clientHeight - row.offsetHeight)/2;
  });
  function select(index: number) {
    lesson.update(state => ({ ...state, selected:index }));
  }
</script>

{#if token}
  <figure aria-label="从 token 到 Embedding 与因果注意力" style:--tone={pieceTone(tokens,i)}>
    <div class="positions" role="group" aria-label="选择输入序列位置">
      {#each tokens as piece,j}
        <button class="position" aria-pressed={i===j} class:same={i!==j && piece.id===token.id} onclick={() => select(j)}
          style:--color={pieceTone(tokens,j)}>
          <small>位置 {j+1}</small><b>{piece.text}</b>
        </button>
      {/each}
    </div>
    <div class="lookup">
      <section>
        <h3>Embedding 表</h3>
        <small>仅列本次用到的行</small>
        <div class="matrix" bind:this={table} role="region" tabindex="0" aria-label="本次输入查询的词表行，按 ID 排序">
          {#each addresses as id}
            <div class:chosen={token.id===id} data-row={id}>
              <code>{id}</code><span>{tokens.find(t => t.id===id)?.text}</span>
            </div>
          {/each}
        </div>
      </section>
      <section class="sample">
        <h3 class="id"><b>{token.text}</b><span> → </span><code>E[{token.id}]</code></h3>
        {#if vector}
          <small>权重采样 · 前 8／1,024 维</small>
          <div class="vector" role="group" aria-label="选择已采样的 Embedding 分量">
            {#each vector as value,j}
              <button aria-pressed={dim===j} aria-label={'分量 '+j+'，'+value} onclick={() => dim=j}>
                <i class="plot"><span style:--size={Math.abs(value)/.08*50+'%'} style:--top={value<0 ? '50%' : (50-value/.08*50)+'%'}></span></i><small>{j}</small>
              </button>
            {/each}
          </div>
          <output>E[{token.id}, {dim}] <b>{vector[dim].toFixed(5)}</b></output>
        {:else}
          <div class="unsampled"><code>E[{token.id}, :]</code><small>1,024 维 · 本页未采样此行权重</small></div>
        {/if}
      </section>
    </div>
    <div class="sequence">
      <div><h3>排入序列</h3><strong>{n} × 1,024</strong><small>当前向量写入第 {i+1} 个位置</small></div>
      <div class="mask">
        <svg viewBox="0 0 100 100" role="img" aria-label={'位置 '+(i+1)+' 可查看位置 1 至 '+(i+1)}>
          {#if n<=20}
            {#each tokens as _,row}{#each tokens as _,col}
              <rect x={col*100/n} y={row*100/n} width={100/n} height={100/n} class:allowed={col<=row} class:highlight={row===i && col<=i} />
            {/each}{/each}
          {:else}
            {#each tokens as _,row}
              <rect class="allowed dense-row" width={(row+1)*100/n} height={100/n} y={row*100/n} />
            {/each}
            <rect width={(i+1)*100/n} height={100/n} y={i*100/n} class="highlight" />
          {/if}
        </svg>
        <div><h3>因果遮罩</h3><b>第 {i+1} 行可见 1–{i+1}</b><small>共 {n*(n+1)/2} 个允许的位置对</small></div>
      </div>
    </div>
    <figcaption>向量取自 Qwen3-0.6B 输入权重。遮罩表示各位置可访问的范围。<a href={'https://huggingface.co/Qwen/Qwen3-0.6B/tree/'+known.revision}>模型权重 ↗</a></figcaption>
  </figure>
{:else}<p>输入文字后可查看向量与序列位置。</p>{/if}

<style>
  figure { margin:1rem 0 1.5rem; border-block:1px solid var(--rule); font:.88rem/1.5 var(--font-ui); }
  .positions { display:flex; gap:.4rem; overflow:auto; padding:.85rem 2px; overscroll-behavior-inline:contain; scrollbar-width:thin; }
  button { min-height:44px; min-width:44px; cursor:pointer; color:var(--ink); font:inherit; }
  .position { display:grid; flex:none; padding:.35rem .75rem; border-radius:var(--r-sm); border:1px solid var(--line); background:var(--surface); }
  .position[aria-pressed=true] { border-color:var(--fig-ink); background:color-mix(in srgb,var(--color) 13%,var(--surface)); }
  .same { border-style:dashed; border-color:var(--fig-soft); }
  .lookup,.sequence { display:grid; grid-template-columns:minmax(10rem,.8fr) minmax(0,1.6fr); gap:clamp(1rem,3vw,2.25rem); }
  .lookup { padding:var(--tk-pad); border-radius:var(--r-md); background:var(--diagram-bg); border:1px solid var(--line); }
  h3,.sample h3 { font:600 1rem/1.4 var(--font-ui); margin:0; overflow-wrap:anywhere; }
  small,figcaption { color:var(--soft); font:.77rem/1.5 var(--font-ui); }
  .matrix { position:relative; max-height:9.6rem; overflow:auto; scrollbar-width:thin; margin-top:.65rem; border-inline:2px solid var(--fig-line); padding-inline:3px; }
  .matrix div { display:flex; align-items:baseline; justify-content:space-between; gap:.3rem; padding:.28rem .4rem; border-bottom:1px solid var(--line); color:var(--soft); font-size:.8rem; overflow-wrap:anywhere; }
  .matrix .chosen { color:var(--ink); background:color-mix(in srgb,var(--tone) 18%,var(--surface)); box-shadow:inset 2px 0 var(--fig-ink); }
  code,.id code { font:.85rem/1.4 var(--font-code); color:inherit; background:none; padding:0; }
  .id span { color:var(--fig-soft); }
  .sample { min-width:0; container-type:inline-size; }
  .vector { display:grid; grid-template-columns:repeat(8,minmax(0,1fr)); margin:.65rem 0 .4rem; }
  .vector button { position:relative; min-width:0; padding:0; border:0; border-radius:2px; background:transparent; }
  .plot { display:block; height:3.1rem; position:relative;
    background:linear-gradient(transparent calc(50% - .5px),var(--fig-soft) calc(50% - .5px) calc(50% + .5px),transparent calc(50% + .5px)); }
  .plot span { position:absolute; inset-inline:24%; top:var(--top); height:var(--size); background:var(--fig-soft); }
  .vector small { display:block; text-align:center; font:.69rem/1rem var(--font-code); }
  .vector button[aria-pressed=true] { outline:1px solid var(--fig-line); outline-offset:-1px; }
  .vector button[aria-pressed=true] span { background:var(--fig-ink); }
  @container(max-width:352px) { .vector { grid-template-columns:repeat(4,minmax(0,1fr)); row-gap:.3rem; } }
  output { font:.78rem var(--font-code); }
  .unsampled { min-height:6rem; display:grid; align-content:center; gap:.4rem; }
  .sequence { padding:1.1rem var(--tk-pad); align-items:center; }
  .sequence strong,.sequence small { display:block; }
  .sequence strong { font:600 clamp(1.2rem,2.5vw,1.7rem)/1.5 var(--font-display); }
  .mask { display:flex; gap:.8rem; align-items:center; }
  .mask b { font-weight:500; }
  .mask svg { width:4.3rem; max-width:35%; background:var(--surface); }
  rect { fill:transparent; stroke:var(--rule); stroke-width:.65; }
  .allowed { fill:var(--fig-line); }
  .dense-row { stroke:none; }
  rect.highlight { fill:var(--tone); stroke:var(--fig-ink); }
  figcaption { padding:.65rem 0; border-top:1px solid var(--line); }
  @media(max-width:50rem) {
    .lookup { grid-template-columns:minmax(0,1fr); }
    .sequence { grid-template-columns:1fr 1.35fr; padding-inline:0; gap:.6rem; }
    .matrix { max-height:6rem; }
  }
</style>
