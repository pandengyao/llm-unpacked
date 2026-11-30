<script lang="ts">
  import ReadyControls from './ReadyControls.svelte';
  import weights from './embedding-rows.json';
  import { contextPairs, routesFor, selection, selectPhrase, tokenColor } from './examples';
  const encoder = new TextEncoder();
  const extent = Math.max(...contextPairs.flatMap(pair => pair.texts.map(t => encoder.encode(t).length)));
  const methods = ['字节','按字','按词','Qwen3'];
  const notes = ['UTF-8 字节值直接作 ID。','按 Unicode 码点切分，以码点值作教学编号。','教学词表含人工、智能、语言、模型。其余单字记为未知。','真实 BPE 编号，片段宽度对应原文字节数。'];
  const measured: Record<string,number[]> = weights.rows;
  let moves = $state(0);
  let column = $state(0);
  const text = $derived($selection.text), mode = $derived($selection.method), offset = $derived($selection.offset);
  const routes = $derived(routesFor(text)), route = $derived(routes[mode]);
  const anchor = $derived(contextPairs.find(pair => pair.texts.includes(text))!.focus);
  const suffixStart = $derived(encoder.encode(text.slice(0, -anchor.length)).length);

  const selected = $derived(route.findIndex(p => p.start<=offset && offset<p.end));
  const piece = $derived(route[selected]), n = $derived(route.length);
  const vector = $derived(mode===3 ? measured[piece.id] : null);
  const tone = (index: number) => 'var(--c-obj-'+(index%4+1)+')';
  function choose(method: number, start: number) {
    selection.set({ text, offset:start, method });
    moves++;
  }
  function context(next: string, focus: string) {
    selectPhrase(next, encoder.encode(next.slice(0, -focus.length)).length);
    moves++;
  }
</script>

<ReadyControls>

<figure class="routes" aria-label="切分、查表与因果注意力">
  <header><div><small>切分对照</small><strong>同一串文字，四种边界</strong></div>
  </header>
  <div class="contexts">
    {#each contextPairs as pair}
      <div class="inputs" role="group" aria-label={'追踪'+pair.focus+'在不同上下文的切分'}>
        <span>追踪「{pair.focus}」</span>
        {#each pair.texts as next}
          <button type="button" aria-pressed={text===next} onclick={() => context(next,pair.focus)}>{next}</button>
        {/each}
      </div>
    {/each}
  </div>
  <div class="axis-window" role="region" aria-label="按原文字节对齐的切分边界" tabindex="0">
  <div class="ruler" style:--bytes={extent}>
    <div class="line source"><small>原文</small><div class="track">{#each routes[1] as c}<b class:anchor={c.start>=suffixStart} style:grid-column={'span '+(c.end-c.start)}>{c.text}</b>{/each}</div><small>段数</small></div>
    {#each routes as row,m}
      <div class="line" class:active={mode===m}>
        <button type="button" class="method" aria-pressed={mode===m} onclick={() => choose(m,offset)}>{methods[m]}</button>
        <div class="track" role="group" aria-label={methods[m]+'切分'}>
          {#each row as p,i}
            <button type="button" class="segment" aria-pressed={mode===m && selected===i} aria-label={methods[m]+'，位置 '+(i+1)+'，'+p.text+'，编号 '+p.id}
              style:grid-column={'span '+(p.end-p.start)} style:--tone={m===3 ? tokenColor(p.id) : tone(i)} onclick={() => choose(m,p.start)}>{p.text}</button>
          {/each}
        </div><b class="count">{row.length}</b>
      </div>
    {/each}
  </div>
  </div>
  <div class="hint">{#if routes[0].length>9}<span class="pan-hint">横滑看完整字节轴。 </span>{/if}{notes[mode]} 点片段查看它送入模型的位置。</div>
  <div class="pipeline" style:--tone={mode===3 ? tokenColor(piece.id) : tone(selected)}>
    <section class="lookup">
      <h3>查 Embedding 表</h3>
      <div class="ticket" aria-live="polite"><b>{piece.text}</b><span>→</span><code>ID {piece.id}</code></div>
      {#if vector}
        <div class="measure" aria-label="选择向量分量">
          {#each vector as val,j}
            <button type="button" class="bar" aria-pressed={column===j} aria-label={'第 '+(j+1)+' 维，值 '+val}
              onclick={() => column=j}><i style:height={Math.abs(val)/.08*50+'%'} style:top={val<0?'50%':(50-val/.08*50)+'%'}></i><small>{j}</small></button>
          {/each}
        </div>
        <div class="readout"><code>E[{piece.id}, {column}]</code><b>{vector[column].toFixed(5)}</b></div>
        <small>模型权重 · 前 8／1,024 维 · 横线为零</small>
      {:else}
        <div class="symbol"><b>E[{piece.id}, : ]</b></div>
        <small>示意词表 · 此 ID 对应的一行向量</small>
      {/if}
    </section>
    <section class="positions">
      {#key moves}{#if moves}<i class="flow first" aria-hidden="true"></i>{/if}{/key}
      <h3>排入输入序列</h3>
      <div class="matrix" role="group" aria-label="按输入位置选择向量">
        {#each route as p,i}
          <button type="button" class:same={i!==selected && p.id===piece.id} aria-pressed={i===selected} onclick={() => choose(mode,p.start)} aria-label={'位置 '+(i+1)+'，取第 '+p.id+' 行'}>
            <span>{i+1}</span><b>E[{p.id}]</b>
          </button>
        {/each}
      </div>
      <small>{n} 行 × {mode===3 ? '1,024' : 'd'} 维</small>
    </section>
    <section class="attention">
      {#key moves}{#if moves}<i class="flow second" aria-hidden="true"></i>{/if}{/key}
      <h3>因果注意力</h3>
      <svg viewBox="-1 -1 102 102" role="img" aria-label={'单头因果遮罩，位置 '+(selected+1)+' 可以看前 '+(selected+1)+' 个位置'}>
        {#each route as _,i}{#each route as _,j}
          <rect x={j*100/n} y={i*100/n} width={100/n-1} height={100/n-1} rx="1" class:valid={j<=i} class:chosen={i===selected && j<=i} />
        {/each}{/each}
      </svg>
      <div class="pairs"><b>{n*(n+1)/2}</b> 个可见位置对</div>
      <small>第 {selected+1} 行可看位置 1–{selected+1}</small>
    </section>
  </div>
  <details class="source-note"><summary>核对向量与计算口径</summary>
    <p>柱高是 Qwen3-0.6B 输入权重 model.embed_tokens.weight 的 BF16 数值，纵轴固定为 ±0.08，分量索引从 0 起。重复的 ID 取同一行，进入序列后仍占各自的位置。其他三种切法使用示意词表。</p>
    <p>遮罩只表示每个查询位置允许看的键位置。单头共有 T(T+1)/2 个可见位置对，图中没有运行注意力计算。实际耗时取决于模型和内核。<a href={'https://huggingface.co/Qwen/Qwen3-0.6B/tree/'+weights.revision}>固定版本权重 ↗</a></p>
  </details>
</figure>

</ReadyControls>

<style>
  .routes { margin:.9rem 0 1.5rem; border:1px solid var(--rule); border-radius:var(--r-lg); background:var(--surface); overflow:hidden; color:var(--ink); font:.85rem/1.45 var(--font-ui); }
  header,.pipeline,.ruler,.hint,.source-note { padding-inline:clamp(.7rem,2vw,1.35rem); }
  header { display:flex; align-items:center; justify-content:space-between; gap:.5rem 1rem; flex-wrap:wrap; padding-block:1rem; }
  header strong { display:block; font:600 1.23rem var(--font-display); }
  small,.hint { font-size:.74rem; color:var(--soft); }
  button { cursor:pointer; color:inherit; font:inherit; }
  .contexts { display:flex; flex-wrap:wrap; gap:.45rem 1rem; padding:0 clamp(.7rem,2vw,1.35rem) .7rem; }
  .inputs { display:flex; align-items:center; gap:2px; flex-wrap:wrap; }
  .inputs span { color:var(--soft); font-size:.76rem; }
  .inputs button { background:var(--bg); }
  .source b.anchor { text-decoration:underline 2px var(--fig-soft); text-underline-offset:.2em; }

  .inputs button,.method { border:1px solid transparent; background:transparent; border-radius:.35rem; padding:.35rem .5rem; }
  .inputs [aria-pressed=true] { color:var(--brand); background:var(--brand-wash); border-color:var(--brand-line); }
  .axis-window { overflow-x:auto; overscroll-behavior-x:contain; scrollbar-width:thin; }
  .pan-hint { display:none; }
  .ruler { display:grid; gap:.25rem; }
  .line { display:grid; grid-template-columns:3.9rem minmax(0,1fr) 2rem; align-items:center; gap:.4rem; }
  .track { display:grid; grid-template-columns:repeat(var(--bytes),minmax(0,1fr)); align-items:stretch; }
  .source { text-align:center; } .source b { border-bottom:1px solid var(--rule); border-inline:1px solid var(--line); font:600 1.1rem var(--font-serif); padding:.45rem 0; }
  .method,.count { text-align:center; font-size:.83rem; } .method { padding:.35rem .1rem; }
  .active .method { background:var(--brand-wash); color:var(--brand); font-weight:650; }
  .segment { min-width:0; min-height:2.1rem; margin-inline:1px; padding:.15rem 0; border:1px solid var(--line); border-radius:3px; background:var(--bg); font:.83rem var(--font-code); }
  .active .segment { border-color:color-mix(in srgb,var(--tone) 55%,var(--surface)); background:color-mix(in srgb,var(--tone) 12%,var(--surface)); }
  .segment[aria-pressed=true] { border-color:var(--fig-ink); box-shadow:inset 0 0 0 1px var(--fig-ink); }
  .count { font-family:var(--font-code); } .hint { margin:.6rem 0 1rem; }
  .pipeline { display:grid; grid-template-columns:1.4fr 1fr 1fr; border-top:1px solid var(--line); padding-block:1rem; gap:1.15rem; background:var(--diagram-bg); }
  .pipeline section { min-width:0; position:relative; }
  .pipeline h3 { margin:0 0 .65rem; font:650 .88rem var(--font-ui); }
  .pipeline section+section:before { content:'→'; position:absolute; left:-1.05rem; top:2.55rem; font-size:.85rem; color:var(--soft); }
  .ticket,.readout { display:flex; gap:.35rem; flex-wrap:wrap; align-items:center; }
  .ticket b { padding:.15rem .35rem; border-radius:3px; background:color-mix(in srgb,var(--tone) 20%,var(--surface)); }
  .ticket code,.readout code { font:.78rem var(--font-code); }
  .measure { display:flex; margin:.5rem 0 .3rem; background:var(--surface); padding-bottom:.95rem; }
  .bar { position:relative; flex:1; min-width:0; height:3.1rem; border:0; margin:0; padding:0; background:linear-gradient(transparent calc(50% - .5px),var(--fig-line) 0 calc(50% + .5px),transparent 0); }
  .bar i { position:absolute; left:22%; width:56%; min-height:1px; background:var(--fig-soft); }
  .bar[aria-pressed=true] i { background:var(--fig-ink); }
  .bar small { position:absolute; inset:100% 0 auto; font:.66rem var(--font-code); }
  .readout b { font:.8rem var(--font-code); }
  .matrix { display:grid; gap:2px; margin:0 0 .3rem; }
  .matrix button { display:grid; grid-template-columns:1.3rem 1fr; align-items:center; background:var(--surface); border:1px solid var(--line); border-radius:3px; padding:2px; font:.76rem/1.5 var(--font-code); }
  .matrix b { font-weight:500; } .matrix span { color:var(--soft); border-right:1px solid var(--line); }
  .matrix [aria-pressed=true] { border-color:var(--fig-ink); background:color-mix(in srgb,var(--tone) 15%,var(--surface)); }
  .matrix .same { border-style:dashed; border-color:var(--fig-soft); }
  .symbol { display:grid; place-items:center; padding:1rem .25rem; margin:.6rem 0; border-block:1px solid var(--line); font:.95rem var(--font-code); }
  .attention svg { display:block; width:min(6.2rem,100%); }
  rect { fill:var(--surface); stroke:var(--line); stroke-width:.55; } rect.valid { fill:var(--fig-line); } rect.chosen { fill:var(--tone); stroke:var(--fig-ink); }
  .pairs { font-size:.78rem; margin:.3rem 0 0; } .pairs b { font:650 1.15rem var(--font-display); }
  .source-note { border-top:1px solid var(--line); padding-block:.65rem; color:var(--soft); font-size:.78rem; }
  summary { cursor:pointer; width:fit-content; color:var(--brand); } .source-note p { margin:.55rem 0; font:inherit; }
  .flow { display:none; }
  @media(prefers-reduced-motion:no-preference) {
    .flow { display:block; position:absolute; left:-.95rem; top:2.78rem; width:.38rem; height:.38rem; border-radius:50%; background:var(--tone); opacity:0; animation:flow var(--dur-3) var(--ease-move); }
    .second { animation-delay:var(--dur-2); }
    @keyframes flow { 0% { transform:translateX(-.25rem); opacity:0; } 20% { opacity:1; } 85% { opacity:1; } 100% { transform:translateX(.65rem); opacity:0; } }
    .bar i { transition:top var(--dur-3) var(--ease-move),height var(--dur-3) var(--ease-move); }
    rect,.segment { transition:fill var(--dur-2),background-color var(--dur-2); }
  }
  @media(max-width:40rem) {
    .pipeline { grid-template-columns:1fr 1fr; gap:.9rem; }
    .lookup { grid-column:1/-1; border-bottom:1px solid var(--line); padding-bottom:.7rem; }
    .pipeline .positions:before { content:none; }
    .flow.first { display:none; }
    .line { grid-template-columns:2.6rem minmax(0,1fr) 1.5rem; gap:.1rem; }
    .ruler { min-width:calc(5.8rem + var(--bytes)*1.5rem); }
    .segment { margin-inline:.5px; font-size:.72rem; }
    .count,.source > small:last-child { position:sticky; right:0; z-index:1; align-self:stretch; display:grid; place-items:center; min-width:1.5rem; background:var(--surface); border-left:1px solid var(--line); box-shadow:-2px 0 var(--surface); }
    .method,.source > small:first-child { position:sticky; left:0; z-index:1; background:var(--surface); }
    .active .method { background:var(--brand-wash); }
    .pan-hint { display:inline; }
    .source small,.method { font-size:.7rem; }
    .measure { max-width:19rem; }
  }
</style>
