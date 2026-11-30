<script lang="ts">
  import data from './token-bpe.json';
  import { buildTrace, candidates, label, hexBytes, type Rule, type Sample, type Piece } from './tokenizer/trace';
  import Utf8Lens from './tokenizer/Utf8Lens.svelte';
  import { onMount } from 'svelte';
  import { DUR, EASE, reduced } from '../../lib/motion';

  let { sample, id = 'bpe-studio', onToken, finalTone, rules = data.merges as Rule[], ids = data.ids }: {
    sample: Sample; id?: string; onToken?: (offset: number) => void; finalTone?: (id: number) => string; rules?: Rule[]; ids?: Record<string, number>;
  } = $props();
  const trace = $derived(buildTrace(sample, rules, ids));
  // U+20000 outline: https://glyphwiki.org/glyph/u20000.svg
  const rareOutline = 'M 180 26 L 180 30 L 107 30 L 107 99 L 95 105 L 95 93 L 44 93 L 44 164 L 152 164 L 162 154 L 174 164 L 174 168 L 44 168 L 44 180 L 32 186 L 32 83 L 44 89 L 95 89 L 95 30 L 20 30 L 20 26 L 158 26 L 168 16 Z';
  const tones = ['var(--c-obj-1)', 'var(--c-obj-2)', 'var(--c-obj-3)', 'var(--c-obj-4)'];
  const fmt = (value: number) => value.toLocaleString('en-US');
  let step = $state(0), previous = $state(0), playing = $state(false);
  let viewport: HTMLDivElement;
  let animateStep = $state(false);
  let picked = $state<Piece | null>(null);
  const last = $derived(trace.frames.length - 1), frame = $derived(trace.frames[step]);
  const options = $derived(candidates(frame.pieces, rules));
  let inspectedRank = $state<number | null>(null);
  const inspected = $derived(options.find(o => o.rank === inspectedRank));
  const bytes = $derived(hexBytes(sample.text).length / 2);
  const characters = $derived.by(() => {
    let offset = 0;
    return Array.from(sample.text, text => {
      const start = offset;
      offset += new TextEncoder().encode(text).length;
      return { text: text === ' ' ? '␣' : text, start, end: offset };
    });
  });
  const grid = 58, margin = 15;
  const width = $derived(bytes * grid + 2 * margin);
  const height = $derived(78 + Math.max(...trace.nodes.map(p => p.depth)) * 46 + 20);
  const x = (p: Piece) => margin + (p.start + p.end) * grid / 2;
  const y = (p: Piece) => 74 + p.depth * 46;
  const nodeWidth = (p: Piece) => Math.max(44, label(p.hex).length * 7.2 + 17);
  const finalPieces = $derived(trace.frames[last].pieces);
  const finalIds = $derived([...new Set(finalPieces.map(p => p.id))]);
  function tone(piece: Piece) {
    if (!finalPieces.includes(piece)) return 'var(--fig-soft)';
    return finalTone?.(piece.id) ?? tones[finalIds.indexOf(piece.id) % tones.length];
  }
  const changed = $derived(new Set(frame.pieces.filter(p => !trace.frames[previous].pieces.includes(p))));
  const upcoming = $derived(new Set(trace.frames[step + 1]?.joined.flatMap(p => p.parents!) ?? []));
  const focus = $derived(picked ?? frame.joined[0] ?? frame.pieces[0]);
  const adjacent = $derived(Math.abs(step - previous) === 1);
  const rewind = $derived(adjacent && previous > step);
  const exampleFrame = $derived(adjacent ? trace.frames[Math.max(step, previous)] : trace.frames[step + 1] ?? frame);
  const example = $derived(exampleFrame.joined[0]);
  const transitionNodes = $derived(trace.frames[Math.max(step, previous)].joined);
  const segmentStarts = $derived(trace.frames[0].pieces.filter((p,i,raw) => i > 0 && raw[i-1].segment !== p.segment));
  function branch(parent: Piece, child: Piece, back = false) {
    const a = x(parent), b = x(child), top = y(parent) + 12, bottom = y(child) - 12;
    return back ? `M${b} ${bottom} C${b} ${bottom-12} ${a} ${bottom-10} ${a} ${top}`
      : `M${a} ${top} C${a} ${bottom-10} ${b} ${bottom-12} ${b} ${bottom}`;
  }
  function travel(dot: SVGCircleElement, path: string) {
    if (reduced()) return;
    dot.style.offsetPath = 'path("' + path + '")';
    const animation = dot.animate([
      { offsetDistance: '0%', opacity: 1 },
      { offsetDistance: '100%', opacity: 1, offset: .85 },
      { offsetDistance: '100%', opacity: 0 },
    ], { duration: DUR[3], easing: EASE.move });
    return { destroy() { animation.cancel(); } };
  }
  const notice = $derived.by(() => {
    if (previous === step) return last ? '虚线框里的两个片段最先合并。' : '';
    const count = trace.frames[previous].pieces.length + ' → ' + frame.pieces.length + ' 段';
    if (Math.abs(previous - step) !== 1) return (previous < step ? '前进 ' : '退回 ') + Math.abs(previous-step) + ' 条规则，' + count + '。';
    const undo = previous > step;
    const group = trace.frames[Math.max(step, previous)].joined;
    const node = group[0], [a,b] = node.parents!;
    return (undo ? '撤销' : '合并') + '「' + label(a.hex) + '」＋「' + label(b.hex) + '」' + (undo ? '，拆开' : ' →「' + label(node.hex) + '」，合起') + group.length + ' 处，' + count + '。';
  });

  function reveal(piece: Piece, smooth: boolean) {
    if (!viewport || viewport.scrollWidth <= viewport.clientWidth) return;
    const center = x(piece) / width * viewport.scrollWidth;
    if (center < viewport.scrollLeft + 48 || center > viewport.scrollLeft + viewport.clientWidth - 48)
      viewport.scrollTo({ left: center - viewport.clientWidth / 2, behavior: smooth && !reduced() ? 'smooth' : 'instant' });
  }
  function move(next: number, manual = true, smooth = true) {
    if (manual) playing = false;
    if (next === step) return;
    inspectedRank = null;
    animateStep = smooth && Math.abs(next-step) === 1;
    previous = step; step = next; picked = null;
    const updated = next < previous ? trace.frames[previous].joined[0] : frame.joined[0];
    if (updated) reveal(updated, smooth);
  }
  function reset() {
    inspectedRank = null; playing = false; animateStep = false; step = 0; previous = 0; picked = null;
    viewport?.scrollTo({left: 0, behavior: 'instant'});
  }
  onMount(() => {
    const firstMerge = trace.frames[1]?.joined[0];
    if (firstMerge) reveal(firstMerge, false);
    const fold = viewport.closest('details');
    const stopWhenClosed = () => { if (!fold?.open) playing = false; };
    fold?.addEventListener('toggle', stopWhenClosed);
    return () => fold?.removeEventListener('toggle', stopWhenClosed);
  });
  function play() {
    if (playing) { playing = false; return; }
    if (!last) return;
    if (step === last) reset();
    playing = true;
  }
  $effect(() => {
    if (!playing) return;
    const next = step + 1;
    const timer = window.setTimeout(() => {
      move(next, false);
      if (next === last) playing = false;
    }, 700);
    return () => clearTimeout(timer);
  });
</script>

{#snippet rareGlyph()}<svg class="glyph" viewBox="0 0 200 200" role="img" aria-label="汉字 U+20000"><path d={rareOutline} fill="currentColor" /></svg>{/snippet}

<svelte:window onpagehide={() => playing = false} />
<svelte:document onvisibilitychange={() => { if (document.hidden) playing = false; }} />
<figure class="studio" {id} aria-labelledby={id+"-title"}>
  <header>
    <div><span class="source">Qwen3 · BPE</span><h3 id={id+"-title"}>{bytes} 字节 <span>→</span> {sample.expected.length}&nbsp;token</h3></div>
    <div class="transport">
      <button class="play" type="button" onclick={play} disabled={last===0}>{playing ? 'Ⅱ 暂停' : step === last ? '↻ 重播' : '▶ 播放'}</button>
      <button type="button" disabled={step===0} onclick={() => move(step-1)} aria-label="上一步" title="上一步">←</button>
      <button type="button" disabled={step===last} onclick={() => move(step+1)} aria-label="下一步" title="下一步">下一步 →</button>
    </div>
  </header>
  {#if example?.parents}
    <div class="closeup">
      <div class="operation">
        <strong>{rewind ? '刚刚拆开' : adjacent ? '刚刚合并' : step===last ? '最后一次合并' : '下一次合并'}</strong>
        <span>规则顺位 {fmt(exampleFrame.rank+1)}</span>
        {#if exampleFrame.joined.length>1}<span>同一规则 · {exampleFrame.joined.length} 处</span>{/if}
      </div>
      {#key previous + ':' + step}
        <div class="join" class:motion={animateStep} class:reverse={rewind} aria-label={'两个片段 '+label(example.parents[0].hex)+'、'+label(example.parents[1].hex)+' 对应 '+label(example.hex)}>
          <div class="parents">{#each example.parents as parent}<span title={label(parent.hex)}>{label(parent.hex)}</span>{/each}</div>
          <svg viewBox="0 0 100 20" preserveAspectRatio="none" aria-hidden="true">
            <path d="M25 0 C25 12 50 8 50 20 M75 0 C75 12 50 8 50 20"/>
          </svg>
          <div class="child" class:preview={!adjacent && step<last} style:--tone={tone(example)} title={label(example.hex)}>{label(example.hex)}</div>
          {#if animateStep}
            {#each example.parents as parent,i}<span class="ghost" class:right={i===1} aria-hidden="true">{label(parent.hex)}</span>{/each}
          {/if}
        </div>
      {/key}
    </div>
  {/if}
  <div class="paper">
    <div class="paper-head"><b>原文</b><span>{#each characters as c}<span class:lit={c.start < focus.end && c.end > focus.start}>{#if c.text === '𠀀'}{@render rareGlyph()}{:else}{c.text}{/if}</span>{/each}</span><small class="live-count">{#if picked}<span>ID {picked.id} · </span>{/if}{step===last ? "最终" : "当前"} · {frame.pieces.length} 段</small></div>
    <div class="canvas" bind:this={viewport} role="region" aria-label="合并树，宽图可横向滚动" tabindex="0">
      <div class="sheet" style={'--natural:' + width * 1.10 + 'px;--minimum:' + (bytes > 24 ? width : bytes * 46 + 16) + 'px'}>
        <div class="pieces" class:moving={animateStep} style:margin-inline={margin/width*100+'%'} role="group" aria-label="当前切分，点片段查看真实词表编号">
          {#each frame.pieces as p (p.start)}
            <button type="button" style:left={p.start/bytes*100+'%'} style:width={'calc('+(p.end-p.start)/bytes*100+'% - 2px)'} style:--tone={tone(p)}
              aria-pressed={focus===p} class:next={upcoming.has(p)} title={'字节区间 ['+p.start+', '+p.end+') · ID '+p.id}
              onclick={() => { playing=false; picked=p; reveal(p,true); if (step===last) onToken?.(p.start); }}>{label(p.hex)}</button>
          {/each}
        </div>
        <svg viewBox={'0 0 ' + width + ' ' + height} role="img" aria-label={'已应用 ' + step + ' 条规则，当前 ' + frame.pieces.length + ' 个片段'}>
        {#each segmentStarts as p}<line class="boundary" x1={margin+p.start*grid} x2={margin+p.start*grid} y1="4" y2={height-4} />{/each}
        {#each characters as c}
          <g class="character">{#if c.text === '𠀀'}<path class="rare-letter" d={rareOutline} transform={'translate(' + (margin + (c.start+c.end)*grid/2 - 9) + ' 7) scale(.09)'} />{:else}<text x={margin + (c.start+c.end)*grid/2} y="24">{c.text}</text>{/if}
            <path d={'M' + (margin+c.start*grid+5) + ' 32v4h' + ((c.end-c.start)*grid-10) + 'v-4'} stroke="var(--fig-soft)" /></g>
        {/each}
        {#each trace.nodes as p}
          {#if p.parents}
            {#each p.parents as parent}
              <path class="wire" class:future={p.born > step} class:new={changed.has(p)} d={branch(parent,p)} />
            {/each}
          {/if}
        {/each}
        {#each trace.nodes as p}
          <g class="node" class:future={p.born > step} class:front={frame.pieces.includes(p)} class:next={upcoming.has(p)} class:formed={changed.has(p)} class:preview={inspected?.left === p || inspected?.right === p} class:selected={picked === p} transform={'translate('+x(p)+' '+y(p)+')'} style:--tone={tone(p)}>
            <rect x={-nodeWidth(p)/2} y="-12" width={nodeWidth(p)} height="24" rx="5" />
            <text y="4">{label(p.hex)}</text>
          </g>
        {/each}
        {#if animateStep}
          {#key previous + ':' + step}
            {#each transitionNodes as p}{#each p.parents ?? [] as parent}
              <circle class="travel" r="3.6" fill={tone(parent)} use:travel={branch(parent, p, step < previous)} />
            {/each}{/each}
          {/key}
        {/if}
        </svg>
      </div>
    </div>
    <div class="key"><span><i></i>点片段查 ID</span>{#if options.length}<span><i class="dashed"></i>下一对 · 顺位 {fmt(options[0].rank+1)}</span>{/if}{#if segmentStarts.length}<span>竖虚线为预切分边界</span>{/if}</div>
  </div>
  <div class="control">
    <label>规则 <strong>{step} / {last}</strong><input id={id+"-step"} type="range" min="0" max={last} disabled={last===0} value={step} aria-label="已应用的合并规则" aria-valuetext={'第 '+step+' 条，共 '+last+' 条'} oninput={e => move(+e.currentTarget.value,true,false)} /></label>
    <div class="ends"><button type="button" onclick={() => move(0)}>回到字节</button><button type="button" onclick={() => move(last)}>看最终切分</button></div>
  </div>
  <details class="rules" ontoggle={e => { if(e.currentTarget.open) playing=false; else inspectedRank=null; }}>
    <summary>为什么先合这一对？ <small>{options.length} 条可用规则</small></summary>
    {#if options.length}
      <div class="rank-list" role="group" aria-label="比较可用规则的顺位">
        {#each options as o}
          <button type="button" aria-pressed={inspectedRank===o.rank} onclick={() => { playing=false; inspectedRank=o.rank; reveal(o.left,true); }}>
            <small>顺位 {fmt(o.rank+1)}</small><b>{label(o.left.hex)} ＋ {label(o.right.hex)}</b>
          </button>
        {/each}
      </div>
      <p>{inspected && inspected.rank !== options[0].rank ? '这对也能合，但排在顺位 '+fmt(options[0].rank+1)+' 之后。' : '编码时，当前相邻对中顺位最靠前的规则先合并。'}</p>
      <button type="button" class="apply" onclick={() => move(step+1)}>应用顺位 {fmt(options[0].rank+1)} →</button>
    {:else}<p>当前片段之间已没有匹配的规则。留下的边界就是最终切分。</p>{/if}
  </details>
  <Utf8Lens text={sample.text} pause={() => playing=false} />
  <div class="result">
    <div class="inspect"><b>{label(focus.hex)}</b> → ID <b>{focus.id}</b><span>字节 [{focus.start}, {focus.end}) · {focus.hex.match(/../g)?.join(' ').toUpperCase()}</span></div>
    <p class="status" aria-live={playing ? 'off' : 'polite'}>{notice}{step === last ? ' 已没有可用的相邻合并规则。' : ''}</p>
  </div>
  <figcaption>平均 {(bytes/frame.pieces.length).toFixed(1)} 字节／段 · 编码时取用已有词条</figcaption>
</figure>

<style>
  .studio { margin: .8rem 0 2rem; overflow: hidden; color: var(--ink); background: var(--surface); border: 1px solid var(--rule); border-radius: var(--r-lg); font: .88rem/1.5 var(--font-ui); }
  header,.control,.result,figcaption { padding: 1rem clamp(.85rem, 2.3vw, 1.55rem); }
  header,.control,.paper-head,.key,.key span,.transport,.ends,.inspect { display: flex; align-items: center; }
  header,.control { justify-content: space-between; gap: .65rem 1rem; flex-wrap: wrap; }
  .studio h3 { font-size: 1.45rem; line-height: 1.35; margin: .12rem 0 0; }
  .source { color: var(--soft); font: .76rem var(--font-code); }
  button { min-height:44px; min-width:44px; font: inherit; color: var(--ink); cursor: pointer; }
  .ends button { background: none; border: 0; padding: .3rem .6rem; border-radius: .4rem; }
  .paper { border-block: 1px solid var(--line); background: var(--diagram-bg); }
  .paper-head { gap: .8rem; padding: .9rem 1.5rem 0; }
  .paper-head b { color: var(--soft); font-size: .77rem; }
  .paper-head > span { font: 1.2rem var(--font-serif); }
  .paper-head .lit { text-decoration: underline 2px var(--fig-soft); text-underline-offset: .2em; }
  .boundary { stroke: var(--fig-soft); stroke-dasharray: 4 4; }
  .travel { opacity: 0; pointer-events: none; }
  .canvas { overflow-x: auto; overscroll-behavior-x: contain; scrollbar-width: thin; }
  .glyph { width: 1em; height: 1em; vertical-align: -.1em; }
  .sheet { margin:auto; width:min(100%,var(--natural)); min-width:var(--minimum); } .sheet > svg { display:block; width:100%; height:auto; }
  svg text { fill: var(--ink); text-anchor: middle; }
  .character text { font: 600 17px var(--font-ui); }
  .character .rare-letter { fill: var(--ink); }
  .character path:not(.rare-letter) { fill: none; stroke-width: 1.5; }
  .wire { fill: none; stroke: var(--fig-soft); stroke-width: 1.5; }
  .wire.future { stroke: var(--rule); stroke-dasharray: 2 4; }
  .wire.new { stroke: var(--fig-ink); stroke-width: 2; }
  .node rect { fill: var(--surface); stroke: var(--line); }
  .node text { font: 12px var(--font-code); }
  .node.front rect { fill: color-mix(in srgb, var(--tone) 12%, var(--surface)); stroke: var(--tone); }
  .node.next rect { stroke: var(--fig-ink); stroke-width: 1.7; stroke-dasharray: 4 2; }
  .node.formed rect,.node.selected rect { stroke: var(--fig-ink); stroke-width: 2; }
  .node.future rect { fill: var(--diagram-bg); stroke: var(--line); }
  .node.future text { fill: var(--soft); }
  .node.future rect { stroke-dasharray: 2 4; }
  @media(prefers-reduced-motion:no-preference) { .wire.new { animation: connect var(--dur-3) var(--ease-out); } @keyframes connect { from { stroke-dasharray: 1 100; } to { stroke-dasharray: 100 0; } } }
  .key { justify-content: center; gap: 1rem; padding: .4rem .6rem .8rem; color: var(--soft); font-size: .75rem; }
  .key span { gap: .35rem; } .key i { width: 12px; height: 9px; border: 1px solid var(--fig-ink); border-radius: 2px; } .key i.dashed { border-style: dashed; }

  .transport { gap: .35rem; }
  .transport button { min-height: 44px; padding: .35rem .65rem; border: 1px solid var(--rule); border-radius: var(--r-sm); background: var(--surface); }
  .transport .play { min-width: 4.2rem; background: var(--brand); color: var(--surface); border-color: var(--brand); }
  button:disabled { opacity: .43; cursor: default; }
  button:hover:enabled { box-shadow: inset 0 0 0 1px var(--brand-line); }
  .control label { display: grid; grid-template-columns: auto auto; flex: 1 1 7rem; gap: .1rem .5rem; font-size: .75rem; color: var(--soft); }
  .control label strong { justify-self: end; font-variant-numeric: tabular-nums; }
  .control input { min-height:44px; width: 100%; margin: 0; grid-column: 1/-1; accent-color: var(--brand); }
  .ends { gap: .1rem; } .ends button { color: var(--brand); font-size: .78rem; }
  .pieces { position:relative; height:44px; margin-block:.65rem .42rem; }
  .pieces button { position:absolute; height:100%; border:1px solid color-mix(in srgb,var(--tone) 65%,var(--surface)); background:color-mix(in srgb,var(--tone) 12%,var(--surface)); color:var(--ink); border-radius:4px; padding:0 1px; font:600 .85rem var(--font-code); white-space:nowrap; }
  .pieces .next { border:2px dashed var(--fig-ink); }
  .pieces [aria-pressed=true] { border-color:var(--fig-ink); }
  @media(prefers-reduced-motion:no-preference) { .pieces.moving button { transition:width var(--dur-3) var(--ease-move); } }
  .inspect { gap: .3rem; color: var(--soft); font: .77rem var(--font-code); flex-wrap: wrap; } .inspect span { margin-inline-start: .5rem; }
  .studio .status { margin: .65rem 0 0; min-height: 1.5em; font-size: .86rem; }
  figcaption { border-top: 1px solid var(--line); background: var(--bg); font-size: .76rem; line-height: 1.65; color: var(--soft); }
  .studio h3 { font:600 clamp(1.25rem,2.1vw,1.8rem)/1.2 var(--font-display); font-variant-numeric:tabular-nums; }
  h3 span { font-weight:400; color:var(--soft); }
  header { padding-block:.85rem; }
  .control { background:var(--surface); border-block:1px solid var(--line); padding-block:.55rem; }
  .paper { border-top:0; }
  .live-count { margin-left:auto; white-space:nowrap; font:600 .84rem var(--font-code); }
  .paper-head { padding-right:1.4rem; }
  .rules { padding:.55rem clamp(.85rem,2vw,1.5rem); border-bottom:1px solid var(--line); }
  .rules summary { min-height:44px; line-height:44px; width:fit-content; cursor:pointer; color:var(--brand); font-weight:600; font-size:.8rem; }
  .rules summary small { color:var(--soft); margin-left:.35rem; font-weight:400; }
  .rank-list { display:flex; flex-wrap:wrap; gap:.3rem; padding-top:.6rem; }
  .rank-list button,.apply { border:1px solid var(--rule); border-radius:.35rem; background:var(--bg); padding:.3rem .55rem; }
  .rank-list small,.rank-list b { display:block; text-align:left; }
  .rank-list small { color:var(--soft); font-size:.7rem; }
  .rank-list b { font:.83rem var(--font-code); }
  .rank-list [aria-pressed=true] { border-color:var(--fig-ink); }
  .rules p { margin:.5rem 0; font-size:.8rem; }
  .apply { color:var(--brand); }
  .node.preview rect { stroke:var(--fig-ink); stroke-width:3; }
  .transport button { padding-inline:.55rem; }
  .paper-head { justify-content:space-between; }
  .paper-head > span { flex:1; min-width:0; overflow-wrap:anywhere; }
  @media(max-width:45rem) {
    header { display:grid; grid-template-columns:1fr auto; align-items:center; gap:.4rem; }
    .transport { gap:.18rem; }
    .transport .play { min-width:44px; }
    .transport button { padding:.3rem .35rem; font-size:.79rem; }
    .paper-head { padding:.55rem .85rem 0; }
    .control { display:flex; flex-wrap:wrap; }
    .control label { flex:1 1 4rem; }
    .ends { margin-inline-start:auto; }
  }
  @media(max-width:23rem) {
    .studio h3 { font-size:1.08rem; }
  }
  .closeup { display:grid; grid-template-columns:minmax(7rem,1fr) minmax(12rem,2fr); align-items:center;
    gap:1rem; background:var(--diagram-bg); padding:1rem var(--tk-pad); border-block:1px solid var(--line); }
  .operation { display:grid; gap:.25rem; }
  .operation strong { font:600 clamp(1.1rem,2.2vw,1.6rem)/1.3 var(--font-display); }
  .operation span { font:.75rem/1.4 var(--font-code); color:var(--soft); }
  .join { position:relative; min-width:0; width:100%; max-width:25rem; justify-self:center; text-align:center; font:600 1rem/1.5 var(--font-code); }
  .parents { display:grid; grid-template-columns:1fr 1fr; }
  .parents span,.child,.ghost { justify-self:center; max-width:95%; min-width:3.35rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
    background:var(--surface); border:1px solid var(--rule); border-radius:var(--r-sm); padding:.16rem .5rem; box-sizing:border-box; }
  .join svg { width:100%; height:20px; display:block; }
  .join path { stroke:var(--fig-soft); stroke-width:1.5; fill:none; vector-effect:non-scaling-stroke; }
  .child { width:fit-content; margin:auto; border-color:var(--fig-ink); background:var(--fig-fill); }
  .child { background:color-mix(in srgb,var(--tone) 14%,var(--surface)); }
  .child.preview { border-style:dashed; }
  .ghost { display:none; }
  @media(prefers-reduced-motion:no-preference) {
    .motion .ghost { --from:25%; display:block; position:absolute; max-width:47%; top:0; left:var(--from); transform:translateX(-50%); pointer-events:none;
      animation:converge var(--dur-3) var(--ease-move) both; }
    .motion .ghost.right { --from:75%; }
    .reverse .ghost { animation-direction:reverse; }
    @keyframes converge { 0% { left:var(--from); top:0; opacity:0; } 12% { opacity:1; } 80% { opacity:.95; } 100% { left:50%; top:calc(100% - 1.9rem); opacity:0; } }
  }
  @media(max-width:40rem) {
    .closeup { grid-template-columns:1fr; gap:.65rem; }
    .operation { display:flex; align-items:baseline; gap:.5rem; flex-wrap:wrap; }
    .join { max-width:19rem; }
    .key { flex-wrap:wrap; gap:.2rem .6rem; }
  }
</style>
