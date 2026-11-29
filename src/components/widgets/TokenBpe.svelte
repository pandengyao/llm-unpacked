<script lang="ts">
  import data from './token-bpe.json';
  import { buildTrace, candidates, label, type Piece } from './tokenizer/trace';
  import Utf8Lens from './tokenizer/Utf8Lens.svelte';
  import { reduced } from '../../lib/motion';

  const rules = data.merges as [string, string, number][];
  const examples = data.samples.slice(0, 4);
  const names = ['模型', '龘', '𠀀', '完整例句'];
  const traces = examples.map(sample => buildTrace(sample, rules, data.ids));
  // U+20000 outline: https://glyphwiki.org/glyph/u20000.svg
  const rareOutline = 'M 180 26 L 180 30 L 107 30 L 107 99 L 95 105 L 95 93 L 44 93 L 44 164 L 152 164 L 162 154 L 174 164 L 174 168 L 44 168 L 44 180 L 32 186 L 32 83 L 44 89 L 95 89 L 95 30 L 20 30 L 20 26 L 158 26 L 168 16 Z';
  const tones = ['var(--c-obj-1)', 'var(--c-obj-2)', 'var(--c-obj-3)', 'var(--c-obj-4)'];
  const fmt = (value: number) => value.toLocaleString('en-US');
  let example = $state(0), step = $state(0), previous = $state(0), playing = $state(false);
  let viewport: HTMLDivElement;
  let animateStep = $state(false);
  let picked = $state<Piece | null>(null);
  const sample = $derived(examples[example]), trace = $derived(traces[example]);
  const last = $derived(trace.frames.length - 1), frame = $derived(trace.frames[step]);
  const options = $derived(candidates(frame.pieces, rules));
  let inspectedRank = $state<number | null>(null);
  const inspected = $derived(options.find(o => o.rank === inspectedRank));
  const bytes = $derived(trace.frames[0].pieces.length);
  const characters = $derived.by(() => {
    let offset = 0;
    return Array.from(sample.text, (text, i) => {
      const start = offset;
      offset += new TextEncoder().encode(text).length;
      return { text: text === ' ' ? '␣' : text, start, end: offset, tone: tones[i % tones.length] };
    });
  });
  const grid = 58, margin = 15;
  const width = $derived(bytes * grid + 2 * margin);
  const height = $derived(78 + Math.max(...trace.nodes.map(p => p.depth)) * 46 + 20);
  const x = (p: Piece) => margin + (p.start + p.end) * grid / 2;
  const y = (p: Piece) => 74 + p.depth * 46;
  const nodeWidth = (p: Piece) => Math.max(44, label(p.hex).length * 7.2 + 17);
  const tone = (p: Piece) => characters.find(c => c.start <= p.start && c.end >= p.end)?.tone ?? 'var(--fig-ink)';
  const changed = $derived(new Set(frame.pieces.filter(p => !trace.frames[previous].pieces.includes(p))));
  const upcoming = $derived(new Set(trace.frames[step + 1]?.joined.flatMap(p => p.parents!) ?? []));
  const focus = $derived(picked ?? frame.joined[0] ?? frame.pieces[0]);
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
    const duration = getComputedStyle(dot).getPropertyValue('--dur-3').trim();
    const ms = parseFloat(duration) * (duration.endsWith('ms') ? 1 : 1000);
    const animation = dot.animate([
      { offsetDistance: '0%', opacity: 1 },
      { offsetDistance: '100%', opacity: 1, offset: .85 },
      { offsetDistance: '100%', opacity: 0 },
    ], { duration: ms, easing: 'ease-in-out' });
    return { destroy() { animation.cancel(); } };
  }
  const notice = $derived.by(() => {
    if (previous === step) return '虚线框里的两个片段最先合并。';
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
  function select(i: number) {
    inspectedRank = null; playing = false; animateStep = false; step = 0; previous = 0; picked = null; example = i;
    viewport?.scrollTo({left: 0, behavior: 'instant'});
  }
  function play() {
    if (playing) { playing = false; return; }
    if (step === last) select(example);
    playing = true;
  }
  $effect(() => {
    if (!playing) return;
    const next = step + 1;
    const timer = window.setTimeout(() => {
      move(next, false);
      if (next === last) playing = false;
    }, 1150);
    return () => clearTimeout(timer);
  });
</script>

{#snippet rareGlyph()}<svg class="glyph" viewBox="0 0 200 200" role="img" aria-label="汉字 U+20000"><path d={rareOutline} fill="currentColor" /></svg>{/snippet}

<svelte:window onpagehide={() => playing = false} />
<svelte:document onvisibilitychange={() => { if (document.hidden) playing = false; }} />
<figure class="studio" id="bpe-studio" aria-labelledby="bpe-title">
  <header>
    <div><span class="source">Qwen3 · BPE</span><h3 id="bpe-title">{bytes} 字节 <span>→</span> {sample.expected.length}&nbsp;token</h3></div>
    <div class="transport">
      <button class="play" type="button" onclick={play}>{playing ? 'Ⅱ 暂停' : step === last ? '↻ 重播' : '▶ 播放'}</button>
      <button type="button" disabled={step===0} onclick={() => move(step-1)} aria-label="上一步" title="上一步">←</button>
      <button type="button" disabled={step===last} onclick={() => move(step+1)} aria-label="下一步" title="下一步">下一步 →</button>
    </div>
    <div class="choices" role="group" aria-label="选择分词样本">
      {#each names as name, i}<button type="button" aria-pressed={example === i} onclick={() => select(i)}>{#if i === 2}{@render rareGlyph()} · U+20000{:else}{name}{/if}</button>{/each}
    </div>
  </header>
  <div class="paper">
    <div class="paper-head"><b>原文</b><span>{#each characters as c}<span class:lit={c.start < focus.end && c.end > focus.start}>{#if c.text === '𠀀'}{@render rareGlyph()}{:else}{c.text}{/if}</span>{/each}</span><small class="live-count">{#if picked}<span>ID {picked.id} · </span>{/if}{step===last ? "最终" : "当前"} · {frame.pieces.length} 段</small></div>
    <div class="canvas" bind:this={viewport} role="region" aria-label="合并树，完整例句可左右滚动" tabindex={example === 3 ? 0 : undefined}>
      <div class="sheet" style={'--natural:' + width * 1.10 + 'px;--minimum:' + (example === 3 ? width : bytes * 38 + 16) + 'px'}>
        <div class="pieces" class:moving={animateStep} style:margin-inline={margin/width*100+'%'} role="group" aria-label="当前切分，点片段查看真实词表编号">
          {#each frame.pieces as p (p.start)}
            <button type="button" style:left={p.start/bytes*100+'%'} style:width={'calc('+(p.end-p.start)/bytes*100+'% - 2px)'} style:--tone={tone(p)}
              aria-pressed={focus===p} title={'字节区间 ['+p.start+', '+p.end+') · ID '+p.id}
              onclick={() => { playing=false; picked=p; reveal(p,true); }}>{label(p.hex)}</button>
          {/each}
        </div>
        <svg viewBox={'0 0 ' + width + ' ' + height} role="img" aria-label={'已应用 ' + step + ' 条规则，当前 ' + frame.pieces.length + ' 个片段'}>
        {#each segmentStarts as p}<line class="boundary" x1={margin+p.start*grid} x2={margin+p.start*grid} y1="4" y2={height-4} />{/each}
        {#each characters as c}
          <g class="character">{#if c.text === '𠀀'}<path class="rare-letter" d={rareOutline} transform={'translate(' + (margin + (c.start+c.end)*grid/2 - 9) + ' 7) scale(.09)'} />{:else}<text x={margin + (c.start+c.end)*grid/2} y="24">{c.text}</text>{/if}
            <path d={'M' + (margin+c.start*grid+5) + ' 32v4h' + ((c.end-c.start)*grid-10) + 'v-4'} style:stroke={c.tone} /></g>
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
          {#key example + ':' + previous + ':' + step}
            {#each transitionNodes as p}{#each p.parents ?? [] as parent}
              <circle class="travel" r="3.6" fill={tone(parent)} use:travel={branch(parent, p, step < previous)} />
            {/each}{/each}
          {/key}
        {/if}
        </svg>
      </div>
    </div>
    <div class="key"><span><i></i>点片段查 ID</span>{#if options.length}<span><i class="dashed"></i>下一对 · 顺位 {fmt(options[0].rank+1)}</span>{/if}{#if example === 3}<span>竖虚线为预切分边界 · 可横向滚动</span>{/if}</div>
  </div>
  <div class="control">
    <label>规则 <strong>{step} / {last}</strong><input id="tb-step" type="range" min="0" max={last} value={step} aria-label="已应用的合并规则" aria-valuetext={'第 '+step+' 条，共 '+last+' 条'} oninput={e => move(+e.currentTarget.value,true,false)} /></label>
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
  {#key example}<Utf8Lens text={sample.text} pause={() => playing=false} />{/key}
  <div class="result">
    <div class="inspect"><b>{label(focus.hex)}</b> → ID <b>{focus.id}</b><span>字节区间 [{focus.start}, {focus.end})</span></div>
    <p class="status" aria-live={playing ? 'off' : 'polite'}>{notice}{step === last ? ' 已没有可用的相邻合并规则。' : ''}</p>
  </div>
  <figcaption>平均 {(bytes/frame.pieces.length).toFixed(1)} 字节／段 · 合并表前 {fmt(frame.rank+1)} 条 · {fmt(256+frame.rank+1)} 个普通词条（含 256 个字节）</figcaption>
</figure>

<style>
  .studio { margin: .8rem 0 2rem; overflow: hidden; color: var(--ink); background: var(--surface); border: 1px solid var(--rule); border-radius: var(--r-lg); font: .88rem/1.5 var(--font-ui); }
  header,.control,.result,figcaption { padding: 1rem clamp(.85rem, 2.3vw, 1.55rem); }
  header,.control,.paper-head,.key,.key span,.transport,.choices,.ends,.inspect { display: flex; align-items: center; }
  header,.control { justify-content: space-between; gap: .65rem 1rem; flex-wrap: wrap; }
  .studio h3 { font-size: 1.45rem; line-height: 1.35; margin: .12rem 0 0; }
  .source { color: var(--soft); font: .76rem var(--font-code); }
  .choices { flex-wrap: wrap; gap: 2px; padding: 3px; background: var(--wash); border-radius: .6rem; }
  button { font: inherit; color: var(--ink); cursor: pointer; }
  .choices button,.ends button { background: none; border: 0; padding: .3rem .6rem; border-radius: .4rem; }
  .choices button[aria-pressed=true] { background: var(--surface); color: var(--brand); box-shadow: inset 0 0 0 1px var(--rule); }
  .paper { border-block: 1px solid var(--line); background-color: var(--diagram-bg); background-image: radial-gradient(var(--grid-line) 1px,transparent 1px); background-size: 12px 12px; }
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
  @media(prefers-reduced-motion:no-preference) { .wire.new { animation: connect var(--dur-3) var(--ease-out); } @keyframes connect { from { stroke-dasharray: 1 100; } to { stroke-dasharray: 100 0; } } }
  .key { justify-content: center; gap: 1rem; padding: .4rem .6rem .8rem; color: var(--soft); font-size: .75rem; }
  .key span { gap: .35rem; } .key i { width: 12px; height: 9px; border: 1px solid var(--fig-ink); border-radius: 2px; } .key i.dashed { border-style: dashed; }

  .transport { gap: .35rem; }
  .transport button { min-height: 2.15rem; padding: .35rem .65rem; border: 1px solid var(--rule); border-radius: var(--r-sm); background: var(--surface); }
  .transport .play { min-width: 4.2rem; background: var(--brand); color: var(--surface); border-color: var(--brand); }
  button:disabled { opacity: .43; cursor: default; }
  button:hover:enabled { box-shadow: inset 0 0 0 1px var(--brand-line); }
  .control label { display: grid; grid-template-columns: auto auto; flex: 1 1 7rem; gap: .1rem .5rem; font-size: .75rem; color: var(--soft); }
  .control label strong { justify-self: end; font-variant-numeric: tabular-nums; }
  .control input { width: 100%; margin: 0; grid-column: 1/-1; accent-color: var(--brand); }
  .ends { gap: .1rem; } .ends button { color: var(--brand); font-size: .78rem; }
  .pieces { position:relative; height:2.15rem; margin-block:.65rem .42rem; }
  .pieces button { position:absolute; height:100%; border:1px solid color-mix(in srgb,var(--tone) 65%,var(--surface)); background:color-mix(in srgb,var(--tone) 12%,var(--surface)); color:var(--ink); border-radius:4px; padding:0 1px; font:600 .85rem var(--font-code); white-space:nowrap; }
  .pieces [aria-pressed=true] { border-color:var(--fig-ink); }
  @media(prefers-reduced-motion:no-preference) { .pieces.moving button { transition:width var(--dur-3) var(--ease-move); } }
  .inspect { gap: .3rem; color: var(--soft); font: .77rem var(--font-code); flex-wrap: wrap; } .inspect span { margin-inline-start: .5rem; }
  .studio .status { margin: .65rem 0 0; min-height: 1.5em; font-size: .86rem; }
  figcaption { border-top: 1px solid var(--line); background: var(--bg); font-size: .76rem; line-height: 1.65; color: var(--soft); }
  .studio h3 { font:600 clamp(1.25rem,2.1vw,1.8rem)/1.2 var(--font-display); font-variant-numeric:tabular-nums; }
  h3 span { font-weight:400; color:var(--soft); }
  header { padding-block:.85rem; }
  .control { background:var(--bg); border-block:1px solid var(--line); padding-block:.55rem; }
  .paper { border-top:0; }
  .live-count { margin-left:auto; white-space:nowrap; font:600 .84rem var(--font-code); }
  .paper-head { padding-right:1.4rem; }
  .rules { padding:.55rem clamp(.85rem,2vw,1.5rem); border-bottom:1px solid var(--line); }
  .rules summary { width:fit-content; cursor:pointer; color:var(--brand); font-weight:600; font-size:.8rem; }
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
  .paper-head > span { flex:1; }
  @media(max-width:45rem) {
    header { display:grid; grid-template-columns:1fr auto; align-items:center; gap:.4rem; }
    .choices { grid-column:1/-1; width:fit-content; }
    .transport { gap:.18rem; }
    .transport .play { min-width:0; }
    .transport button { padding:.3rem .35rem; font-size:.79rem; }
    .paper-head { padding:.55rem .85rem 0; }
    .choices button { padding:.35rem .47rem; }
    .control { display:flex; flex-wrap:wrap; }
    .control label { flex:1 1 4rem; }
    .ends { margin-inline-start:auto; }
  }
  @media(max-width:23rem) {
    .studio h3 { font-size:1.08rem; }
  }
</style>
