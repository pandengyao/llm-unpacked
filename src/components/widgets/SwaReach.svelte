<script lang="ts">
  // SWA：每层只看最近 W 个 token（含自己），最上面一层的最后一个词，经过 L 层接力，最远能摸到哪个输入 token。
  // 只改一个量：层数 L（滑块）。窗口 W 用上面的小按钮换，换了就是另一组示意。
  // 画法：横轴是输入位置（共 N 个），纵轴是层（下面是输入，上面是第 L 层）。
  // 从顶上的当前词往下画它的“可见锥”：在第 L−k 层的输出里，它能间接依赖的位置是 i − k(W−1) … i。
  // 远处放一个“关键词”，状态句说它在不在可见范围里。示意数据，位置和词都是虚构的。
  const N = 40, MAXL = 14;           // 14 层：三个窗口（3、4、6）都能拖到碰到关键词，W = 3 要 14 层
  const Ws = [3, 4, 6];
  let wi = $state(1);
  let W = $derived(Ws[wi]);
  let Lc = $state(1);
  let dragging = $state(false);
  const target = 12;                 // 关键词的位置（从 0 数），离当前词 N−1−12 = 27 个 token
  const last = N - 1;
  const dist = last - target;        // 27
  // 第 r 行（0 = 最上面的第 L 层输出，L = 输入）在锥里的最左位置
  const left = (depth: number) => Math.max(0, last - depth * (W - 1));
  // 理论范围 L(W−1)+1 不管序列从哪开始；这张图只有 N 个输入，实际覆盖不会超过 N
  let reach = $derived(Lc * (W - 1) + 1);
  let cover = $derived(Math.min(N, reach));
  let atStart = $derived(reach > N);
  let ok = $derived(reach > dist);
  let need = $derived(Math.ceil(dist / (W - 1)));

  const CX = 13, CY = 17, X0 = 70, Y0 = 18;
  const px = (i: number) => X0 + i * CX;
  // 行：layer = 0 是输入，layer = Lc 是最上面一层
  const rowY = (layer: number) => Y0 + (MAXL - layer) * CY;
  const H = Y0 + (MAXL + 1) * CY + 30;
  let bd = $derived(`M ${px(last - W + 1) + 1} ${rowY(Lc) - 3} v -4 H ${px(last) + CX - 1} v 4`);
</script>

<figure class="figure swa" class:dragging>
  <div class="figure-body">
    <div class="controls">
      <div class="slider">
        <label class="lab" for="swa-l">层数 <i>L</i></label>
        <input id="swa-l" type="range" min="1" max={MAXL} step="1" bind:value={Lc} aria-valuetext="{Lc} 层"
          onpointerdown={() => (dragging = true)} onpointerup={() => (dragging = false)} onkeydown={() => (dragging = true)} onkeyup={() => (dragging = false)} onblur={() => (dragging = false)} onpointercancel={() => (dragging = false)} onlostpointercapture={() => (dragging = false)} />
        <output class="num" for="swa-l">{Lc}</output>
      </div>
      <span class="ws" role="radiogroup" aria-label="窗口大小">
        <span class="wl">窗口 <i>W</i></span>
        {#each Ws as w, i}<button type="button" class="w-btn" role="radio" aria-checked={wi === i} onclick={() => (wi = i)}>{w}</button>{/each}
      </span>
    </div>

    <svg viewBox="0 0 {X0 + N * CX + 20} {H}" class="grid" role="img" aria-label="窗口 {W}、{Lc} 层时，最上面一层的最后一个词能依赖到 {cover} 个输入 token">
      {#each Array(MAXL + 1) as _, layer}
        {@const y = rowY(layer)}
        {@const active = layer <= Lc}
        {@const depth = Lc - layer}
        <text x={X0 - 10} y={y + CY / 2 + 5} class="rl" class:off={!active}>{layer === 0 ? '输入' : `第 ${layer} 层`}</text>
        {#each Array(N) as _, i}
          {@const inCone = active && i >= left(depth)}
          <rect x={px(i) + 1} y={y + 2} width={CX - 2} height={CY - 5} rx="2"
            class="c" class:on={inCone} class:top={active && layer === Lc && i === last} class:off={!active}
            class:tgt={i === target && layer === 0} class:miss={i === target && layer === 0 && !ok} />
        {/each}
      {/each}
      <!-- 窗口宽度的标尺：画在最上面一层，当前词往前 W 个 -->
      <path d={bd} style="d: path('{bd}')" class="brace" />
      <text x={px(last - W / 2 + 1)} y={rowY(Lc) - 10} class="bl">W = {W}</text>
      <text x={px(target) + CX / 2} y={rowY(0) + CY + 12} class="tl" class:miss-t={!ok}>关键词</text>
      <text x={px(last) + CX / 2} y={rowY(0) + CY + 12} class="tl">当前词</text>
      <text x={px(target) + CX / 2} y={rowY(0) + CY + 24} class="tl soft">相隔 {dist}</text>
    </svg>

    <div class="readout">
      <div class="stat">
        <span class="v num">{cover}</span>
        <span class="k">能依赖到几个输入 token（含自己）</span>
        <span class="k2">{#if atStart}理论范围 <i>L</i>(<i>W</i> − 1) + 1 = {reach}，这张图只有 {N} 个输入，已经碰到开头{:else}<i>L</i>(<i>W</i> − 1) + 1 = {Lc} × {W - 1} + 1{/if}</span>
      </div>
      <div class="stat">
        <span class="v num">{need}<small>层</small></span>
        <span class="k">窗口 {W} 时，碰到关键词要几层</span>
        <span class="k2">相隔 {dist} 个 token，每层最多往前多走 {W - 1} 个</span>
      </div>
      <div class="stat">
        <span class="v num">{W}</span>
        <span class="k">每层缓存最多存几个 token</span>
        <span class="k2">和层数、上下文长度都无关</span>
      </div>
      <p class="state" class:bad={!ok}>
        {#if Lc === 1}
          只有 1 层时，当前词只看得到最近 {W} 个 token，关键词在窗口外面，<span class="bad-t">完全看不到</span>。往右拖层数，看可见范围怎么一层层往前推。
        {:else if !ok}
          {Lc} 层：可见范围推到了前面 {reach - 1} 个 token，还差 {dist - reach + 1} 个才碰到关键词。每多一层，范围往前多走 {W - 1} 个。
        {:else}
          {Lc} 层：关键词进了可见范围。它没有被当前词直接看到，是一层层被中间的词转述过来的：每一层，范围里的每个词都先看过自己前面的 {W} 个。
        {/if}
      </p>
    </div>
  </div>
  <figcaption class="caption">
    示意：40 个位置、关键词的位置都是虚构的。每一行是一层的输出，实色格子是最上面一层的当前词能间接依赖到的位置（可见锥）。“能依赖到”只说明信息有一条路传得过来，不保证传过来以后还清楚。真实模型的数：gpt-oss-120b 的 18 个窗口层（W = 128）接力最远 2,287 个 token；Mistral 7B 32 层、W = 4096，约 13.1 万个（脚本 scripts/swa/swa_reach.py）。
  </figcaption>
</figure>

<style>
  .controls { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 0.8rem 2rem; }
  .slider { display: grid; grid-template-columns: auto 16rem 2rem; align-items: center; gap: 0.9rem; }
  .lab, .wl { font-size: 0.9rem; color: var(--soft); white-space: nowrap; }
  i { font-family: 'KaTeX_Math', serif; font-size: 1.08em; }
  .slider output { font-size: 1.15rem; font-weight: 650; color: var(--ink); text-align: right; }
  .ws { display: inline-flex; align-items: center; gap: 0.3rem; padding-left: 1.2rem; border-left: 1px solid var(--line); }
  .wl { margin-right: 0.3rem; }
  .w-btn { font: inherit; font-size: 0.82rem; min-height: 32px; min-width: 2.4rem; border: 1px solid var(--line); border-radius: var(--r-sm); background: none; color: var(--text); cursor: pointer; transition: background-color var(--dur-1) var(--ease-out), color var(--dur-1) var(--ease-out), border-color var(--dur-1) var(--ease-out); }
  .w-btn:hover { color: var(--ink); background: var(--wash); }
  .w-btn[aria-checked='true'] { color: var(--ink); background: var(--wash); border-color: var(--soft); }

  .grid { display: block; width: 100%; max-width: 44rem; margin: 1.2rem auto 0; height: auto; }
  .rl { font-family: var(--font-ui); font-size: 11.5px; fill: var(--fig-text); text-anchor: end; transition: opacity var(--dur-2) var(--ease-out); }
  .rl.off { opacity: 0.35; }
  .c { fill: var(--fig-fill); transition: fill var(--dur-2) var(--ease-out), opacity var(--dur-2) var(--ease-out); }
  .c.off { opacity: 0.35; }
  .c.on { fill: color-mix(in srgb, var(--fig-ink) 55%, var(--surface)); }
  .c.top { fill: var(--fig-ink); }
  .swa.dragging .c, .swa.dragging .rl { transition-duration: 0ms; }
  .c.tgt { stroke: var(--fig-ink); stroke-width: 1.5; }
  .c.miss { fill: color-mix(in srgb, var(--c-bad) 18%, var(--surface)); stroke: var(--c-bad); }
  .brace { fill: none; stroke: var(--fig-ink); stroke-width: 1.1; transition: d var(--dur-2) var(--ease-move); }
  .bl { font-family: var(--font-ui); font-size: 11.5px; fill: var(--ink); text-anchor: middle; }
  .tl { font-family: var(--font-ui); font-size: 11.5px; fill: var(--ink); text-anchor: middle; }
  .tl.soft { fill: var(--fig-text); }
  .tl.miss-t { fill: var(--c-bad-ink); }

  .readout { max-width: 44rem; margin: 1.1rem auto 0; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); column-gap: 1.5rem; row-gap: 0.6rem; align-items: start; }
  .stat { display: flex; flex-direction: column; }
  .v { font-size: 2.1rem; font-weight: 700; line-height: 1.1; color: var(--ink); letter-spacing: -0.02em; }
  .v small { font-size: 0.95rem; font-weight: 600; margin-left: 0.25rem; color: var(--soft); letter-spacing: 0; }
  .k { font-size: 0.78rem; color: var(--soft); margin-top: 0.3rem; }
  .k2 { font-size: 0.72rem; color: var(--soft); margin-top: 0.1rem; line-height: 1.5; min-height: calc(1.5em * 2); }
  .state { grid-column: 1 / -1; min-height: calc(1.7em * 2); margin: 0.2rem 0 0; font-family: var(--font-serif); font-size: 1rem; line-height: 1.7; color: var(--text); }
  .bad-t { color: var(--c-bad-ink); }
  @container (max-width: 26rem) {
    .slider { width: 100%; grid-template-columns: auto minmax(0, 1fr) auto; gap: 0.5rem; }
    .slider input { min-width: 0; }
  }
</style>
