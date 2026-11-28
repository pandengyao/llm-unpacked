<script lang="ts">
  // 为什么 attention 要除以 √d：
  // q·k 是 d 项乘积之和，方差是 d，典型大小是 √d。不缩放时维度越大，分数差距越大，
  // softmax 越接近只选一个词，梯度接近 0。
  //
  // 两种分数来源：
  // - 示例 A/B/C：固定一组分数的相对大小 z，不缩放时的分数是 z·√d。排名和形状不变，只有差距在变，
  //   适合先看清“维度一大 softmax 就塌”。
  // - 随机向量：每个维度真的生成一组 q、k（每个分量均值 0、方差 1），分数是真实点积。
  //   读者能自己看到点积的大小按 √d 增长，除以 √d 后起伏大致稳定，但不会完全一样。

  const stops = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
  let step = $state(2);             // 默认 d = 4
  let d = $derived(stops[step]);
  let mode: 'none' | 'sqrt' | 'd' = $state('none');
  let dragging = $state(false); // 拖滑块时柱子直接跟手，不追
  let seed = $state(0);
  const N = 8;
  // “我昨天在书店买了一本小说”按 Qwen3 的切法正好 8 个 token，最后一个“小说”就是当前词自己
  const words = ['我', '昨天', '在', '书店', '买', '了一', '本', '小说'];

  // 每组都是均值约 0、标准差约 1 的分数（相当于 q·k/√d），最高分落在不同的词上。示例 A 是正文讲解用的那组。
  const sets = [
    [0.35, 0.95, -0.4, 0.55, 0.1, -1.15, -0.75, 1.35],
    [-0.6, 0.2, 1.3, -1.0, 0.75, 0.4, -0.25, -0.8],
    [0.9, -0.3, -1.2, 1.45, 0.05, -0.55, 0.6, -0.95],
  ];
  let z = $derived(sets[Math.min(seed, 2)]);
  let random = $derived(seed === 3);

  // 固定种子的随机数：同一个维度每次看到的向量一样，换维度就换一组
  function rng(s0: number) { let s = s0; return () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; }; }
  function gauss(r: () => number) { const u = Math.max(r(), 1e-12), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  // 先生成一组 1024 维的 q 和 8 个 k，维度为 d 时只取前 d 个分量。
  // 拖大 d 只是多加几项，柱子连续变化，最高的词不会乱跳。“换一组”换一套新的随机数。
  // 默认用第 19 组：挑过的典型样本（不缩放时 64 维以上都饱和，除以 √d 后各个维度都正常）
  let draw = $state(19);
  let vecs = $derived.by(() => {
    const r = rng(7919 * draw + 17);
    const q = Array.from({ length: 1024 }, () => gauss(r));
    const ks = Array.from({ length: N }, () => Array.from({ length: 1024 }, () => gauss(r)));
    return { q, ks };
  });
  let randomRaw = $derived(vecs.ks.map((k) => { let t = 0; for (let i = 0; i < d; i++) t += vecs.q[i] * k[i]; return t; }));
  // 另外固定一批 200 组向量（同样取前 d 维），统计有多少组的读数低于 10%。“换一组”只换主图那一组，这批不变。
  let batchVecs = (() => {
    const r = rng(104729);
    return Array.from({ length: 200 }, () => ({ q: Array.from({ length: 1024 }, () => gauss(r)), ks: Array.from({ length: N }, () => Array.from({ length: 1024 }, () => gauss(r))) }));
  })();
  let batch = $derived.by(() => {
    let bad = 0, badScaled = 0;
    for (const { q, ks } of batchVecs) {
      const sc = ks.map((k) => { let x = 0; for (let i = 0; i < d; i++) x += q[i] * k[i]; return x; });
      const sens = (v: number[]) => { const m = Math.max(...v), e = v.map((x) => Math.exp(x - m)), z = e.reduce((a, b) => a + b, 0); return Math.max(...e.map((x) => (x / z) * (1 - x / z))) / 0.25; };
      if (sens(sc) < 0.1) bad++;
      if (sens(sc.map((x) => x / Math.sqrt(d))) < 0.1) badScaled++;
    }
    return { bad, badScaled };
  });

  let raw = $derived(random ? randomRaw : z.map((x) => x * Math.sqrt(d)));  // 不缩放时的 q·k
  let spread = $derived(Math.sqrt(raw.reduce((a, x) => a + x * x, 0) / N));  // 原始点积的典型大小
  let divisor = $derived(mode === 'sqrt' ? Math.sqrt(d) : mode === 'd' ? d : 1);
  let scores = $derived(raw.map((x) => x / divisor));
  let probs = $derived.by(() => {
    const m = Math.max(...scores);
    const e = scores.map((x) => Math.exp(x - m));
    const t = e.reduce((a, b) => a + b, 0);
    return e.map((x) => x / t);
  });
  let top = $derived(probs.indexOf(Math.max(...probs)));
  let maxP = $derived(probs[top]);
  let minP = $derived(Math.min(...probs));
  // 权重对自身分数的敏感度：softmax 雅可比矩阵对角线 p(1−p) 的最大值，
  // 最大 0.25（某个词的权重正好是 50% 时），显示成相对这个上限的百分比。
  // 它不是完整的训练梯度（完整的还有交叉项），只用来说明 softmax 饱和到什么程度。
  let sens = $derived(Math.max(...probs.map((p) => p * (1 - p))));
  let sensPct = $derived(sens / 0.25);
  // 分档：权重几乎不跟着动 → 学不动；最大权重接近平均分 1/8 → 太平均；介于中间 → 开始变迟钝
  // “太平均”看送进 softmax 的分数本身有多大：均方根低于 0.3，分数都挤在 0 附近
  let scoreRms = $derived(Math.sqrt(scores.reduce((a, x) => a + x * x, 0) / N));
  let state = $derived(sensPct < 0.1 ? 'collapse' : scoreRms < 0.3 ? 'flat' : sensPct < 0.3 ? 'dull' : 'ok');
  let atEnd = $derived(step === stops.length - 1);
  const pct = (x: number) => (x * 100 < 0.1 && x > 0 ? '<0.1' : (x * 100).toFixed(1));
  // 分数很小时多保留几位，避免 0.0 和 -0.0
  const num = (x: number) => { const a = Math.abs(x); const t = a >= 10 ? x.toFixed(0) : a >= 1 ? x.toFixed(1) : a >= 0.1 ? x.toFixed(2) : x.toFixed(3); return t.replace(/^-0(\.0+)?$/, '0'); };
  let captionMode = $derived({
    none: random ? '这里固定同一组向量，每往右一格，参与点积的分量多一倍，新加的分量可能换掉得分最高的词。单个样本可能变尖，也可能变平；√d 描述的是很多样本的平均尺度。' : '不缩放时，原始点积随维度按 √d 变大。',
    sqrt: random ? '除以 √d 抵消了这份变大，拖动滑块时权重的起伏大致稳定。' : '示例里分数正好按 √d 变大，除以 √d 后完全抵消，所以拖动时不变；切到“随机向量”看真实点积。',
    d: '除以 d 缩过了头，维度越大，分数越挤在 0 附近。',
  });

  const modes = [
    { id: 'none', label: '不缩放', sqrt: false },
    { id: 'sqrt', label: '除以 √d', sqrt: true },
    { id: 'd', label: '除以 d', sqrt: false },
  ] as const;
  const formula = { none: 'q·k', sqrt: 'q·k / √d', d: 'q·k / d' } as const;
  const sq = '<span class="sqrt"><span class="sqrt-sign">√</span><span class="sqrt-arg">d</span></span>';
</script>

<figure class="figure sm" class:dragging>
  <div class="figure-body">
  <div class="controls">
    <div class="slider">
      <label class="lab" for="sd-d">维度 <i>d</i></label>
      <div class="track-wrap">
        <input id="sd-d" type="range" min="0" max={stops.length - 1} step="1" bind:value={step} aria-valuetext="{d} 维"
          onpointerdown={() => (dragging = true)} onpointerup={() => (dragging = false)} onkeydown={() => (dragging = true)} onkeyup={() => (dragging = false)} onblur={() => (dragging = false)} onpointercancel={() => (dragging = false)} onlostpointercapture={() => (dragging = false)} />
        <div class="ticks" aria-hidden="true">
          {#each stops as v, i}<span class:on={i === step} class:real={v >= 64 && v <= 256} style="left: {(i / (stops.length - 1)) * 100}%">{v}</span>{/each}
        </div>
        <div class="real-band" aria-hidden="true" style="--from: {6 / (stops.length - 1)}; --to: {8 / (stops.length - 1)}"><span>常见的每头维度</span></div>
      </div>
      <output class="num" for="sd-d">{d}</output>
    </div>
    <div class="modes" role="radiogroup" aria-label="分数怎么缩放">
      {#each modes as m}
        <button type="button" class="chip-btn" role="radio" aria-checked={mode === m.id} onclick={() => (mode = m.id)}>{#if m.sqrt}除以 <span class="sqrt"><span class="sqrt-sign">√</span><span class="sqrt-arg">d</span></span>{:else}{m.label}{/if}</button>
      {/each}
      <span class="ex" role="group" aria-label="分数来源">
        {#each sets as _, i}<button type="button" class="ex-btn" aria-pressed={seed === i} onclick={() => (seed = i)}>示例 {'ABC'[i]}</button>{/each}
        <button type="button" class="ex-btn" aria-pressed={seed === 3} onclick={() => (seed = 3)} title={draw === 19 ? '第一组是预选的典型样本' : undefined}>随机向量</button>
        <button type="button" class="ex-btn swap" class:on={random} tabindex={random ? 0 : -1} aria-hidden={!random} onclick={() => draw++}>换一组随机样本</button>
      </span>
    </div>
  </div>

  <div class="chart" role="img" aria-label="当前词对前面 8 个词的注意力权重，最大的一个是 {pct(maxP)}%">
    {#each probs as p, i}
      <div class="col">
        <div class="track">
          <span class="pct num" class:peak={i === top} style="bottom: calc({Math.max(p * 100, 0.8)}% + 6px)">{pct(p)}%</span>
          <div class="bar" class:peak={i === top} class:bad={state === 'collapse' && i === top} style="height: {Math.max(p * 100, 0.8)}%"></div>
        </div>
        <span class="word">{words[i]}</span>
        <span class="score num">{num(scores[i])}</span>
      </div>
    {/each}
  </div>

  <div class="readout">
    <div class="stat">
      <span class="v num" class:bad={state === 'collapse'}>{pct(maxP)}%</span>
      <span class="k">最大的权重</span>
      <span class="k2">8 个词平分是 12.5%</span>
    </div>
    <div class="stat">
      <span class="v num" class:bad={sensPct < 0.1}>{(sensPct * 100).toFixed(sensPct < 0.1 ? 1 : 0)}%</span>
      <span class="k">权重对分数的敏感度</span>
      <span class="k2">不必到 100%；本演示把 10% 以下算作饱和</span>
    </div>
    <p class="state" class:bad={state !== 'ok'} class:good={state === 'ok' && mode === 'sqrt'}>
      {#if state === 'collapse'}
        几乎全部注意力都给了“{words[top]}”，softmax 已经饱和：分数变一点，权重几乎不动。
      {:else if state === 'flat'}
        权重在 {pct(minP)}% 到 {pct(maxP)}% 之间，几乎一样平均，开局分不出哪个词更重要；softmax 没有饱和，模型可以把 q、k 学大。
      {:else if state === 'dull'}
        权重开始集中到“{words[top]}”上，分数变一点，权重已经不太跟着动了。
      {:else if mode === 'none' && !atEnd && !random}
        权重有高有低，分数变一点，权重也会跟着变。维度变大时分数差距也会变大，继续往右拖试试。
      {:else}
        权重有高有低，分数变一点，权重也会跟着变。
      {/if}
    </p>
    <p class="mode-note">{@html captionMode[mode].replaceAll('√d', sq)}</p>
    <p class="batch" class:on={random} aria-hidden={!random}>这一组 8 个原始点积的均方根约 <b class="num">{spread.toFixed(1)}</b>，{@html sq} = <b class="num">{Math.sqrt(d).toFixed(1)}</b>。另一批固定的 200 组里，不缩放时有 <b class="num">{batch.bad}</b> 组低于 10%，除以 {@html sq} 后有 <b class="num">{batch.badScaled}</b> 组。</p>
  </div>
  </div>

  <figcaption class="caption">
    当前词是“小说”，最后一根柱子是它自己。每个词下方的小数字是送进 softmax 的分数。示例 A、B、C 只换各个词的分数；“随机向量”用真的随机向量算点积：第一组是为了便于观察预选的典型样本，“换一组随机样本”换一套新的随机数；下面 200 组的统计用的是另一批固定样本。
  </figcaption>
</figure>

<style>
  .chart { display: grid; grid-template-columns: repeat(8, 1fr); gap: 1rem; max-width: 52rem; margin: 0.5rem auto 0; }
  .col { display: flex; flex-direction: column; align-items: center; min-width: 0; }
  /* 柱子和它上面的百分比用同一个时长和曲线，一起到新位置；拖滑块时都直接跟手 */
  .pct { position: absolute; left: 0; right: 0; text-align: center; font-size: 0.78rem; color: var(--soft); transition: color var(--dur-2) var(--ease-out), bottom var(--dur-3) var(--ease-move); }
  .pct.peak { color: var(--ink); font-weight: 650; }
  .track { position: relative; width: 100%; height: 11rem; display: flex; align-items: flex-end; margin-top: 1.3rem; }
  .bar {
    width: 100%;
    background: color-mix(in srgb, var(--fig-ink) 22%, var(--surface));
    border-radius: 6px 6px 2px 2px;
    transition: height var(--dur-3) var(--ease-move), background-color var(--dur-2) var(--ease-out), box-shadow var(--dur-2) var(--ease-out);
  }
  .sm.dragging .bar, .sm.dragging .pct { transition-duration: 0ms; }
  .bar.peak { background: var(--fig-ink); }
  :global([data-theme='dark']) .bar.peak { background: color-mix(in srgb, var(--fig-ink) 78%, var(--surface)); }
  /* 饱和：浅红底加红描边（和其他图的“失败”一致），色弱也能靠描边认出来 */
  .bar.bad { background: color-mix(in srgb, var(--c-bad) 18%, var(--surface)); box-shadow: inset 0 0 0 1.5px var(--c-bad); }
  .word { font-family: var(--font-serif); font-size: 1.05rem; color: var(--ink); margin-top: 0.7rem; white-space: nowrap; }
  .score { font-size: 0.74rem; color: var(--soft); margin-top: 0.1rem; }

  .controls { max-width: 40rem; margin: 0 auto; display: flex; flex-direction: column; align-items: center; gap: 0.9rem; }
  .slider { width: 100%; display: grid; grid-template-columns: auto 1fr 3.5rem; align-items: start; gap: 1rem; }
  .slider .lab, .slider output { line-height: 36px; }
  .track-wrap { position: relative; padding-bottom: 2.4rem; }
  .track-wrap input { width: 100%; position: relative; z-index: 1; }
  .ticks { position: absolute; left: 9px; right: 9px; top: 34px; height: 1rem; }
  .ticks span { position: absolute; transform: translateX(-50%); font-size: 0.7rem; color: var(--soft); font-variant-numeric: tabular-nums; }
  .ticks span.on { color: var(--ink); font-weight: 650; }
  .real-band { position: absolute; top: 3.2rem; height: 0; left: calc(9px + (100% - 18px) * var(--from)); width: calc((100% - 18px) * (var(--to) - var(--from))); border-top: 2px solid var(--line); }
  .real-band span { position: absolute; left: 50%; top: 0.15rem; transform: translateX(-50%); white-space: nowrap; font-size: 0.7rem; color: var(--soft); }
  .lab { font-size: 0.9rem; color: var(--soft); white-space: nowrap; }
  .slider output { font-size: 1.15rem; font-weight: 650; color: var(--ink); text-align: right; }
  i { font-family: 'KaTeX_Math', serif; font-size: 1.08em; }
  .modes { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 0.4rem; }
  .ex { display: inline-flex; gap: 0.3rem; margin-left: 0.6rem; padding-left: 0.9rem; border-left: 1px solid var(--line); }
  .ex-btn { font: inherit; font-size: 0.8rem; min-height: 32px; padding: 0 0.55rem; border: 1px solid var(--line); border-radius: var(--r-sm); background: none; color: var(--text); cursor: pointer; transition: background-color var(--dur-1) var(--ease-out), color var(--dur-1) var(--ease-out), opacity var(--dur-1) var(--ease-out), transform var(--dur-1) var(--ease-out); }
  .ex-btn:active { transform: scale(0.97); }
  /* “换一组”只在随机向量时可用：一直占着位置，只淡入淡出，旁边的按钮不挪 */
  .ex-btn.swap { opacity: 0; pointer-events: none; }
  .ex-btn.swap.on { opacity: 1; pointer-events: auto; }
  .ex-btn:hover { color: var(--ink); background: var(--wash); }
  .ex-btn[aria-pressed='true'] { color: var(--ink); background: var(--wash); border-color: var(--soft); }

  .readout { max-width: 46rem; margin: 1.25rem auto 0; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); column-gap: 2.5rem; row-gap: 0.6rem; align-items: start; }
  .stat { display: flex; flex-direction: column; }
  .v { font-size: 2.1rem; font-weight: 700; line-height: 1.1; color: var(--ink); letter-spacing: -0.02em; transition: color var(--dur-2) var(--ease-out); }
  .v.bad { color: var(--c-bad-ink); }
  .k { font-size: 0.78rem; color: var(--soft); margin-top: 0.3rem; }
  .k2 { font-size: 0.72rem; color: var(--soft); margin-top: 0.1rem; }
  .state { grid-column: 1 / -1; min-height: calc(1.7em * 2); margin: 0; font-family: var(--font-serif); font-size: 1rem; line-height: 1.7; color: var(--text); }
  .state.bad { color: var(--c-bad-ink); }
  .state.good { color: var(--c-value-ink); }
  .mode-note { grid-column: 1 / -1; height: calc(1.6em * 2); margin: 0; font-size: 0.86rem; line-height: 1.6; color: var(--soft); }
  .batch { opacity: 0; transition: opacity var(--dur-2) var(--ease-out); }
  .batch.on { opacity: 1; }
  .batch { grid-column: 1 / -1; min-height: calc(1.6em * 2); margin: 0; font-size: 0.82rem; line-height: 1.6; color: var(--soft); }
  .batch b { color: var(--ink); font-weight: 650; }
  @container (max-width: 34rem) {
    .mode-note { height: auto; min-height: calc(1.6em * 2); }
  }
  @container (max-width: 26rem) {
    .chart { grid-template-columns: repeat(8, minmax(0, 1fr)); gap: 0.25rem; }
    .word { font-size: 0.86rem; }
  }
</style>
