<script lang="ts">
  // 把上下文拉长 s 倍时，四种做法分别怎么改 RoPE 每对维度的转速。
  // 设置取自 DeepSeek-V3 的 config：qk_rope_head_dim 64（32 对）、rope_theta 10,000、original_max_position_embeddings 4096。
  // 公式见 YaRN 论文（Peng 等，2023，arXiv:2309.00071，§3.1–3.3、附录 A.2），和 scripts/yarn/yarn_bands.py 一致。
  // YaRN 的过渡段按 DeepSeek-V3 的参考实现（Hugging Face 上 modeling_deepseek.py 的 DeepseekV3YarnRotaryEmbedding）：
  // 先由 β、α 圈数反求维度下标边界（下取整、上取整），再在维度下标上线性过渡。论文 §3.2 式 11 是按圈数 r 线性过渡，过渡段的数值不同。
  // 每根柱子是一对维度，高度是“在目标长度里一共转了几圈”（对数刻度）；短横线是训练长度 4096 里转了几圈。
  // 训练里没转满一圈的那几对，目标长度里转过的角度一旦超过训练时的最大角度，就是模型没见过的角度，画成失败红。
  const B = 1e4, D = 64, L = 4096, N = D / 2;
  const idx = Array.from({ length: N }, (_, i) => i);
  const th = idx.map((i) => B ** (-2 * i / D));
  const r = th.map((x) => (L * x) / (2 * Math.PI));
  const stops = [1, 2, 4, 8, 16, 32, 40, 64];
  let si = $state(5);
  let s = $derived(stops[si]);
  type M = 'none' | 'pi' | 'ntk' | 'yarn';
  let method: M = $state('none');
  let dragging = $state(false);
  const methods: { id: M; label: string }[] = [
    { id: 'none', label: '什么都不改' },
    { id: 'pi', label: 'PI：全部放慢' },
    { id: 'ntk', label: 'NTK-aware：改 base' },
    { id: 'yarn', label: 'YaRN：分频段' },
  ];
  const ALPHA = 1, BETA = 32;
  // 训练长度里转 rot 圈的那对维度的下标（可以是小数），同 yarn_find_correction_dim
  const dimOf = (rot: number) => (D * Math.log(L / (rot * 2 * Math.PI))) / (2 * Math.log(B));
  const LOW = Math.max(Math.floor(dimOf(BETA)), 0), HIGH = Math.min(Math.ceil(dimOf(ALPHA)), D - 1);
  // 0：保持原速；1：放慢 s 倍
  const ramp = idx.map((i) => Math.min(1, Math.max(0, (i - LOW) / (HIGH - LOW))));
  function speeds(m: M, s: number) {
    if (m === 'none') return th;
    if (m === 'pi') return th.map((x) => x / s);
    if (m === 'ntk') { const b2 = B * s ** (D / (D - 2)); return idx.map((i) => b2 ** (-2 * i / D)); }
    return th.map((x, i) => ramp[i] * (x / s) + (1 - ramp[i]) * x);
  }
  let h = $derived(speeds(method, s));
  let turns = $derived(h.map((x) => (s * L * x) / (2 * Math.PI)));
  let ood = $derived(idx.map((i) => r[i] < 1 && turns[i] > r[i] * (1 + 1e-9)));
  let nOod = $derived(ood.filter(Boolean).length);
  // 训练里没转满一圈的那几对，目标长度里转过的角度最多是训练时最大角度的几倍
  let over = $derived(Math.max(...idx.filter((i) => r[i] < 1).map((i) => turns[i] / r[i])));
  let fastRatio = $derived(h[0] / th[0]);
  let temp = $derived(method === 'yarn' ? (0.1 * Math.log(s) + 1) ** 2 : 1);

  // 图：对数刻度 0.01 圈到 10 万圈
  const W = 620, H = 250, X0 = 52, X1 = 600, Y0 = 18, Y1 = 200;
  const LO = -2, HI = 5;
  const ly = (v: number) => Y1 - ((Math.log10(Math.max(v, 10 ** LO)) - LO) / (HI - LO)) * (Y1 - Y0);
  const bw = (X1 - X0) / N;
  const bx = (i: number) => X0 + i * bw;
  const gridV = [0.01, 0.1, 1, 10, 100, 1000, 1e4, 1e5];
  const gl = (v: number) => (v >= 1e4 ? `${v / 1e4} 万` : v < 1 ? String(v) : String(v));
  // YaRN 的三个频段分界：r = 32 和 r = 1
  const cut32 = r.findIndex((x) => x <= BETA);
  const cut1 = r.findIndex((x) => x < ALPHA);
  const fmt = (x: number) => (x >= 0.995 ? '1' : x >= 0.1 ? x.toFixed(2) : x.toFixed(3));
  const sk = (n: number) => (n * L >= 1024 * 1024 ? `${(n * L) / (1024 * 1024)}M` : `${(n * L) / 1024}K`);
</script>

<figure class="figure yarn" class:dragging>
  <div class="figure-body">
    <div class="modes" role="radiogroup" aria-label="拉长上下文时怎么改 RoPE">
      {#each methods as m}<button type="button" class="chip-btn" role="radio" aria-checked={method === m.id} onclick={() => (method = m.id)}>{m.label}</button>{/each}
    </div>
    <div class="slider">
      <label class="lab" for="yb-s">扩展倍数 <i>s</i></label>
      <div class="track-wrap">
        <input id="yb-s" type="range" min="0" max={stops.length - 1} step="1" bind:value={si} aria-valuetext="{s} 倍，{sk(s)}"
          onpointerdown={() => (dragging = true)} onpointerup={() => (dragging = false)} onkeydown={() => (dragging = true)} onkeyup={() => (dragging = false)} onblur={() => (dragging = false)} onpointercancel={() => (dragging = false)} />
        <div class="ticks" aria-hidden="true">{#each stops as v, i}<span class:on={i === si} style="left: {(i / (stops.length - 1)) * 100}%">{v}</span>{/each}</div>
      </div>
      <output class="num">{sk(s)}</output>
    </div>

    <svg viewBox="0 0 {W} {H}" role="img" aria-label="32 对维度在 {sk(s)} 长度里转了几圈；训练里没转满一圈的 9 对中，{nOod} 对超出了训练时的角度范围">
      {#each gridV as g}
        <line x1={X0} x2={X1} y1={ly(g)} y2={ly(g)} class="grid" class:one={g === 1} />
        <text x={X0 - 6} y={ly(g) + 3.5} class="gt">{gl(g)}</text>
      {/each}
      <text x={X0 + 4} y={Y0 - 6} class="gt" style="text-anchor: start">圈数（对数刻度）</text>
      <!-- YaRN 的三个频段：只在选中 YaRN 时显示，其余时候占位但透明 -->
      <g class="bands" class:on={method === 'yarn'}>
        <line x1={bx(cut32)} x2={bx(cut32)} y1={Y0} y2={Y1} class="cut" />
        <line x1={bx(cut1)} x2={bx(cut1)} y1={Y0} y2={Y1} class="cut" />
        <text x={(X0 + bx(cut32)) / 2} y={Y0 + 10} class="bt">训练里转 32 圈以上：不动</text>
        <text x={(bx(cut32) + bx(cut1)) / 2} y={Y0 + 10} class="bt">过渡</text>
        <text x={(bx(cut1) + X1) / 2} y={Y0 + 10} class="bt">不满 1 圈：放慢 s 倍</text>
      </g>
      {#each idx as i}
        <rect x={bx(i) + 2} width={bw - 4} y={ly(turns[i])} height={Math.max(Y1 - ly(turns[i]), 0)} class="bar" class:bad={ood[i]} rx="1.5" />
        <line x1={bx(i) + 1} x2={bx(i) + bw - 1} y1={ly(r[i])} y2={ly(r[i])} class="train" />
      {/each}
      <text x={X0} y={Y1 + 18} class="ax">第 0 对（转得最快）</text>
      <text x={X1} y={Y1 + 18} class="ax end">第 31 对（转得最慢）</text>
      <line x1={X0 + 150} x2={X0 + 170} y1={Y1 + 36} y2={Y1 + 36} class="train" /><text x={X0 + 176} y={Y1 + 40} class="ax">训练长度 4K 里转的圈数</text>
      <rect x={X0 + 330} y={Y1 + 30} width="12" height="12" class="bar" rx="1.5" /><text x={X0 + 348} y={Y1 + 40} class="ax">{sk(s)} 里转的圈数</text>
    </svg>

    <div class="readout">
      <div class="stat">
        <span class="v num" class:bad={nOod > 0}>{nOod} 对</span>
        <span class="k">低频 9 对里，越过原角度范围的</span>
        <span class="k2">{nOod > 0 ? `即训练里没转满一圈的那些；最远转到训练时最大角度的 ${over < 10 ? over.toFixed(1) : Math.round(over)} 倍` : '训练里没转满一圈的这 9 对，角度都没超出训练时的范围'}</span>
      </div>
      <div class="stat">
        <span class="v num" class:bad={fastRatio < 0.5}>{fmt(fastRatio)} 倍</span>
        <span class="k">最快一对的转速，相对原来</span>
        <span class="k2">相邻两个词靠它分辨，变慢就挤在一起</span>
      </div>
      <div class="stat">
        <span class="v num">{temp === 1 ? '不变' : `× ${temp.toFixed(2)}`}</span>
        <span class="k">注意力分数整体乘多少</span>
        <span class="k2">YaRN 的温度：(0.1 ln s + 1)²</span>
      </div>
      <p class="state" class:bad={nOod > 0 || fastRatio < 0.5} class:good={nOod === 0 && fastRatio >= 0.5 && s > 1}>
        {#if s === 1}
          倍数是 1：没有拉长，四种做法都和原来一样。往右拖。
        {:else if method === 'none'}
          直接读 {sk(s)}：慢的 9 对在训练里连一圈都没转完，现在转过的角度是训练时最大角度的 {s} 倍，模型没见过。
        {:else if method === 'pi'}
          所有位置编号除以 {s}：没有一对转出训练范围，但最快那一对也慢了 {s} 倍，相邻两个词只差 {th[0] / s < 0.1 ? (th[0] / s).toFixed(3) : (th[0] / s).toFixed(2)} 弧度，近处挤在一起。
        {:else if method === 'ntk'}
          把 base 调大：快的维度几乎不动，最慢一对正好放慢 {s} 倍，不越界；可没转满一圈的其余 {nOod} 对放慢得不到 {s} 倍，仍然转出了训练范围，最远到训练时最大角度的 {over.toFixed(1)} 倍。
        {:else}
          转得快的不动，不满一圈的放慢 {s} 倍，中间逐渐放慢：这 9 对低频维度都没超出原来的角度范围，最快的那些维度保持原速。另外分数乘 {temp.toFixed(2)}，补偿变长后注意力变平。
        {/if}
      </p>
    </div>
  </div>
  <figcaption class="caption">
    设置取自 DeepSeek-V3 的 config.json：RoPE 部分每头 64 维（32 对），rope_theta 10,000，训练长度 4096（original_max_position_embeddings）。YaRN 的分界取 α = 1、β = 32（DeepSeek-V3 技术报告 §4.3 和 config 的 beta_slow、beta_fast），过渡段照 DeepSeek-V3 的参考实现（modeling_deepseek.py）：由两个圈数反求维度下标的边界并取整，在维度下标上线性过渡；YaRN 论文 §3.2 式 11 写的是按圈数线性过渡，过渡段的转速和这里不同。“超出原角度范围”只检查训练里没转满一圈的 9 对：目标长度里转过的角度是否超过训练时的最大角度。它不检查各维度角度的组合、也不代表模型在这个长度上的实测效果。
  </figcaption>
</figure>

<style>
  .modes { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.35rem; margin-bottom: 0.9rem; }
  .slider { max-width: 38rem; margin: 0 auto; display: grid; grid-template-columns: auto 1fr 3.4rem; gap: 1rem; align-items: start; }
  .slider .lab, .slider output { line-height: 36px; }
  .lab { font-size: 0.9rem; color: var(--soft); white-space: nowrap; }
  i { font-family: 'KaTeX_Math', serif; }
  .slider output { font-size: 1.1rem; font-weight: 650; color: var(--ink); text-align: right; }
  .track-wrap { position: relative; padding-bottom: 1.5rem; }
  .track-wrap input { width: 100%; }
  .ticks { position: absolute; left: 9px; right: 9px; top: 34px; }
  .ticks span { position: absolute; transform: translateX(-50%); font-size: 0.7rem; color: var(--soft); font-variant-numeric: tabular-nums; }
  .ticks span.on { color: var(--ink); }
  svg { display: block; width: 100%; max-width: 46rem; margin: 0.4rem auto 0; overflow: visible; }
  .grid { stroke: var(--fig-fill); stroke-width: 1; }
  .grid.one { stroke: var(--fig-line); }
  .gt { font-size: 10.5px; fill: var(--fig-text); text-anchor: end; font-variant-numeric: tabular-nums; }
  .ax { font-size: 11px; fill: var(--fig-text); }
  .ax.end { text-anchor: end; }
  .bar { fill: color-mix(in srgb, var(--fig-ink) 32%, var(--surface)); transition: y var(--dur-3) var(--ease-move), height var(--dur-3) var(--ease-move), fill var(--dur-2) var(--ease-out), stroke var(--dur-2) var(--ease-out); stroke: transparent; stroke-width: 1.5; }
  .bar.bad { fill: color-mix(in srgb, var(--c-bad) 18%, var(--surface)); stroke: var(--c-bad); }
  .yarn.dragging .bar { transition-duration: 0ms; }
  .train { stroke: var(--fig-ink); stroke-width: 2; }
  .bands { opacity: 0; transition: opacity var(--dur-2) var(--ease-out); }
  .bands.on { opacity: 1; }
  .cut { stroke: var(--fig-soft); stroke-dasharray: 3 3; }
  .bt { font-size: 10.5px; fill: var(--fig-text); text-anchor: middle; }

  .readout { max-width: 46rem; margin: 1rem auto 0; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); column-gap: 1.8rem; row-gap: 0.5rem; }
  .stat { display: flex; flex-direction: column; }
  .v { font-size: 2.1rem; font-weight: 700; line-height: 1.1; color: var(--ink); letter-spacing: -0.02em; white-space: nowrap; transition: color var(--dur-2) var(--ease-out); }
  .v.bad { color: var(--c-bad-ink); }
  .k { font-size: 0.78rem; color: var(--soft); margin-top: 0.3rem; }
  .k2 { font-size: 0.72rem; color: var(--soft); margin-top: 0.1rem; min-height: 2.6em; }
  .state { grid-column: 1 / -1; min-height: calc(1.7em * 2); margin: 0.2rem 0 0; font-family: var(--font-serif); font-size: 1rem; line-height: 1.7; color: var(--text); }
  .state.bad { color: var(--c-bad-ink); }
  .state.good { color: var(--c-value-ink); }
</style>
