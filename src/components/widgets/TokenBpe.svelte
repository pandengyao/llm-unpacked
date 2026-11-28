<script lang="ts">
  // 从字节开始，一步一步合并，看同一句话怎么被切成 token。
  // 数据是真的：Qwen3 的 tokenizer.json（和 Qwen3-0.6B-Base 同一份），151,643 个词条 = 256 个字节 + 151,387 次合并。
  // 这句话只用到其中 44 条合并规则，按它们在合并表里的真实名次（rank）排好，由 scripts/tokenizer/bpe_ladder.py 导出。
  // 合并过程就是 BPE 本身：每次在全句里找名次最靠前、又能合的一对，合起来。
  import data from './token-bpe.json';

  const merges = data.merges as [string, string, number][];
  const rank = new Map<string, number>();
  for (const [l, r, k] of merges) rank.set(l + '|' + r, k);

  // 这句话用到的不同名次，从小到大
  // 每条规则保留原始的左右两段，状态句直接用它们，不从拼接结果反推分界
  const steps: { rank: number; left: string; right: string }[] = [...new Set(merges.map((m) => m[2]))]
    .sort((a, b) => a - b)
    .map((k) => {
      const m = merges.find((x) => x[2] === k)!;
      return { rank: k, left: m[0], right: m[1] };
    });
  const total = steps.length;

  const toBytes = (h: string) => new Uint8Array((h.match(/../g) ?? []).map((x) => parseInt(x, 16)));
  const utf8 = (h: string) => new TextDecoder('utf-8', { fatal: false }).decode(toBytes(h));
  // 已经凑成一个完整字符，还是只合到一半的字节
  const isChar = (h: string) => {
    try { return new TextDecoder('utf-8', { fatal: true }).decode(toBytes(h)) !== '�'; } catch { return false; }
  };

  // s/e：覆盖原文第几个到第几个字符（用来在原文下画线）；bs/be：覆盖第几个到第几个字节（用来判断片段新旧）。
  // 同一个汉字的 3 个字节字符区间相同，只看 s/e 会把“刚合成的完整汉字”误判成旧片段，所以新旧按字节区间比。
  type Piece = { hex: string; s: number; e: number; bs: number; be: number };
  const raw: Piece[] = [];
  {
    const bytes = new TextEncoder().encode(data.text);
    const at: number[] = []; // 每个字节属于第几个字符
    let ci = 0;
    for (const ch of data.text) {
      const n = new TextEncoder().encode(ch).length;
      for (let k = 0; k < n; k++) at.push(ci);
      ci++;
    }
    bytes.forEach((b, i) => raw.push({ hex: b.toString(16).padStart(2, '0'), s: at[i], e: at[i] + 1, bs: i, be: i + 1 }));
  }

  // 只允许名次小于 limit 的合并规则时，这句话怎么切
  function segment(limit: number): Piece[] {
    let cur: Piece[] = raw.map((p) => ({ ...p }));
    for (;;) {
      let best: { r: number; i: number } | null = null;
      for (let i = 0; i < cur.length - 1; i++) {
        const r = rank.get(cur[i].hex + '|' + cur[i + 1].hex);
        if (r !== undefined && r < limit && (best === null || r < best.r)) best = { r, i };
      }
      if (!best) return cur;
      const { i } = best;
      cur = [...cur.slice(0, i), { hex: cur[i].hex + cur[i + 1].hex, s: cur[i].s, e: cur[i + 1].e, bs: cur[i].bs, be: cur[i + 1].be }, ...cur.slice(i + 2)];
    }
  }
  // 第 k 步 = 允许名次最靠前的那 k 条规则
  const limitOf = (k: number) => (k <= 0 ? 0 : k >= total ? Infinity : steps[k - 1].rank + 0.5);

  let step = $state(total);
  // 用户这次操作之前在第几步：高亮和状态句都拿“操作前 → 操作后”比较，不拿阶梯里的前一档比较，
  // 这样往左拖时说的是拆开了什么，跳几步时说的是总变化。
  let from = $state(total);
  function setStep(n: number) {
    if (n === step) return;
    from = step;
    step = n;
  }
  let dragging = $state(false);
  let pieces = $derived(segment(limitOf(step)));
  let before = $derived(segment(limitOf(from)));
  let nTok = $derived(pieces.length);
  let bytes = $derived(raw.length);
  let perTok = $derived(nTok ? bytes / nTok : 0);
  // 这次操作后新出现的片段（操作前没有的），在图上高亮；按字节区间比较。
  // 往右是新合成的片段，往左是新拆出来的片段。
  const key = (p: Piece) => p.bs + ':' + p.be;
  let fresh = $derived(new Set(pieces.filter((p) => !before.some((q) => q.bs === p.bs && q.be === p.be)).map(key)));
  // 原文里哪些字符属于新片段
  let freshChars = $derived(new Set(pieces.filter((p) => fresh.has(key(p))).flatMap((p) => Array.from({ length: p.e - p.s }, (_, j) => p.s + j))));
  // 要让这句话切到这个程度，合并表至少要排到第几名 → 词表至少多大
  let needVocab = $derived(256 + (step <= 0 ? 0 : steps[step - 1].rank + 1));
  const fmt = (n: number) => n.toLocaleString('en-US');
  // 一个片段怎么显示：合出完整字符就显示字，空格显示成 ␣，只合到一半就显示十六进制
  const show = (h: string) => {
    if (h === '20') return '␣';
    if (!isChar(h)) return h;
    const s = utf8(h);
    return s === ' ' ? '␣' : s;
  };
  const name = (k: number) => (k === 0 ? '只按字节' : k === total ? `第 ${k} 步（到底）` : `第 ${k} 步`);
  // 状态句里空格一律写成 ␣，否则“ t”的前导空格看不出来
  const say = (h: string) => show(h).replace(/ /g, '␣');
  // 状态句：说这次操作从哪一步到哪一步、合了还是拆了什么、片段数怎么变
  let stateText = $derived.by(() => {
    const count = `片段数从 ${before.length} 变成 ${nTok}。`;
    const tail0 = step === 0 ? `汉字一个字占 3 个字节，“大”被拆成 e5 a4 a7 三截。` : '';
    const tailEnd = step === total ? '合并到底，和真实分词结果相同。' : '';
    if (from === step) {
      return step === total
        ? `合并到底：切成 ${nTok} 段，平均每段 ${perTok.toFixed(1)} 个字节。往左拖，看它怎么一步步退回字节。`
        : `${name(step)}：切成 ${nTok} 段。`;
    }
    if (step === from + 1) {
      const m = steps[step - 1];
      return `第 ${step} 步：把“${say(m.left)}”和“${say(m.right)}”合成一段，${count}${tailEnd}`;
    }
    if (step === from - 1) {
      const m = steps[from - 1];
      return `退回${name(step)}：撤掉第 ${from} 步的规则，“${say(m.left + m.right)}”拆回“${say(m.left)}”和“${say(m.right)}”，${count}${tail0}`;
    }
    if (step > from) return `从${name(from)}跳到${name(step)}：多用了 ${step - from} 条合并规则，${count}${tailEnd}`;
    return `从${name(from)}退回${name(step)}：撤掉了 ${from - step} 条合并规则，${count}${tail0}`;
  });
</script>

<figure class="figure tbpe" class:dragging>
  <div class="figure-body">
    <div class="controls">
      <div class="slider">
        <label class="lab" for="tb-step">合并到第几步</label>
        <div class="track-wrap">
          <input id="tb-step" type="range" min="0" max={total} step="1" value={step}
            oninput={(e) => setStep(+e.currentTarget.value)}
            aria-valuetext="第 {step} 步，共 {total} 步"
            onpointerdown={() => (dragging = true)} onpointerup={() => (dragging = false)}
            onkeydown={() => (dragging = true)} onkeyup={() => (dragging = false)} onblur={() => (dragging = false)}
            onpointercancel={() => (dragging = false)} />
          <div class="ticks" aria-hidden="true">
            {#each [0, 10, 20, 30, 40] as v}
              <span class:on={step === v} style="left: {(v / total) * 100}%">{v === 0 ? '0 字节' : v}</span>
            {/each}
            <span class="end" class:on={step === total}>到底</span>
          </div>
        </div>
        <output class="num">{step}</output>
      </div>
      <div class="jump">
        <button type="button" class="chip-btn" aria-pressed={step === 0} onclick={() => setStep(0)}>只按字节</button>
        <button type="button" class="chip-btn" aria-pressed={step === total} onclick={() => setStep(total)}>合并到底</button>
      </div>
    </div>

    <div class="src">
      <span class="src-lab">原文</span>
      <span class="src-text">{#each [...data.text] as ch, i}<span class="ch" class:on={freshChars.has(i)}>{ch}</span>{/each}</span>
    </div>

    <div class="pieces" role="img" aria-label="这句话被切成 {nTok} 个片段">
      {#each pieces as p}
        <span class="pc" class:byte={!isChar(p.hex)} class:fresh={fresh.has(key(p))}>{show(p.hex)}</span>
      {/each}
    </div>

    <div class="readout">
      <div class="stat">
        <span class="v num">{nTok}</span>
        <span class="k">这一句切成几个片段</span>
        <span class="k2">也就是要送进模型的 token 数</span>
      </div>
      <div class="stat">
        <span class="v num">{perTok.toFixed(1)}</span>
        <span class="k">平均每段几个字节</span>
        <span class="k2">{bytes} 个字节 ÷ {nTok} 段</span>
      </div>
      <div class="stat">
        <span class="v num">{fmt(needVocab)}</span>
        <span class="k">词表至少要这么大</span>
        <span class="k2">只用这句话用得到的合并规则</span>
      </div>
      <p class="state">{stateText}</p>
      <p class="note">
        {#if step === 0}
          要让这一句一个字节一个字节地送进去，词表里只要有 256 个字节就够了，可这句话会变成 {bytes} 个 token。
        {:else}
          要让这句话按现在这样切，合并表至少要排到第 {fmt(steps[step - 1].rank + 1)} 条。Qwen3 的合并表一共 151,387 条，加上 256 个字节打底，就是 tokenizer.json 里的 151,643 个词条。
        {/if}
      </p>
    </div>
  </div>
  <figcaption class="caption">
    Qwen3 的字节级 BPE（Qwen3-0.6B 和 Qwen3-0.6B-Base 共用同一份 tokenizer.json）。这句话只用到其中 44 条合并规则，图中按它们在合并表里的真实名次（rank）依次合并；小号灰字是还没凑成一个完整字符的字节。为了把合并过程看清楚，这里整句一起合，省掉了真实分词器先用正则预切分的那一步；合并到底时得到的是真实结果。数据由仓库的 scripts/tokenizer/bpe_ladder.py 导出。
  </figcaption>
</figure>

<style>
  .controls { max-width: 42rem; margin: 0 auto 1.5rem; display: flex; flex-direction: column; align-items: center; gap: 0.7rem; }
  .slider { width: 100%; display: grid; grid-template-columns: auto 1fr 2.2rem; align-items: start; gap: 1rem; }
  .slider .lab, .slider output { line-height: 36px; }
  .lab { font-size: 0.9rem; color: var(--soft); white-space: nowrap; }
  .slider output { font-size: 1.15rem; font-weight: 650; color: var(--ink); text-align: right; }
  .track-wrap { position: relative; padding-bottom: 1.7rem; }
  .track-wrap input { width: 100%; position: relative; z-index: 1; }
  .ticks { position: absolute; left: 9px; right: 9px; top: 34px; }
  .ticks span { position: absolute; transform: translateX(-50%); font-size: 0.7rem; color: var(--soft); white-space: nowrap; font-variant-numeric: tabular-nums; }
  .ticks span:first-child { transform: none; }
  .ticks .end { right: 0; left: auto !important; transform: none !important; }
  .ticks span.on { color: var(--ink); }
  .jump { display: flex; gap: 0.4rem; }

  .src { max-width: 46rem; margin: 0 auto 1rem; display: flex; gap: 0.9rem; align-items: baseline; }
  .src-lab { flex: none; font-size: 0.76rem; color: var(--soft); }
  .src-text { font-family: var(--font-serif); font-size: 1.3rem; line-height: 1.7; color: var(--ink); }
  /* 这一步新合成的片段对应的原文：下面画一道墨色线，不用概念色、不加粗 */
  .ch { text-decoration: underline 2px transparent; text-underline-offset: 0.28em; transition: text-decoration-color var(--dur-2) var(--ease-out); }
  .ch.on { text-decoration-color: var(--fig-ink); }

  .pieces { display: flex; flex-wrap: wrap; gap: 0.3rem 0.22rem; max-width: 46rem; margin: 0 auto; min-height: 4rem; align-content: flex-start; }
  .pc {
    font-family: var(--font-serif); font-size: 1.05rem; line-height: 1.5; padding: 0.06rem 0.34rem;
    border: 1px solid var(--line); border-radius: var(--r-sm); background: var(--surface); color: var(--ink);
    white-space: pre; transition: border-color var(--dur-3) var(--ease-out), background-color var(--dur-3) var(--ease-out), color var(--dur-2) var(--ease-out);
  }
  /* 还没凑成一个完整字符的字节：等宽字体、次要色、无边框，和真字符分开 */
  .pc.byte { font-family: var(--font-code); font-size: 0.72rem; color: var(--soft); background: var(--fig-fill); border-color: transparent; align-self: center; }
  .pc.fresh { border-color: var(--fig-ink); background: color-mix(in srgb, var(--fig-ink) 7%, var(--surface)); }
  .tbpe.dragging .pc { transition-duration: 0ms; }

  .readout { max-width: 46rem; margin: 1.15rem auto 0; display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); column-gap: 2rem; row-gap: 0.5rem; align-items: start; }
  .stat { display: flex; flex-direction: column; }
  .v { font-size: 2.1rem; font-weight: 700; line-height: 1.1; color: var(--ink); letter-spacing: -0.02em; }
  .k { font-size: 0.78rem; color: var(--soft); margin-top: 0.3rem; }
  .k2 { font-size: 0.72rem; color: var(--soft); margin-top: 0.1rem; min-height: 1.4em; }
  .state { grid-column: 1 / -1; min-height: calc(1.7em * 2); margin: 0.35rem 0 0; font-family: var(--font-serif); font-size: 1rem; line-height: 1.7; color: var(--text); }
  .note { grid-column: 1 / -1; min-height: calc(1.6em * 2); margin: 0; font-size: 0.82rem; line-height: 1.6; color: var(--soft); }
</style>
