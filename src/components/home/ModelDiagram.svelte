<script lang="ts">
  // 首页第一屏：一张 Transformer 的结构图，画法参照论文里的结构图。
  // 从左往右：一句话 → token → 向量 → 重复 N 层的「归一化 → 注意力 → 加回 → 归一化 → FFN → 加回」→ 下一个词的概率。
  // 紫色的残差流是主干，每一层只往上面加一点。
  //
  // 状态变化都要交代清楚：
  // - 悬停或聚焦一块：其他部分变淡，下方说明栏换成这一块的名字和它回答的问题。
  // - 选一个模型：图上的标签换成这个模型的组件，变了的标签短暂换底色；说明栏写明“现在显示的是某某模型”；
  //   下方展开这个模型每一层的注意力类型。
  import { onMount, untrack } from 'svelte';
  import type { Part } from '../../data/parts';
  import type { Model } from '../../data/models';
  import layerPatterns from '../../data/layer-patterns.json';
  import { archGroups, partNote } from '../../data/models';
  import { reveal, t } from '../../lib/motion';
  import ModelPicker from '../common/ModelPicker.svelte';
  import { fade } from 'svelte/transition';
  import { tone, toneLabel, kindAlias, byKind } from '../../data/tones';
  import { essence } from '../../data/essence';
  // 悬停说明只放得下两行：取本质的第一句
  const firstSentence = (t?: string) => t?.match(/^.+?[。？]/)?.[0] ?? t;

  interface Props { parts: Part[]; models: Model[]; base: string; ready: string[] }
  let { parts, models, base, ready }: Props = $props();

  let byId = $derived(Object.fromEntries(parts.map((p) => [p.id, p])));
  // 开发时的自检：每次换模型后检查文字有没有互相压住，或者超出它所在的框。只在 npm run dev 里跑
  let svgEl: SVGSVGElement | undefined = $state();
  let canvas: HTMLDivElement | undefined = $state();
  const diagramWidth = 1264;
  const stages = [
    { label: '输入', x: 0, target: 'stage-input' },
    { label: 'Transformer 层', x: 325, target: 'stage-transformer' },
    { label: '输出', x: 940, target: 'stage-output' },
  ];
  let activeStage = $state(0);
  function stageOffsets() {
    if (!canvas || !svgEl) return [];
    const max = canvas.scrollWidth - canvas.clientWidth;
    const scale = svgEl.clientWidth / diagramWidth;
    const end = Math.min(max, stages[2].x * scale);
    return [0, Math.min(end * 0.75, stages[1].x * scale), end];
  }
  function showStage(index: number, event: MouseEvent) {
    const left = stageOffsets()[index];
    if (left === undefined) return;
    const behavior = matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth';
    if (event.detail === 0) {
      canvas?.querySelector<SVGAElement>(`#${stages[index].target}`)?.focus({ preventScroll: true });
      canvas?.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior });
    }
    canvas?.scrollTo({ left, behavior });
  }
  function trackStage() {
    if (!canvas) return;
    const left = canvas.scrollLeft;
    const offsets = stageOffsets();
    activeStage = offsets.reduce((best, pos, i) => Math.abs(pos - left) < Math.abs(offsets[best] - left) ? i : best, 0);
  }
  $effect(() => {
    void modelId;
    if (!import.meta.env.DEV || !svgEl) return;
    const el = svgEl;
    setTimeout(() => {
      const texts = [...el.querySelectorAll('text')].filter((t) => t.textContent?.trim()).map((t) => ({ t, b: t.getBBox() }));
      const hit = (a: DOMRect, b: DOMRect, m = 0) => a.x < b.x + b.width - m && b.x < a.x + a.width - m && a.y < b.y + b.height - m && b.y < a.y + a.height - m;
      const warn: string[] = [];
      const bad: DOMRect[] = [];
      for (let i = 0; i < texts.length; i++) for (let j = i + 1; j < texts.length; j++)
        if (hit(texts[i].b, texts[j].b, 1)) { warn.push(`“${texts[i].t.textContent}” 压住 “${texts[j].t.textContent}”`); bad.push(texts[i].b, texts[j].b); }
      for (const r of el.querySelectorAll('rect.op, rect.norm, rect.pos, rect.ready-tag')) {
        const rb = (r as SVGGraphicsElement).getBBox();
        for (const { t, b } of texts) {
          const cx = b.x + b.width / 2, cy = b.y + b.height / 2;
          if (cx > rb.x && cx < rb.x + rb.width && cy > rb.y && cy < rb.y + rb.height && (b.x < rb.x - 0.5 || b.x + b.width > rb.x + rb.width + 0.5))
          { warn.push(`“${t.textContent}” 超出框 ${(rb.x - b.x).toFixed(1)} / ${(b.x + b.width - rb.x - rb.width).toFixed(1)}`); bad.push(b); }
        }
      }
      el.querySelectorAll('.dev-bad').forEach((n) => n.remove());
      for (const w of bad) {
        const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        r.setAttribute('x', String(w.x - 1)); r.setAttribute('y', String(w.y - 1)); r.setAttribute('width', String(w.width + 2)); r.setAttribute('height', String(w.height + 2));
        r.setAttribute('class', 'dev-bad'); r.setAttribute('fill', 'none'); r.setAttribute('stroke', 'red'); r.setAttribute('stroke-width', '1');
        el.appendChild(r);
      }
      if (warn.length) console.warn(`[结构图自检] ${modelId || '通用结构'}：` + warn.join('；'));
    }, 50);
  });
  let hover: string | null = $state(null);
  let modelId = $state('');
  let model = $derived(models.find((m) => m.id === modelId));
  let layers = $derived(model ? ((layerPatterns as Record<string, string[]>)[model.id] ?? []) : []);
  let kinds = $derived([...new Set(layers)]);

  // 每一块对应的组件：通用结构时指向基础页，选了模型就指向这个模型实际用的
  // 层条带里的种类合并成显示用的几类（CSA2 的三种模式合成一类）
  let showKinds = $derived([...new Set([...kinds].sort(byKind).map((k) => (k.startsWith('csa2') ? 'csa2' : k)))]);
  let attnIds = $derived(model ? [...new Set(showKinds.map((k) => (k === 'csa2' ? 'csa' : kindAlias[k]?.page ?? k)))] : ['attention']);
  let ffnId = $derived(model?.ffn.parts.includes('moe') ? 'moe' : 'swiglu');
  // 位置编码没写明（只在 related 里）时，指向 RoPE 页，标签写“未写明”
  let posUnknown = $derived(!!model?.related?.includes('rope'));
  let posId = $derived(posUnknown ? 'rope' : model?.position.includes('nope') || (model && model.position.length === 0) ? 'nope' : 'rope');

  const nameOf = (id: string) => (id === 'csa2' ? 'CSA2' : kindAlias[id]?.name ?? byId[id]?.name ?? id);
  const pageOf = (id: string) => (id === 'csa2' ? 'csa' : kindAlias[id]?.page ?? id);
  // 不同层用不同注意力时，分两行写，并注明是按层交替，不是每层同时用两种
  let attnLines = $derived(model ? showKinds.map(nameOf) : ['注意力']);
  let attnSub = $derived.by(() => {
    if (!model) return '词与词交换信息';
    const a = model.attention;
    if (kinds.includes('gated-deltanet') || kinds.includes('kda') || kinds.includes('mamba')) {
      const lin = layers.filter((l) => l === 'gated-deltanet' || l === 'kda' || l === 'mamba').length;
      const other = showKinds.find((k) => k !== 'gated-deltanet' && k !== 'kda' && k !== 'mamba');
      return `${lin} 层${kinds.includes('mamba') ? '状态空间' : '线性'} + ${layers.length - lin} 层 ${other ? nameOf(other) : '标准'}`;
    }
    if (kinds.includes('dsa')) return `MLA + 只看 ${a.indexTopk} 个`;
    if (kinds.includes('mla')) return `缓存 ${a.kvLoraRank} + ${a.ropeDim} 维`;
    if (showKinds.includes('csa2')) return `每层窗口 ${a.slidingWindow} + 远处挑 ${a.indexTopk} 条`;
    if (kinds.includes('csa')) return `按层交替，窗口 ${a.slidingWindow}`;
    if (kinds.includes('swa')) return `窗口 ${a.slidingWindow}，${layers.filter((l) => l === 'swa').length} 层`;
    return `${a.heads} 个 q 头，${a.kvHeads} 组 KV`;
  });
  let ffnLabel = $derived(model ? (model.ffn.parts.includes('moe') ? 'MoE' : model.id.startsWith('gemma') ? 'GeGLU' : 'SwiGLU') : 'FFN');
  let ffnSub = $derived(model?.ffn.experts ? `${model.ffn.experts} 选 ${model.ffn.activeExperts}` : model ? '稠密' : '每个词单独算');
  let ffnSub2 = $derived(model?.ffn.sharedExperts ? '+ 共享专家' : '');
  let ffnNote = $derived(model?.ffn.denseLayers ? `前 ${model.ffn.denseLayers} 层是稠密 FFN` : model?.id === 'deepseek-v4-pro' ? '前 3 层按 token 编号查表选专家' : '');
  let streams = $derived(model?.residual?.streams ?? 1);
  let streamLabel = $derived(model?.residual ? `残差流：每个词从 1 条加宽成 ${model.residual.streams} 条（${model.residual.name}，图中省略混合）` : '残差流：每个词的向量沿着它走完所有层');
  let streamSub = $derived(model?.residual ? '每层从这几条里读、再写回去' : '每层只算一个改动量，在 ⊕ 处加回来');
  let posLabel = $derived(posUnknown ? '位置：未写明' : model && model.position.length === 0 ? '相对位置偏置' : model?.position.includes('nope') ? 'NoPE' : model?.ropeOnly ? (model.id.startsWith('qwen') ? 'mRoPE（部分层）' : model.id.startsWith('gemma') ? 'RoPE（全局层部分维）' : 'RoPE（部分层）') : 'RoPE');
  // 位置胶囊的大小按标签长短分三档；右边是“除以 √d”，长胶囊只能往左长
  let pos = $derived(posLabel.length > 8 ? { x: 500, w: 130, c: 565 } : posLabel.length > 4 ? { x: 518, w: 112, c: 574 } : { x: 552, w: 52, c: 578 });
  let nLabel = $derived(model ? (model.loop ? `× ${model.layers} 层（中间 ${model.loop.to - model.loop.from} 层跑 ${model.loop.passes} 遍）` : model.id === 'deepseek-v4.1-flash' ? `× ${model.layers} 层（20 编码 + 20 解码）` : model.blocksNote ? `× ${model.layers} 块（${model.blocksNote.match(/\d+ 个[^，]*块/)?.[0] ?? "另有其他块"}另算）` : `× ${model.layers} 层`) : '× N 层');

  // 换模型时，只有内容真的变了的标签短暂加粗、底下闪一道高亮，读者能看到具体哪里变了。
  // 不用墨绿：墨绿在这张图上表示“有写好的页面”（除以 √d 那个标签）。
  // 每个字段有自己的计数，变了才加一，{#key} 据此重放动画。
  let bump = $state({ attn: 0, attnSub: 0, ffn: 0, ffnSub: 0, ffnSub2: 0, ffnNote: 0, stream: 0, pos: 0, n: 0, hidden: 0 });
  let snap: Record<string, string> | null = null;
  // 和上一个选择比，哪几块的标签变了：写进说明栏，不只靠闪一下
  let changed: { what: string; from: string; to: string }[] = $state([]);
  let prevName = $state('');
  const fieldName: Record<string, string> = { attn: '注意力', attnSub: '层的分配', ffn: 'FFN', ffnSub: '专家', ffnSub2: '共享专家', ffnNote: '稠密层', pos: '位置', n: '层数', stream: '残差流', hidden: '隐藏维度' };
  function pick(id: string) {
    hover = null;
    if (id === modelId) return;
    prevName = model?.name ?? '通用结构';
    modelId = id;
    const url = new URL(location.href);
    if (id) url.searchParams.set('model', id);
    else url.searchParams.delete('model');
    history.replaceState(history.state, '', url);
  }
  onMount(() => {
    const id = new URLSearchParams(location.search).get('model');
    if (id && models.some((m) => m.id === id)) {
      modelId = id;
    }
  });
  // 中文和英文名之间才加空格
  const sp = (name: string) => (/^[A-Za-z0-9]/.test(name) ? ` ${name} ` : name);
  // 说明栏里的简写：注意力只写种类名，残差流只写条数
  const short = (k: string, v: string) => k === 'attn' ? v.replace('|', ' / ').replace(/ \/$/, '') : k === 'stream' ? (v.match(/(\d+) 条（([^，]+)/)?.slice(1, 3).join(' 条 ') ?? '1 条') : k === 'n' ? v.replace(/^× /, '') : v;
  $effect(() => {
    const now: Record<string, string> = { attn: attnLines.join('|'), attnSub, ffn: ffnLabel, ffnSub, ffnSub2: ffnSub2 || '无', ffnNote, stream: streamLabel, pos: posLabel, n: nLabel, hidden: model ? String(model.hidden) : 'd' };
    // 第一次渲染只记下状态；之后任何字段变化（包括从空变成有值）都闪一下
    if (snap) {
      // 读 bump 时不建立依赖：否则写回 bump 会让这个 effect 立刻再跑一遍，把刚算出的差别清空
      const next = { ...untrack(() => bump) } as Record<string, number>;
      let any = false;
      const diff: typeof changed = [];
      // 说明栏里按重要程度排：先注意力、FFN、层数，再是各自的副标题
      const order = ['attn', 'ffn', 'n', 'pos', 'stream', 'hidden', 'attnSub', 'ffnSub', 'ffnSub2', 'ffnNote'];
      for (const k of order) if (snap[k] !== now[k]) {
        next[k]++; any = true;
        if (fieldName[k] && short(k, snap[k]) !== short(k, now[k])) diff.push({ what: fieldName[k], from: short(k, snap[k]), to: short(k, now[k]) });
      }
      if (any) bump = next as typeof bump;
      changed = diff;
    }
    snap = now;
  });

  const href = (id: string) => `${base}${id}/`;
  const isReady = (id: string) => ready.includes(id);
  const on = (id: string) => () => (hover = id);
  // 悬停标题：QSA、CSA2 这类没有单独页面的层，写明它是哪一类、链到哪一页
  // 残差流不是一个单独的组件页，悬停时自己写说明
  const STREAM_TEXT = '每个词有一个向量，从 Embedding 出来以后沿着这条主干一直走到输出层。每一层的注意力和 FFN 都从主干上读一份（先过 Norm），算出一个改动量，在 ⊕ 处加回主干，而不是把向量整个换掉。所以叫“残差”：每层只学要改多少。';
  const hoverName = (id: string) => {
    if (id === 'residual-stream') return model?.residual ? `残差流（${model.residual.name}：每个词 ${model.residual.streams} 条）` : '残差流';
    if (model && id === 'dsa' && kinds.includes('qsa') && !kinds.includes('dsa')) return 'QSA（Qwen 的按块稀疏注意力，和 DSA 同一类）';
    if (model && id === 'csa' && showKinds.includes('csa2')) return 'CSA2（V4.1 的压缩稀疏注意力，和 CSA 同一类）';
    if (model && id === 'rope' && posUnknown) return 'RoPE（这个模型的 config 有 rope_theta，但没写明注意力层是否使用）';
    if (model && id === 'nope' && model.position.length === 0) return '相对位置偏置（不用 RoPE，归在“不加位置编码”这一页）';
    return byId[id].full ?? byId[id].name;
  };
  const isDim = (ids: string[]) => hover !== null && !ids.includes(hover);

  let legend = $derived([...kinds].sort(byKind).map((k) => [k, layers.filter((l) => l === k).length] as const));

  // Qwen3 分词器对“我昨天买了一本”的真实切法：5 个 token，“了一”是一个 token
  const tokens = ['我', '昨天', '买', '了一', '本'];
  const probs = [
    // “本书”在 Qwen3 里是一个 token，所以“本”后面单独出现的是小说、杂志这类词
    { w: '小说', p: 0.38 },
    { w: '杂志', p: 0.21 },
    { w: '漫画', p: 0.12 },
    { w: '笔记本', p: 0.08 },
    { w: '其他', p: 0.21 },
  ];
  // 向量的明暗：固定的伪随机
  const shade = (i: number, j: number) => 0.2 + ((Math.sin(i * 12.99 + j * 78.23) * 43758.55) % 1 + 1) % 1 * 0.75;

  // 版面坐标（viewBox 1120 × 300）
  const Y = 150;            // 残差流的高度
  const L0 = 336, L1 = 918; // 层框左右
  const TY = 98, TS = 34;   // 5 个 token 的第一行高度和行距
  const lane = (i: number) => Y - 8 + i * 4;  // 残差流里每个词的车道
</script>

<figure class="diagram" aria-labelledby="diagram-title">
  <figcaption class="head">
    <div>
      <h2 id="diagram-title">Transformer 结构图</h2>
      <p>从分词到下一个 token</p>
    </div>
    <span class="key"><span aria-hidden="true"></span>残差流</span>
  </figcaption>

  <nav class="pan-nav" aria-label="跳到图中的阶段">
    {#each stages as stage, i}
      <button type="button" class="chip-btn" aria-controls="transformer-canvas" aria-pressed={activeStage === i} onclick={(event) => showStage(i, event)}>{stage.label}</button>
    {/each}
  </nav>
  <div class="canvas" id="transformer-canvas" bind:this={canvas} tabindex="0" onscroll={trackStage} onmouseleave={() => (hover = null)} onfocusout={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node)) hover = null; }} role="group" aria-label="大语言模型的结构图">
    <svg viewBox="0 0 {diagramWidth} 304" class="fig" class:has-model={!!model} bind:this={svgEl}>
      <defs>
        <marker id="md-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 Z" fill="var(--fig-soft)" />
        </marker>
        <marker id="md-arrow-r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 Z" fill="var(--c-residual)" />
        </marker>
      </defs>

      <g class="stages" aria-hidden="true">
        <text x="28" y="25">输入</text><line x1="66" y1="21" x2="280" y2="21" />
        <text x="344" y="25">Transformer 层</text><line x1="452" y1="21" x2="918" y2="21" />
        <text x="964" y="25">输出</text><line x1="1002" y1="21" x2="1240" y2="21" />
      </g>

      <!-- 1. 分词：一句话切成 5 个 token，竖排，和右边每一行向量对齐 -->
      <a id="stage-input" href={href('tokenizer')} onmouseenter={on('tokenizer')} onfocus={on('tokenizer')} class="hit" class:dim={isDim(['tokenizer'])} aria-label="分词">
        <rect x="18" y="52" width="112" height="210" rx="10" class="hit-bg" />
        <text x="74" y="76" class="cap">分词</text>
        <text x="74" y="262" class="note">Qwen3 的切法</text>
        {#if model}<text x="74" y="276" class="note">（不随模型变）</text>{/if}
        {#each tokens as t, i}
          <rect x="46" y={TY + i * TS - 11} width="56" height="22" rx="4" class="tok" />
          <text x="74" y={TY + i * TS + 5} class="tok-t">{t}</text>
        {/each}
      </a>

      <!-- 2. Embedding：每个 token 一行向量 -->
      <a href={href('embedding')} onmouseenter={on('embedding')} onfocus={on('embedding')} class="hit" class:dim={isDim(['embedding'])} aria-label="Embedding">
        <rect x="142" y="52" width="128" height="210" rx="10" class="hit-bg" />
        <text x="206" y="76" class="cap">Embedding</text>
        {#key bump.hidden}<text x="206" y="262" class="note shape" class:fresh={bump.hidden > 0}>5 × {#if model}{model.hidden}{:else}<tspan class="mvar">d</tspan>{/if}</text>{/key}
        {#each tokens as _, i}
          <line x1="108" y1={TY + i * TS} x2="150" y2={TY + i * TS} class="flow thin" />
          {#each Array(7) as _, j}
            <rect x={158 + j * 14} y={TY + i * TS - 5.5} width="11" height="11" rx="1.8" class="cell" style="fill-opacity: {shade(i, j)}" />
          {/each}
        {/each}
      </a>


      <!-- 3. 重复的层：浅灰底框 + 右上角“× N 层” -->
      <g class="layer">
        <rect x={L0} y="34" width={L1 - L0} height="240" rx="12" class="layer-box" />
        {#key bump.n}<text x={L1 - 14} y="50" class="times" class:fresh={bump.n > 0}>{nLabel}</text>{/key}
        <!-- 残差流：从 Embedding 的输出开始，贯穿每一层，最后接到输出 -->
      <a href={href(model?.residual ? 'hyper-connections' : 'residual')} onmouseenter={on('residual-stream')} onfocus={on('residual-stream')} class="hit stream-hit" class:dim={isDim(['residual-stream', 'residual', 'rmsnorm', 'hyper-connections', ...attnIds, ffnId, posId])} aria-label="残差流">
        <!-- 每个词一条车道：5 条细线进入一条浅紫色的带子，各位置只在注意力里交换信息 -->
        {#each tokens as _, i}<path d="M 262 {TY + i * TS} C 296 {TY + i * TS}, 300 {lane(i)}, 336 {lane(i)}" class="stream fan" />{/each}
        <rect x="336" y={Y - 12} width="600" height="24" rx="12" class="stream-band" />
        {#each tokens as _, i}
          {#each Array(streams) as _, j}
            <line x1="336" y1={lane(i) + (j - (streams - 1) / 2) * 0.9} x2={i === tokens.length - 1 ? 948 : 936} y2={lane(i) + (j - (streams - 1) / 2) * 0.9} class="lane" class:last={i === tokens.length - 1} class:thin={streams > 1} />
          {/each}
        {/each}
        {#key bump.stream}<text x={L0 + 14} y={Y + 28} class="note stream-note" class:fresh={bump.stream > 0}>{streamLabel}</text>{/key}
        <text x={L0 + 14} y={Y + 43} class="note stream-sub">{streamSub}</text>
      </a>

        <!-- 注意力分支：从主干分出 → Norm → 注意力 → 加回主干 -->
        <a id="stage-transformer" href={href('rmsnorm')} onmouseenter={on('rmsnorm')} onfocus={on('rmsnorm')} class="hit" class:dim={isDim(['rmsnorm'])} aria-label="归一化">
          <path d="M 410 {Y - 12} V 98 H 424" class="branch" />
          <rect x="424" y="84" width="46" height="28" rx="6" class="norm" />
          <text x="447" y="102.5" class="norm-t">Norm</text>
        </a>
        <a href={href(attnIds[0])} onmouseenter={on(attnIds[0])} onfocus={on(attnIds[0])} class="hit" class:dim={isDim(attnIds)} aria-label={attnLines[0]}>
          <line x1="470" y1="98" x2="488" y2="98" class="branch" marker-end="url(#md-arrow)" />
          <rect x="490" y="62" width="176" height="72" rx="9" class="op attn" class:split={attnLines.length > 1} />
          {#if attnLines.length > 1}<rect x="491" y="63" width="174" height="35" rx="8" class="half" class:on={hover === attnIds[0]} />{/if}
          {#each Array(model ? 0 : 5) as _, r}
            {#each Array(5) as _, c}
              {#if c <= r}<rect x={502 + c * 8} y={78 + r * 8} width="6.4" height="6.4" rx="1.2" class="a-cell" style="fill-opacity: {0.25 + shade(r, c + 3) * 0.75}" />{/if}
            {/each}
          {/each}
          {#key bump.attn}
            {#if attnLines.length > 1}
              <text x="578" y="88" class="op-t sm" class:fresh={bump.attn > 0}>{attnLines[0]}</text>
            {:else}
              <text x={model ? 578 : 590} y="95" class="op-t" class:fresh={bump.attn > 0}>{attnLines[0]}</text>
            {/if}
          {/key}
          {#if attnLines.length < 2}
            {#key bump.attnSub}
              <text x={model ? 578 : 590} y="114" class="op-s" class:fresh={bump.attnSub > 0}>{attnSub}</text>
            {/key}
          {/if}
          <path d="M 666 98 H 690 V {Y - 14}" class="branch" marker-end="url(#md-arrow)" />
        </a>
        <a href={href('attention-scaling')} onmouseenter={on('attention-scaling')} onfocus={on('attention-scaling')} class="hit" class:dim={isDim(['attention-scaling', ...attnIds])} aria-label="为什么要除以 √d">
          <rect x="636" y="38" width="58" height="16" rx="8" class="ready-tag" />
          <text x="665" y="50" class="ready-t">除以 √d</text>
          <line x1="650" y1="54" x2="650" y2="62" class="branch thin" />
        </a>
        {#if attnLines.length > 1}
          <a href={href(attnIds[1])} onmouseenter={on(attnIds[1])} onfocus={on(attnIds[1])} class="hit" class:dim={isDim(attnIds)} aria-label={attnLines[1]}>
            <rect x="491" y="98" width="174" height="35" rx="8" class="half" class:on={hover === attnIds[1]} />
            <line x1="502" y1="98" x2="654" y2="98" class="divider" />
            {#key bump.attn}<text x="578" y="113" class="op-t sm" class:fresh={bump.attn > 0}>{attnLines[1]}</text>{/key}
            {#key bump.attnSub}<text x="578" y="127" class="op-s xs" class:fresh={bump.attnSub > 0}>{attnSub}</text>{/key}
          </a>
        {/if}
        <a href={href(posId)} onmouseenter={on(posId)} onfocus={on(posId)} class="hit" class:dim={isDim([posId])} aria-label="位置编码">
          <rect x={pos.x} y="38" width={pos.w} height="16" rx="8" class="pos" />
          {#key bump.pos}<text x={pos.c} y="50" class="pos-t" class:fresh={bump.pos > 0}>{posLabel}</text>{/key}
          <line x1={pos.c} y1="54" x2={pos.c} y2="62" class="branch thin" />
        </a>
        <circle cx="690" cy={Y} r="13" class="plus" />
        <text x="690" y={Y + 4.5} class="plus-t">+</text>

        <!-- FFN 分支：和注意力分支镜像，在主干下方 -->
        <a href={href('rmsnorm')} onmouseenter={on('rmsnorm')} onfocus={on('rmsnorm')} class="hit" class:dim={isDim(['rmsnorm'])} aria-label="归一化">
          <path d="M 712 {Y + 12} V 206 H 726" class="branch" />
          <rect x="726" y="192" width="46" height="28" rx="6" class="norm" />
          <text x="749" y="210.5" class="norm-t">Norm</text>
        </a>
        <a href={href(ffnId)} onmouseenter={on(ffnId)} onfocus={on(ffnId)} class="hit" class:dim={isDim([ffnId])} aria-label={ffnLabel}>
          <line x1="772" y1="206" x2="788" y2="206" class="branch" marker-end="url(#md-arrow)" />
          <rect x="790" y="172" width="86" height="70" rx="9" class="op ffn" />
          {#key bump.ffn}<text x="833" y={ffnSub ? 198 : 211} class="op-t" class:fresh={bump.ffn > 0}>{ffnLabel}</text>{/key}
          {#key bump.ffnSub}{#if ffnSub}<text x="833" y="217" class="op-s small" class:fresh={bump.ffnSub > 0}>{ffnSub}</text>{/if}{/key}{#key bump.ffnSub2}{#if ffnSub2}<text x="833" y="232" class="op-s small" class:fresh={bump.ffnSub2 > 0}>{ffnSub2}</text>{/if}{/key}
          {#key bump.ffnNote}{#if ffnNote}<text x={L1 - 14} y="258" class="op-s small end" class:fresh={bump.ffnNote > 0}>{ffnNote}</text>{/if}{/key}
          <path d="M 876 206 H 890 V {Y + 14}" class="branch" marker-end="url(#md-arrow)" />
        </a>
        <circle cx="890" cy={Y} r="13" class="plus" />
        <text x="890" y={Y + 4.5} class="plus-t">+</text>
      </g>

      <!-- 4. 最后一层之后：只取最后一个词的向量，过 Norm 和输出层，变成整张词表上的概率 -->
      <g class:dim={isDim(['sampling', 'rmsnorm', 'lm-head'])}>
        <path d="M 948 {lane(tokens.length - 1)} C 958 {lane(tokens.length - 1)}, 958 {Y}, 966 {Y}" class="lane last" />
        <a href={href('rmsnorm')} onmouseenter={on('rmsnorm')} onfocus={on('rmsnorm')} id="stage-output" class="hit" aria-label="输出前归一化">
          <rect x="968" y={Y - 14} width="46" height="28" rx="6" class="norm" />
          <text x="991" y={Y + 4.5} class="norm-t">Norm</text>
        </a>
        <line x1="1014" y1={Y} x2="1028" y2={Y} class="branch" marker-end="url(#md-arrow)" />
        <a href={href('lm-head')} onmouseenter={on('lm-head')} onfocus={on('lm-head')} class="hit" aria-label="输出层">
          <rect x="1030" y={Y - 18} width="66" height="36" rx="8" class="op ffn" />
          <text x="1063" y={Y + 5} class="op-t">输出层</text>
        </a>
        <text x="1063" y={Y + 32} class="op-s small">d → 词表分数</text>
        <text x="1028" y={Y - 30} class="note">只取最后一个词“本”</text>
      </g>
      <a href={href('sampling')} onmouseenter={on('sampling')} onfocus={on('sampling')} class="hit" class:dim={isDim(['sampling'])} aria-label="采样">
        <rect x="1104" y="52" width="148" height="210" rx="10" class="hit-bg" />
        <line x1="1096" y1={Y} x2="1110" y2={Y} class="branch" marker-end="url(#md-arrow)" />
        <text x="1178" y="76" class="cap">下一个词</text>
        {#each probs as p, i}
          {@const y = 100 + i * 24}
          <text x="1154" y={y + 11} class="w" class:other={i === probs.length - 1}>{p.w}</text>
          <rect x="1160" y={y} width={p.p * 100} height="13" rx="2.5" class="pbar" class:top={i === 0} class:other={i === probs.length - 1} />
          <text x={1166 + p.p * 100} y={y + 11} class="pv">{Math.round(p.p * 100)}%</text>
        {/each}
        <text x="1178" y="246" class="note">softmax 后的示意概率</text>
      </a>
    </svg>
  </div>

  <div class="models">
    <ModelPicker value={modelId} onpick={pick} label="对照模型" general />
  </div>

  <p class="hint" aria-live="polite">
    {#if hover && (byId[hover] || hover === 'residual-stream')}
      {@const own = hover === 'residual-stream' ? undefined : model ? partNote(model, hover, layers) : undefined}
      <span class="hint-name" class:solo={!isReady(hover)}>{hoverName(hover)}</span>
      {#if own}<span class="hint-q"><span class="hint-in">在 {model?.name} 里：</span>{own}</span>{:else if hover === 'residual-stream'}<span class="hint-q">{STREAM_TEXT}</span>{:else}<span class="hint-q">{firstSentence(essence[hover]?.text) ?? byId[hover].question}</span>{/if}
      {#if isReady(hover)}<span class="hint-tag ok">点击阅读</span>{/if}
    {:else if model}
      <span class="hint-name solo">现在显示的是 {model.name}</span>
      {#if changed.length && prevName === '通用结构'}
        <span class="hint-q">图上标了浅灰底的是它和通用结构不同的地方：注意力用 <span class="hint-in">{attnLines.join(' / ')}</span>、FFN 用 <span class="hint-in">{ffnLabel}</span>、共 <span class="hint-in">{model.layers} {model.blocksNote ? '个处理前文的块' : '层'}</span>。</span>
      {:else if changed.length}
        <span class="hint-q">和{sp(prevName)}比：{#each changed.slice(0, 4) as c, i}{i ? '；' : ''}{c.what} <span class="hint-in">{c.from} → {c.to}</span>{/each}{changed.length > 4 ? `；另有 ${changed.length - 4} 处` : ''}。</span>
      {:else if prevName}
        <span class="hint-q">和{sp(prevName)}比，图上的标签没有变。</span>
      {:else}
        <span class="hint-q">图中显示该模型的注意力、FFN 和位置编码配置。</span>
      {/if}
    {:else}
      <span class="hint-name solo">通用结构</span>
      <span class="hint-q">{prevName ? `已从 ${prevName} 切回通用结构。` : '悬停或用 Tab 聚焦模块查看说明，点击打开讲解。'}</span>
    {/if}
  </p>

  {#if model}
    <div class="detail" transition:reveal={{ d: 3 }}>
      <!-- 换模型：层条和说明整体淡换，不把 A 模型的第 20 层“变形”成 B 模型的第 20 层 -->
      {#key model.id}<div class="detail-in" in:fade={t(2)}>
      <div class="strip-head">
        <span class="strip-title">{model.name} 每一层的注意力</span>
        <a class="src" href={model.configUrl} target="_blank" rel="noopener">数据来自 config.json</a>
      </div>
      <div class="strip" role="img" aria-label="{model.layers} 层：{legend.map(([p, n]) => `${nameOf(p)} ${n} 层`).join('，')}">
        {#each layers as l, i}<span data-k={l} title="第 {i + 1} 层：{nameOf(l)}" style="background: {tone[l] ?? 'var(--fig-ink)'}"></span>{/each}
      </div>
      {#if model.loop}
        <div class="strip-mark" style="--a: {model.loop.from / layers.length}; --b: {model.loop.to / layers.length}">
          <span class="bracket"></span><span class="bl">第 {model.loop.from + 1}–{model.loop.to} 层跑 {model.loop.passes} 遍</span>
        </div>
      {:else if model.id === 'deepseek-v4.1-flash'}
        <div class="strip-mark split"><span class="half-l">编码器：第 1–20 层</span><span class="half-l">解码器：第 21–40 层</span></div>
      {/if}
      <div class="strip-foot">
        <ul class="legend">
          {#each legend as [p, n]}
            <li><span class="sw" data-k={p} style="background: {tone[p] ?? 'var(--fig-ink)'}"></span><a href={href(pageOf(p))}>{nameOf(p)}</a><span class="num">{n} 层</span>{#if toneLabel[p]}<span class="kind">{toneLabel[p]}</span>{/if}</li>
          {/each}
        </ul>
        <span class="dir">第 1 层 → 第 {model.layers} 层</span>
      </div>
      <p class="hl">{model.highlight} <a class="src model-link" href={`${base}models/${model.id}/`}>查看模型配置</a></p>
      </div>{/key}
    </div>
  {/if}
  <details class="diagram-notes">
    <summary>结构说明</summary>
    <p>从 GPT-2 到 DeepSeek、Qwen、Kimi，大模型的骨架没怎么变，变的是里面的组件：位置编码换成了 RoPE，注意力为了少占显存有了 GQA、MLA 和线性注意力，FFN 换成了每次只用一小部分专家的 MoE。图里是一枚 token 生成出来要经过的每一块。换一个真实模型，可以看到它在每一块上怎么选。</p>
  </details>
</figure>

<style>
  .diagram { margin: 0; border: 1px solid var(--rule); border-radius: var(--r-lg); background: var(--surface); }
  .head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-2) var(--space-6); padding: .9rem clamp(1rem, 2vw, 1.6rem); }
  .head > div { display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.3rem var(--space-4); }
  .head h2 { margin: 0; font-size: clamp(1.15rem, 1.6vw, 1.38rem); }
  .head p { margin: 0; color: var(--soft); font-size: var(--t-small); }
  .key { display: inline-flex; align-items: center; gap: 0.45rem; font-size: var(--t-small); color: var(--soft); align-self: baseline; }
  .key span { width: 1.3rem; height: 3px; border-radius: 3px; background: var(--c-residual); }
  .models { position: relative; z-index: 2; padding: .45rem clamp(1rem, 2vw, 1.6rem); border-bottom: 1px solid var(--line); background: var(--side-bg); }
  .pan-nav { display: none; }
  .canvas {
    padding: 0.35rem 0.75rem 0;
    border-block: 1px solid var(--line);
    background-color: var(--diagram-bg);
    background-image: linear-gradient(color-mix(in srgb, var(--grid-line) 50%, transparent) 1px, transparent 1px), linear-gradient(90deg, color-mix(in srgb, var(--grid-line) 50%, transparent) 1px, transparent 1px);
    background-size: 1.25rem 1.25rem;
  }
  .canvas:focus-visible { outline-offset: -3px; }
  .stages text { font-size: 12px; font-weight: 600; fill: var(--fig-text); }
  .stages line { stroke: var(--fig-line); }
  .fig { display: block; width: 100%; height: auto; overflow: visible; font-family: var(--font-ui); }
  a { cursor: pointer; }
  .hit, .dim, g { transition: opacity var(--dur-2) var(--ease-out); }
  /* 悬停一块时，其余几块退到 0.5：看得出在说哪一块，又不至于整张图忽明忽暗 */
  .dim { opacity: 0.76; }
  .hit-bg { fill: transparent; transition: fill var(--dur-1) var(--ease-out), stroke var(--dur-1) var(--ease-out); }
  .hit:hover .hit-bg, .hit:focus-visible .hit-bg { fill: var(--brand-wash); stroke: var(--brand-line); }
  .hit:focus-visible { outline: none; }

  .cap { font-size: 13px; fill: var(--ink); font-weight: 600; text-anchor: middle; }
  .note { font-size: 12px; fill: var(--fig-text); text-anchor: middle; }
  .stream-note { fill: var(--c-residual-ink); text-anchor: start; font-weight: 600; }
  .stream-sub { fill: var(--fig-text); text-anchor: start; font-size: 11.5px; }
  .stream-hit:hover .stream-band, .stream-hit:focus-visible .stream-band { fill: color-mix(in srgb, var(--c-residual) 18%, var(--surface)); }
  .shape { font-size: 12.5px; font-variant-numeric: tabular-nums; fill: var(--fig-ink); }

  .tok { fill: var(--surface); stroke: var(--fig-soft); stroke-width: 1; }
  .tok-t { font-size: 14px !important; }
  .tok-t { font-family: var(--font-serif); font-size: 15px; fill: var(--ink); text-anchor: middle; }
  .cell { fill: var(--fig-ink); }

  .flow { stroke: var(--fig-soft); stroke-width: 1.5; }
  .stream { fill: none; stroke: var(--c-residual); stroke-width: 3; stroke-linecap: round; opacity: 0.85; }
  .stream.fan { stroke-width: 1.25; opacity: 0.55; }
  .stream-band { fill: color-mix(in srgb, var(--c-residual) 10%, var(--surface)); }
  .lane { fill: none; stroke: var(--c-residual); stroke-width: 1.5; opacity: 0.7; stroke-linecap: round; }
  .lane.last { opacity: 1; stroke-width: 1.75; }
  .lane.thin { stroke-width: 0.7; }
  .mvar { font-family: KaTeX_Math, 'Times New Roman', serif; font-style: italic; }
  .flow.thin { stroke-width: 1; stroke: var(--fig-line); }
  .branch { fill: none; stroke: var(--fig-soft); stroke-width: 1.5; stroke-linejoin: round; }
  .branch.thin { stroke-dasharray: 3 3; }

  .layer-box { fill: color-mix(in srgb, var(--fig-fill) 70%, var(--surface)); stroke: var(--fig-line); stroke-dasharray: 4 3; }
  .times { font-size: 13px; font-weight: 600; fill: var(--fig-ink); text-anchor: end; font-variant-numeric: tabular-nums; }

  .norm { fill: var(--surface); stroke: var(--fig-soft); stroke-width: 1.25; }
  .norm-t { font-size: 12px; fill: var(--ink); text-anchor: middle; }
  .op { stroke-width: 1.5; transition: stroke var(--dur-1) var(--ease-out); }
  .op.attn { fill: var(--surface); stroke: var(--fig-soft); }
  .op.ffn { fill: var(--surface); stroke: var(--fig-soft); }
  .hit:hover .op, .hit:focus-visible .op { stroke: var(--brand); }
  .hit:hover .op.split { stroke: var(--fig-soft); }
  .hit:focus-visible .half { stroke: var(--brand); }
  .hit:hover .norm, .hit:focus-visible .norm { stroke: var(--brand); }
  .stream-hit:focus-visible .stream-band { stroke: var(--c-residual); stroke-width: 2; }
  .a-cell { fill: var(--fig-ink); }
  .cell { fill-opacity: 0.75; }
  .op-t { font-size: 14px; font-weight: 650; fill: var(--ink); text-anchor: middle; }
  .op-t.sm { font-size: 13px; }
  .op-s { font-size: 11.5px; fill: var(--fig-text); text-anchor: middle; }
  .op-s.small { font-size: 11.5px; }
  .op-s.end { text-anchor: end; }
  .op-s.xs { font-size: 10.5px; }
  .half { fill: transparent; }
  .half.on { fill: color-mix(in srgb, var(--brand) 8%, transparent); }
  .divider { stroke: var(--line); stroke-width: 1; stroke-dasharray: 2 2.5; }
  .pos { fill: var(--surface); stroke: var(--fig-soft); stroke-width: 1.1; }
  .pos-t { font-size: 11px; fill: var(--ink); text-anchor: middle; }
  .ready-tag { fill: var(--surface); stroke: var(--fig-soft); stroke-width: 1; }
  .ready-t { font-size: 11px; fill: var(--ink); text-anchor: middle; font-weight: 600; font-family: var(--font-ui); }
  .hit:hover .ready-tag, .hit:focus-visible .ready-tag { stroke: var(--brand); stroke-width: 1.5; }
  .hit:hover .pos, .hit:focus-visible .pos { stroke: var(--brand); stroke-width: 1.5; }
  .plus { fill: var(--surface); stroke: var(--c-residual); stroke-width: 1.5; }
  .plus-t { font-size: 15px; fill: var(--c-residual); text-anchor: middle; font-weight: 600; }

  .w { font-family: var(--font-serif); font-size: 14px; fill: var(--ink); text-anchor: end; }
  .pbar { fill: var(--fig-ink); fill-opacity: 0.32; }
  .pbar.top { fill-opacity: 0.85; }
  .pbar.other { fill-opacity: 0.12; }
  .w.other { font-family: var(--font-ui); font-size: 12px; fill: var(--fig-text); }
  .pv { font-size: 11.5px; fill: var(--fig-text); font-variant-numeric: tabular-nums; }

  /* 换模型时，变了的标签：新字淡入（dur-2），背后铺一层浅灰底，停一会儿再淡出，读者能看到是哪几处换了。
     不动字重（加粗会让标签变宽、挤到旁边）；不用墨绿：墨绿在这张图上表示“有写好的页面” */
  .fresh { animation: fresh-in var(--dur-2) var(--ease-out), fresh-mark 1s var(--ease-out); paint-order: stroke; stroke-linejoin: round; }
  @keyframes fresh-in { from { opacity: 0; } }
  @keyframes fresh-mark { 0%, 60% { stroke: var(--fig-fill); stroke-width: 7px; } 100% { stroke: transparent; stroke-width: 7px; } }

  .hint { display: grid; grid-template-columns: auto 1fr; align-content: start; align-items: baseline; gap: 0.2rem 0.7rem; min-height: 5rem; margin: 0; padding: 0.8rem clamp(1rem, 2vw, 1.6rem); font-size: 0.88rem; line-height: 1.6; }
  .hint-name { grid-row: 1; grid-column: 1; color: var(--ink); font-weight: 650; }
  .hint-tag { grid-row: 1; grid-column: 2; font-size: 0.75rem; color: var(--brand); }
  .hint-q { grid-row: 2; grid-column: 1 / -1; color: var(--soft); }
  .hint-name.solo { grid-column: 1 / -1; }
  .hint-in { color: var(--ink); }
  .detail { margin: 0 clamp(1rem, 2vw, 1.6rem); border-top: 1px solid var(--line); padding-block: var(--space-4); }
  .diagram-notes { border-top: 1px solid var(--line); padding: 0.6rem clamp(1rem, 2vw, 1.6rem); font-size: 0.82rem; }
  .diagram-notes summary { cursor: pointer; color: var(--soft); }
  .diagram-notes summary:hover { color: var(--ink); }
  .diagram-notes p { max-width: var(--measure); line-height: 1.75; color: var(--text); }
  .model-link { white-space: nowrap; text-decoration: underline; text-underline-offset: 0.2em; }
  .strip-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 0.2rem 0.8rem; margin-bottom: 0.5rem; }
  .strip-title { font-size: 0.86rem; font-weight: 600; color: var(--ink); }
  .src { font-size: 0.78rem; color: var(--brand); }
  .strip { display: flex; align-items: flex-end; gap: 2px; height: 24px; }
  .strip span { flex: 1; min-width: 0; height: 100%; border-radius: 2px; box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--fig-ink) 14%, transparent); }
  .strip span[data-k='swa'] { height: 45%; }
  .strip-foot { display: flex; justify-content: space-between; gap: 1rem; margin-top: 0.55rem; font-size: 0.8rem; color: var(--soft); }
  .strip-mark { position: relative; height: 1.5rem; margin-top: 0.35rem; font-size: 0.76rem; color: var(--ink); }
  .strip-mark .bracket { position: absolute; left: calc(var(--a) * 100%); width: calc((var(--b) - var(--a)) * 100%); top: 0; height: 6px; border: 1.5px solid var(--ink); border-top: none; border-radius: 0 0 3px 3px; }
  .strip-mark .bl { position: absolute; left: calc((var(--a) + var(--b)) / 2 * 100%); transform: translateX(-50%); top: 0.45rem; white-space: nowrap; }
  .strip-mark.split { display: grid; grid-template-columns: 1fr 1fr; height: auto; }
  .strip-mark.split .half-l { padding-top: 0.3rem; border-top: 1.5px solid var(--ink); }
  .strip-mark.split .half-l + .half-l { margin-left: 4px; }
  .legend { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 0.3rem 1.2rem; }
  .legend li { display: inline-flex; align-items: center; gap: 0.4rem; }
  .legend a { color: var(--ink); font-weight: 600; }
  .kind { color: var(--soft); }
  .sw { width: 10px; height: 10px; border-radius: 2px; }
  .sw[data-k='swa'] { height: 5px; align-self: flex-end; margin-bottom: 0.2em; }
  .dir { color: var(--soft); white-space: nowrap; }
  .hl { margin: 1rem 0 0; font-family: var(--font-serif); font-size: 1rem; line-height: 1.85; color: var(--text); }


  @media (max-width: 67rem) {
    .canvas { overflow-x: auto; }
    .fig { min-width: 66rem; }
    .pan-nav { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 0; padding: 0.55rem 1rem; border-top: 1px solid var(--line); }
    .pan-nav button { padding-inline: 0.65rem; }
  }
  @media (max-width: 39rem) {
    .pan-nav button, .models :global(.chip-btn) { min-height: 44px; }
    .hint { min-height: 6.3rem; }
    .strip { gap: 1px; }
    .strip-foot { flex-direction: column; gap: var(--space-2); }
  }
</style>
