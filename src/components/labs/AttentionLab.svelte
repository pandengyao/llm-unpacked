<script lang="ts">
  import LabFrame from './LabFrame.svelte';
  import Matrix from './Matrix.svelte';
  import { attention } from '../../lib/labs/math.ts';

  const initial = {
    Q: [[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 1, 1]],
    K: [[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 1, 1]],
    V: [[2, 0], [0, 2], [2, 2]],
  };
  let input = $state(structuredClone(initial));
  let dimension = $state(2);
  let causal = $state(false);
  let scaling = $state(true);
  let step = $state(0);
  let revision = $state(0);
  const stages = ['输入', 'QKᵀ', '缩放与遮罩', '权重', '加权输出'];
  const queries = ['q₁', 'q₂', 'q₃'];
  const keys = ['k₁', 'k₂', 'k₃'];
  const q = $derived(input.Q.map((row) => row.slice(0, dimension)));
  const k = $derived(input.K.map((row) => row.slice(0, dimension)));
  const factor = $derived(scaling ? Math.sqrt(dimension) : 1);
  const result = $derived(attention(q, k, input.V, factor, causal));
  const reset = () => { input = structuredClone(initial); dimension = 2; causal = false; scaling = true; revision++; };

  function change(matrix: keyof typeof initial, row: number, column: number, value: number) {
    input[matrix][row][column] = value;
    revision++;
  }
</script>

<div class="lab-params">
  <label>每头维度 dₖ <select bind:value={dimension} onchange={() => revision++}>{#each [1, 2, 3, 4, 5, 6] as d}<option value={d}>{d}</option>{/each}</select></label>
  <label class="lab-check"><input type="checkbox" bind:checked={scaling} onchange={() => revision++} /> 除以平方根</label>
  <label class="lab-check"><input type="checkbox" bind:checked={causal} onchange={() => revision++} /> 因果遮罩</label>
</div>
<LabFrame id="attention" {stages} bind:step revision={String(revision)} {reset}>
  {#if step === 0}
    <p>选一个格子改数值。Q 和 K 各有 3 行，行表示 token，列表示每头维度。V 每行是二维值向量。</p>
    <div class="matrix-grid">
      <Matrix label="Q" data={q} tone="query" edit={(r, c, v) => change('Q', r, c, v)} />
      <Matrix label="K" data={k} tone="key" edit={(r, c, v) => change('K', r, c, v)} />
      <Matrix label="V" data={input.V} tone="value" edit={(r, c, v) => change('V', r, c, v)} />
    </div>
  {:else if step === 1}
    <p>每格是一个查询和一个键的点积。左上角由 <code>{q[0].join('，')}</code> 和 <code>{k[0].join('，')}</code> 相乘再求和。</p>
    <Matrix label="点积分数 QKᵀ" data={result.scores} rowNames={queries} columnNames={keys} />
  {:else if step === 2}
    <p>每格除以 <b>{factor.toFixed(4)}</b>。{causal ? '因果遮罩把未来位置置为 −∞，它们在下一步获得零权重。' : '当前所有位置都可见。'}</p>
    <div class="matrix-grid"><Matrix label="原始分数" data={result.scores} /><Matrix label="送入 Softmax 的分数" data={result.scaled} rowNames={queries} columnNames={keys} /></div>
  {:else if step === 3}
    <p>每行独立减去最大值，再取指数、除以指数之和。每个查询分到的权重总和为 1。</p>
    <div class="matrix-grid"><Matrix label="Softmax 输入" data={result.scaled} /><Matrix label="注意力权重 A" data={result.weights} rowNames={queries} columnNames={keys} tone="weight" /></div>
  {:else}
    <p>每行的权重乘上对应 V，再沿键的位置求和。第一行第一维是 {result.weights[0].map((weight, i) => weight.toFixed(3) + ' × ' + input.V[i][0]).join(' + ')}。</p>
    <div class="matrix-grid"><Matrix label="权重 A" data={result.weights} tone="weight" /><Matrix label="V" data={input.V} tone="value" /><Matrix label="输出 AV" data={result.output} rowNames={queries} /></div>
  {/if}
</LabFrame>
