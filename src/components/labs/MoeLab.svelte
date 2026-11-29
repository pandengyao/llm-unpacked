<script lang="ts">
  import LabFrame from './LabFrame.svelte';
  import Matrix from './Matrix.svelte';
  import { runMoe } from '../../lib/labs/routing.ts';

  const stages = ['输入与分数', 'Top-K', 'Dispatch', '专家计算', 'Combine'];
  let experts = $state(4);
  let kChoice = $state(2);
  let tokenCount = $state(6);
  let skew = $state(0);
  let gpus = $state(2);
  let picked = $state(0);
  let step = $state(0);

  const topK = $derived(Math.min(experts, kChoice));
  const result = $derived(runMoe(experts, topK, tokenCount, skew, gpus));
  const sel = $derived(Math.min(picked, tokenCount - 1));
  const token = $derived(result.tokens[sel]);
  const expertNames = $derived(result.loads.map((_, i) => 'E' + i));
  const operations = $derived(tokenCount * topK);
  const mean = $derived(operations / experts);
  const gpuName = (id: number) => 'GPU ' + id;
  const p = (n: number) => (100 * n).toFixed(1) + '%';
  const num = (value: number) => String(Number(value.toFixed(3)));
  const vector = (values: number[]) => '[' + values.map(num).join(', ') + ']';
  const direction = (from: number, to: number) => from === to ? gpuName(to) + ' · 本地' : gpuName(from) + ' → ' + gpuName(to);
  function reset() { experts = 4; kChoice = 2; tokenCount = 6; skew = 0; gpus = 2; picked = 0; }
</script>

<div class="lab-params">
  <label>专家数 <select bind:value={experts} onchange={() => { kChoice = Math.min(kChoice, experts); }}>{#each [2, 3, 4, 6, 8] as count}<option value={count}>{count}</option>{/each}</select></label>
  <label>Top-K <select bind:value={kChoice}>{#each [1, 2, 3, 4].filter((k) => k <= experts) as k}<option value={k}>{k}</option>{/each}</select></label>
  <label>Token 数 <select bind:value={tokenCount}>{#each [2, 4, 6, 8, 12] as count}<option value={count}>{count}</option>{/each}</select></label>
  <label>GPU 数 <select bind:value={gpus}>{#each [1, 2, 4] as count}<option value={count}>{count}</option>{/each}</select></label>
  <label>专家 E0 额外分数 <span><input type="range" min="0" max="3" step="0.1" bind:value={skew} /> <output>{skew.toFixed(1)}</output></span></label>
</div>

<LabFrame id="moe" {stages} bind:step revision={[experts, topK, tokenCount, gpus, skew, sel].join('|')} {reset}>
  <label class="inline-param">追踪 token <select value={sel} onchange={(event) => picked = +event.currentTarget.value}>{#each result.tokens as _, i}<option value={i}>T{i}</option>{/each}</select></label>
  {#if step === 0}
    <p>T{sel} 的输入是 <code>{vector(token.input)}</code>。每个专家的路由分数是输入与路由权重的点积，再加该专家的偏置。</p>
    <div class="matrix-grid">
      <Matrix label="路由权重" data={result.router} rowNames={expertNames} />
      <Matrix label="所有 token 的路由分数" data={result.tokens.map(({ scores }) => scores)} rowNames={result.tokens.map((_, i) => 'T' + i)} columnNames={expertNames} />
    </div>
  {:else if step === 1}
    <p>T{sel} 取分数最大的 {topK} 个专家，只在这些分数上做 Softmax。并列时取编号小的专家。</p>
    <Matrix label="选中专家的分数与权重" data={token.assignments.map(({ expert, weight }) => [token.scores[expert], weight])} rowNames={token.assignments.map(({ expert }) => 'E' + expert)} columnNames={['分数', '权重']} />
  {:else}
    {#if step === 2}<p>Dispatch 复制 T{sel} 的输入向量给每个选中的专家。专家和 token 同卡时只在本地交接。</p>{/if}
    {#if step === 3}<p>专家各自执行一次线性变换、ReLU 和第二次线性变换，得到二维返回向量。</p>{/if}
    {#if step === 4}<p>Combine 把专家输出送回 token 所在的卡，乘路由权重，再做逐项求和。</p>{/if}
    <div class="lab-overflow" role="region" tabindex="0" aria-label="选中 token 的流向">
      <table class="lab-table">
        <thead><tr><th scope="col">专家</th><th scope="col">{step === 4 ? '回传' : '派发'}</th><th scope="col">{step === 2 ? '输入' : '专家输出'}</th>{#if step === 3}<th scope="col">ReLU 后</th>{:else if step === 4}<th scope="col">权重</th><th scope="col">乘权重后</th>{/if}</tr></thead>
        <tbody>{#each token.assignments as item (item.expert)}
          <tr><th scope="row">E{item.expert}</th><td>{step === 4 ? direction(item.destination, token.owner) : direction(token.owner, item.destination)}</td><td>{vector(step === 2 ? token.input : item.output)}</td>
            {#if step === 3}<td>{vector(item.hidden)}</td>{:else if step === 4}<td>{num(item.weight)}</td><td>{vector(item.contribution)}</td>{/if}
          </tr>
        {/each}</tbody>
      </table>
    </div>
    {#if step === 4}<p>T{sel} 的合并输出 <strong>{vector(token.output)}</strong>。</p>{/if}
    {#if step === 2 || step === 4}
      <p class="lab-note">这批 token 有 {result.remote} 条跨卡分配。按二维 BF16 向量计算，派发和回传各 {result.remote * 4} B。矩阵的每格单位是向量，对角线的本地交接另计。</p>
      <Matrix label={step === 2 ? '派发矩阵 · 源 → 目标' : '回传矩阵 · 源 → 目标'} data={step === 2 ? result.traffic : result.traffic.map((row, i) => row.map((_, j) => result.traffic[j][i]))}
        rowNames={result.traffic.map((_, i) => gpuName(i))} columnNames={result.traffic.map((_, i) => gpuName(i))} digits={0} />
    {/if}
  {/if}
</LabFrame>

<section class="lab-extension" aria-labelledby="load-title">
  <h2 id="load-title">同一批 token 的专家负载</h2>
  <dl class="lab-metrics">
    <div><dt>总分配</dt><dd>{operations}</dd></div>
    <div><dt>有任务的专家占比</dt><dd>{p(result.loads.filter((count) => count > 0).length / experts)}</dd></div>
    <div><dt>峰值 / 平均负载</dt><dd>{(Math.max(...result.loads) / mean).toFixed(2)}×</dd></div>
  </dl>
  <div class="lab-overflow" role="region" tabindex="0" aria-label="专家负载">
    <table class="lab-table">
      <thead><tr><th scope="col">专家</th><th scope="col">所在卡</th><th scope="col">收到 token 数</th><th scope="col">本批覆盖率</th></tr></thead>
      <tbody>{#each result.loads as load, expert}
        <tr><th scope="row">E{expert}</th><td>{gpuName(expert % gpus)}</td><td><meter min="0" max={tokenCount} value={load} aria-label={'E' + expert + ' 收到 token 数'}></meter> {load}</td><td>{p(load / tokenCount)}</td></tr>
      {/each}</tbody>
    </table>
  </div>
  <p class="lab-note">覆盖率以本批 token 数为分母。一个 token 可分给多个专家，所以各专家覆盖率之和可大于 100%。此处的专家参与率和负载来自分配记录，GPU 利用率需另行测量。</p>
</section>
