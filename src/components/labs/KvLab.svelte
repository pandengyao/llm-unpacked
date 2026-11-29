<script lang="ts">
  import LabFrame from './LabFrame.svelte';
  import Matrix from './Matrix.svelte';
  import { kvCapacity } from '../../lib/labs/math.ts';
  import { generation, prefill, tokenize, vocab, QUERY_HEADS, HEAD_DIM } from '../../lib/labs/toy.ts';
  import { fmtBytes } from '../../data/kv';

  const example = '我想读一本书';
  const sizes = [128, 512, 2048, 2050, 8192, 32768];
  const stages = ['提示与前缀', 'Prefill', 'Decode 1', 'Decode 2', 'Decode 3'];
  let prompt = $state(example);
  let previous = $state('我想读一本小说');
  let groups = $state(2);
  let group = $state(0);
  let batch = $state(4);
  let length = $state(2048);
  let bytes = $state(2);
  let block = $state(16);
  let step = $state(0);

  const input = $derived(tokenize(prompt));
  const ids = $derived(input.tokens.map((token) => token.id));
  const prefix = $derived(previous ? prefill(tokenize(previous).tokens.map((token) => token.id), groups).trace.cache : []);
  const run = $derived(generation(ids, groups, prefix, 4));
  const state = $derived(step ? run.states[step - 1] : null);
  const trace = $derived(state?.trace);
  const visibleGroup = $derived(Math.min(group, groups - 1));
  const current = $derived(kvCapacity(1, trace?.cache.length ?? 0, 1, groups, HEAD_DIM, 2, 4));
  const capacities = $derived([4, 2, 1].map((heads) => kvCapacity(batch, length, 16, heads, 128, bytes, block)));
  const error = $derived.by(() => {
    if (!trace) return 0;
    const recomputed = prefill(trace.cache.map(({ id }) => id), groups).trace;
    return Math.max(...trace.logits.map((value, i) => Math.abs(value - recomputed.logits[i])));
  });

  const pretty = (n: number) => {
    if (n < 1024) return n + ' B';
    const result = fmtBytes(n);
    return result.v + ' ' + result.unit;
  };

  function reset() {
    prompt = example; previous = '我想读一本小说'; groups = 2; group = 0;
    batch = 4; length = 2048; bytes = 2; block = 16;
  }
</script>

<div class="lab-params">
  <label class="wide-param">提示词 <input type="text" maxlength="90" bind:value={prompt} /></label>
  <label>先前保存的前缀
    <select bind:value={previous}>
      <option value="我想读一本小说">我想读一本小说</option>
      <option value="今天学习模型">今天学习模型</option>
      <option value="">无缓存</option>
    </select>
  </label>
  <label>KV 头共享 <select bind:value={groups}><option value={4}>MHA · 4 个 KV 头</option><option value={2}>GQA · 2 个 KV 头</option><option value={1}>MQA · 1 个 KV 头</option></select></label>
</div>

<LabFrame id="kv" {stages} bind:step revision={[prompt, previous, groups].join('|')} {reset}>
  {#if !trace}
    <p>逐个比较两条提示的 token ID。从开头连续相同的部分才可复用。这个实现保留最后一个查询位置，以便算出首个输出的 logits。</p>
    <div class="token-line" aria-label="输入 token">
      {#each input.tokens as token, i}<span class:reused={i < run.hit}>{token.text} <small>#{token.id}{i < run.hit ? ' · 命中' : ' · 待写入'}</small></span>{/each}
    </div>
    <p class="lab-note">Prefill 可复用 {run.hit} / {ids.length} 个位置。{input.remaining ? '仅使用前 8 个 token。' : '未知字符映射到同一个未知 ID。'}</p>
  {:else}
    {#if step === 1}
      <p>Prefill 读取 {run.hit} 个可复用位置，计算并写入另外 {ids.length - run.hit} 个位置。从最后一个位置直接预测第一个输出 token。</p>
    {:else}
      <p>把上一步预测的「{vocab[trace.row.id]}」作为新输入。只投影这个位置的 Q、K、V，再沿同一组历史 K/V 计算注意力。</p>
    {/if}
    <dl class="lab-metrics">
      <div><dt>生成序列</dt><dd>{run.states.slice(0, step).map(({ next }) => vocab[next]).join(' · ')}</dd></div>
      <div><dt>两张缓存的单张形状</dt><dd>1 × {groups} × {trace.cache.length} × {HEAD_DIM}</dd></div>
      <div><dt>当前逻辑载荷 · BF16</dt><dd>{pretty(current.payload)}</dd></div>
      <div><dt>与从头重算的 logits 最大误差</dt><dd>{error.toExponential(2)}</dd></div>
    </dl>
    <p class="lab-note">形状为序列数 × KV 头数 × 已处理位置 × 头维度。刚生成的「{vocab[state!.next]}」尚未写入，下一步才作为输入。</p>
    <label class="inline-param">查看 KV 头 <select value={visibleGroup} onchange={(event) => group = +event.currentTarget.value}>{#each Array.from({ length: groups }, (_, i) => i) as i}<option value={i}>头 {i + 1}</option>{/each}</select></label>
    <div class="matrix-grid">
      <Matrix label="K" tone="key" data={trace.cache.map(({ k }) => k[visibleGroup])} rowNames={trace.cache.map(({ id }, i) => (i + 1) + ' · ' + vocab[id])} />
      <Matrix label="V" tone="value" data={trace.cache.map(({ v }) => v[visibleGroup])} rowNames={trace.cache.map(({ id }, i) => (i + 1) + ' · ' + vocab[id])} />
    </div>
  {/if}
</LabFrame>

<section class="lab-extension" aria-labelledby="capacity-title">
  <h2 id="capacity-title">同一张量布局的容量对照</h2>
  <p>固定 16 层、4 个 Q 头、每头 128 维。把序列数或长度翻倍，再检查三种头分组的逻辑载荷。每条序列独立分块。</p>
  <div class="lab-params">
    <label>序列数 B <select bind:value={batch}>{#each [1, 2, 4, 8, 16, 32] as b}<option value={b}>{b}</option>{/each}</select></label>
    <label>序列长度 T <select bind:value={length}>{#each sizes as size}<option value={size}>{size} token</option>{/each}</select></label>
    <label>KV 精度 <select bind:value={bytes}><option value={1}>8 位</option><option value={2}>16 位</option><option value={4}>32 位</option></select></label>
    <label>每块位置数 <select bind:value={block}>{#each [8, 16, 32] as b}<option value={b}>{b}</option>{/each}</select></label>
  </div>
  <div class="lab-overflow" role="region" tabindex="0" aria-label="KV 容量对照">
    <table class="lab-table">
      <thead><tr><th scope="col">类型</th><th scope="col">逻辑 K/V</th><th scope="col">按块预留</th><th scope="col">末块空位</th><th scope="col">块表估算</th></tr></thead>
      <tbody>{#each capacities as capacity, index}
        <tr><th scope="row">{['MHA · 4', 'GQA · 2', 'MQA · 1'][index]}</th><td>{pretty(capacity.payload)}</td><td>{pretty(capacity.reserved)}</td><td>{pretty(capacity.slack)}</td><td>{capacity.blocks} × 4 B = {pretty(capacity.tableBytes)}</td></tr>
      {/each}</tbody>
    </table>
  </div>
  <p class="lab-note">逻辑载荷 = 2 × B × T × 层数 × KV 头数 × 每头维度 × 每元素字节数。块预留包含尾部空位。块表只假设每条映射一个 32 位整数。实际显存另含排布、量化辅助数据、权重、激活与工作区。上面的数值前向使用浏览器 FP64，容量计算按选择的存储位宽。</p>
</section>
