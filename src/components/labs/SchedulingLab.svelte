<script lang="ts">
  import LabFrame from './LabFrame.svelte';
  import { schedule, type RequestInput } from '../../lib/labs/scheduling.ts';
  import { fmtBytes } from '../../data/kv';

  const initial = [
    { id: 'A', arrival: 0, prompt: 24, generate: 7 },
    { id: 'B', arrival: 0, prompt: 8, generate: 2 },
    { id: 'C', arrival: 2000, prompt: 12, generate: 4 },
    { id: 'D', arrival: 5000, prompt: 16, generate: 3 },
  ];
  let requests = $state(initial.map((request) => ({ ...request })));
  let cap = $state(2);
  let chunk = $state(16);
  let policy = $state<'static' | 'continuous'>('continuous');
  let step = $state(0);
  let jump = $state(0);

  const result = $derived(schedule(requests, cap, chunk, policy));
  const alternate = $derived(schedule(requests, cap, chunk, policy === 'static' ? 'continuous' : 'static'));
  const labels = $derived(result.events.map(({ work }, i) => (i + 1) + ' · ' + (work.length ? work.map(({ id }) => id).join(' + ') : 'GPU 空闲')));
  const selected = $derived(Math.min(step, result.events.length - 1));
  const event = $derived(result.events[selected]);
  const status = { future: '未到达', queued: '排队', prefill: '准备预填充', decode: '准备解码', done: '完成' };
  const ms = (us: number | null) => us === null ? '—' : (us / 1000).toFixed(2) + ' ms';
  const mem = (bytes: number) => {
    if (!bytes) return '0 B';
    const fmt = fmtBytes(bytes);
    return fmt.v + ' ' + fmt.unit;
  };
  const fields = [
    { key: 'arrival', label: '到达时间（ms）', min: 0, max: 30, factor: 1000 },
    { key: 'prompt', label: 'Prompt 长度', min: 1, max: 64, factor: 1 },
    { key: 'generate', label: '生成长度', min: 1, max: 16, factor: 1 },
  ] as const;

  function update(index: number, field: (typeof fields)[number], target: HTMLInputElement) {
    const n = target.valueAsNumber;
    if (Number.isFinite(n)) requests[index][field.key] = Math.max(field.min, Math.min(field.max, Math.round(n))) * field.factor;
  }

  function reset() {
    requests = initial.map((request) => ({ ...request }));
    cap = 2; chunk = 16; policy = 'continuous';
  }

  const title = (task: { id: RequestInput['id']; phase: 'prefill' | 'decode'; inputTokens: number }) =>
    task.id + ' · ' + (task.phase === 'prefill' ? 'Prefill ' + task.inputTokens + ' token' : 'Decode 1 token');
</script>

<div class="lab-params">
  <label>调度策略 <select bind:value={policy}><option value="continuous">连续批处理</option><option value="static">静态批处理</option></select></label>
  <label>批次槽位 <select bind:value={cap}>{#each [1, 2, 3, 4] as n}<option value={n}>{n}</option>{/each}</select></label>
  <label>每请求的预填充分块 <select bind:value={chunk}>{#each [4, 8, 16, 32, 64] as n}<option value={n}>{n} token</option>{/each}</select></label>
</div>
<details class="request-controls">
  <summary>编辑请求到达时间与长度</summary>
  <div class="lab-overflow" role="region" aria-label="请求参数" tabindex="0">
    <table class="lab-table">
      <thead><tr><th scope="col">请求</th>{#each fields as field}<th scope="col">{field.label}</th>{/each}</tr></thead>
      <tbody>{#each requests as request, index (request.id)}
        <tr><th scope="row">{request.id}</th>
          {#each fields as field}
            <td><input type="number" aria-label={request.id + ' ' + field.label} min={field.min} max={field.max} value={request[field.key] / field.factor}
              oninput={(e) => update(index, field, e.currentTarget)} onblur={(e) => { e.currentTarget.value = String(request[field.key] / field.factor); }} /></td>
          {/each}
        </tr>
      {/each}</tbody>
    </table>
  </div>
</details>

<LabFrame id="schedule" stages={labels} bind:step compact revision={JSON.stringify([requests, cap, chunk, policy, jump])} {reset}>
  <label class="inline-param">查看批次或空闲区间 <select value={selected} onchange={(e) => { step = +e.currentTarget.value; jump++; }}>{#each labels as label, index}<option value={index}>{label}</option>{/each}</select></label>
  <p><strong>{ms(event.start)} → {ms(event.end)}</strong>。
    {event.work.length ? event.work.map(title).join(' · ') + '。' : '队列无可执行请求，时间直接推进到下一个到达事件。'}</p>
  <div class="timeline-legend"><span><i></i>Prefill</span><span><i class="decode"></i>Decode</span><span>描边标出当前批次</span></div>
  <div class="lab-overflow" role="region" tabindex="0" aria-label="GPU 执行时间线">
    <div class="timeline">
      {#each requests as request (request.id)}
        <div class="track" aria-hidden="true"><b>{request.id}</b><div class="track-data">
          <span class="arrival" title={'到达 ' + ms(request.arrival)} style:left={request.arrival / result.metrics.end * 100 + '%'}></span>
          {#each result.events as batch, index}
            {@const task = batch.work.find((work) => work.id === request.id)}
            {#if task}<span class="timeline-bar" class:decode={task.phase === 'decode'} class:playing-event={index === selected}
              title={title(task) + ' · ' + ms(batch.start) + ' → ' + ms(batch.end)}
              style:left={batch.start / result.metrics.end * 100 + '%'}
              style:width={(batch.end - batch.start) / result.metrics.end * 100 + '%'}></span>{/if}
          {/each}
        </div></div>
      {/each}
      <div class="timeline-axis"><span>0 ms</span><span>{ms(result.metrics.end / 2)}</span><span>{ms(result.metrics.end)}</span></div>
    </div>
  </div>
  <dl class="lab-metrics">
    <div><dt>本批末释放前 KV</dt><dd>{mem(event.peakBytes)}</dd></div>
    <div><dt>释放后仍驻留的 KV</dt><dd>{mem(event.residentBytes)}</dd></div>
  </dl>
  <div class="lab-overflow" role="region" tabindex="0" aria-label="批次结束后的请求状态">
    <table class="lab-table">
      <thead><tr><th scope="col">请求</th><th scope="col">本批结束时</th><th scope="col">已读 Prompt</th><th scope="col">已生成</th><th scope="col">仍缓存的位置</th></tr></thead>
      <tbody>{#each event.state as item}
        <tr><th scope="row">{item.id}</th><td>{status[item.status]}</td><td>{item.prefilled}</td><td>{item.emitted}</td><td>{item.retained}</td></tr>
      {/each}</tbody>
    </table>
  </div>
  <p class="lab-note">预填充读完 Prompt 时产生首个输出。每次 Decode 消费上一次输出，再产生一个 token。缓存按单请求 16 层、4 个 KV 头、每头 128 维、BF16 计算，请求完成立刻释放。</p>
</LabFrame>

<section class="lab-extension" aria-labelledby="timing-title">
  <h2 id="timing-title">整段模拟的指标</h2>
  <p>同一批请求的对照策略为「{policy === 'static' ? '连续批处理' : '静态批处理'}」。以下读数等所有请求完成后统计。</p>
  <dl class="lab-metrics">
    <div><dt>平均 TTFT</dt><dd>{ms(result.metrics.ttft)}</dd></div>
    <div><dt>平均 TPOT</dt><dd>{ms(result.metrics.tpot)}</dd></div>
    <div><dt>输出吞吐</dt><dd>{result.metrics.throughput.toFixed(1)} token/s</dd></div>
    <div><dt>平均延迟</dt><dd>{ms(result.metrics.latency)}</dd></div>
    <div><dt>P95 延迟</dt><dd>{ms(result.metrics.p95)}</dd></div>
    <div><dt>KV 载荷峰值</dt><dd>{mem(result.metrics.peakBytes)}</dd></div>
  </dl>
  <p class="lab-note">对照策略的平均 TTFT 为 {ms(alternate.metrics.ttft)}，P95 为 {ms(alternate.metrics.p95)}，输出吞吐为 {alternate.metrics.throughput.toFixed(1)} token/s。</p>
  <div class="lab-overflow" role="region" tabindex="0" aria-label="逐请求时间与延迟">
    <table class="lab-table">
      <thead><tr><th scope="col">请求</th><th scope="col">入批</th><th scope="col">首 token</th><th scope="col">完成</th><th scope="col">TTFT</th><th scope="col">TPOT</th><th scope="col">端到端延迟</th></tr></thead>
      <tbody>{#each result.requests as request}
        <tr><th scope="row">{request.id}</th><td>{ms(request.admitted)}</td><td>{ms(request.emitted[0])}</td><td>{ms(request.completed)}</td><td>{ms(request.ttft)}</td><td>{ms(request.tpot)}</td><td>{ms(request.latency)}</td></tr>
      {/each}</tbody>
    </table>
  </div>
  <p class="lab-note">TTFT 为到达至首 token。TPOT 为首尾输出间的时间除以间隔数，单 token 请求不参加 TPOT 平均。P95 取延迟升序中的 ⌈0.95 × 请求数⌉ 位。吞吐用所有输出 token 除以首个到达至最后完成的秒数。</p>
</section>

<style>
  .request-controls { margin: 0 0 .9rem; padding: .68rem .8rem; background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-md); }
  .request-controls summary { cursor: pointer; font-size: .87rem; }
  .request-controls .lab-overflow { margin-top: .7rem; }
  .timeline { min-inline-size: 24rem; padding: .3rem .35rem; }
  .track { display: grid; grid-template-columns: 2rem 1fr; align-items: center; min-height: 1.65rem; }
  .track b { font-size: .77rem; }
  .track-data { height: .95rem; position: relative; background: var(--fig-fill); border: 1px solid var(--fig-line); }
  .arrival { position: absolute; top: -3px; bottom: -3px; border-inline-start: 1px dashed var(--fig-ink); z-index: 2; }
  .timeline-bar { position: absolute; top: 1px; bottom: 1px; background: color-mix(in srgb, var(--fig-ink) 24%, var(--surface)); border-inline-end: 1px solid var(--surface); }
  .timeline-bar.decode, i.decode { background: var(--fig-soft); }
  .timeline-bar.playing-event { outline: 1px solid var(--fig-ink); outline-offset: 1px; z-index: 1; }
  .timeline-axis { display: flex; justify-content: space-between; margin-left: 2rem; font-size: .77rem; color: var(--soft); font-variant-numeric: tabular-nums; }
  .timeline-legend { display: flex; gap: .4rem 1rem; flex-wrap: wrap; font-size: .78rem; color: var(--soft); }
  .timeline-legend i { display: inline-block; width: .8rem; height: .55rem; margin-inline-end: .35rem; background: color-mix(in srgb, var(--fig-ink) 24%, var(--surface)); }
</style>
