<script lang="ts">
  import LabFrame from './LabFrame.svelte';
  import Matrix from './Matrix.svelte';
  import { prefill, sample, tokenize, vocab, QUERY_HEADS, HIDDEN, HEAD_DIM } from '../../lib/labs/toy.ts';

  const initial = '我想读一本书';
  const stages = ['Prompt', '分词与 ID', 'Embedding', 'Transformer Block', 'Attention', 'KV Cache', 'Logits', 'Sampling', 'Generated Token'];
  let prompt = $state(initial);
  let temperature = $state(1);
  let draw = $state(.42);
  let head = $state(0);
  let step = $state(0);

  const segmented = $derived(tokenize(prompt));
  const ids = $derived(segmented.tokens.map((token) => token.id));
  const trace = $derived(prefill(ids).trace);
  const lastToken = $derived(segmented.tokens.at(-1)!);
  const output = $derived(sample(trace.logits, temperature, draw));
  const tokens = $derived(segmented.tokens.map(({ text }) => text));
  const percent = (p: number) => (p * 100).toFixed(2) + '%';
  const interval = ({ low, high }: { low: number; high: number }) => '[' + low.toFixed(4) + ', ' + high.toFixed(4) + ')';

  function reset() { prompt = initial; temperature = 1; draw = .42; head = 0; }
</script>

<div class="lab-params">
  <label class="wide-param">提示词 <input type="text" maxlength="90" bind:value={prompt} /></label>
  <label>采样温度 <select bind:value={temperature}>{#each [0, .25, .5, 1, 1.5, 2] as t}<option value={t}>{t}</option>{/each}</select></label>
  <label>抽样数 u <span><input type="range" min="0" max="0.99" step="0.01" disabled={temperature === 0} bind:value={draw} /> <output>{draw.toFixed(2)}</output></span></label>
</div>
<LabFrame id="next-token" {stages} bind:step revision={[prompt, temperature, draw, head].join('|')} {reset}>
  {#if step <= 1}
    {#if step === 0}<p>模型接收字符串「{prompt || '空提示'}」。输入一个新提示，再走到分词。其余步骤沿同一次计算读取结果。</p>
    {:else}<p>分词器从左到右匹配小词表，优先取最长词片。空白跳过，未知字符记为 ID 1，空输入使用 ID 0。</p>{/if}
    <div class="token-line" aria-label="词片和 ID">{#each segmented.tokens as token}<span>{token.text} <small>#{token.id}</small></span>{/each}</div>
    <p class="lab-note">Token IDs · [{ids.join(', ')}]。{segmented.remaining ? '仅使用前 8 个 token。' : '每次前向只处理已经读入的词片。'}</p>
  {:else if step === 2}
    <p>用最后一个词片「{lastToken.text}」的 ID {lastToken.id} 查输入表。表有 {vocab.length} 行，每行 {HIDDEN} 个数。下面显示最后一行输入的三个中间量。</p>
    <div class="matrix-grid"><Matrix label="查表结果" data={[trace.embed]} /><Matrix label="加法位置向量" data={[trace.positions]} /><Matrix label="相加后的输入" data={[trace.input]} /></div>
  {:else if step === 3}
    <p>一层预归一化 Transformer。RMSNorm 后分别投影到 Q、K、V。每个子层的结果经投影或 FFN 后加回残差。当前跟踪最后一个位置，每个位置有 {QUERY_HEADS} 个查询头，每头 {HEAD_DIM} 维。</p>
    <div class="matrix-grid"><Matrix label="归一化后的输入" data={[trace.normalized]} /><Matrix label="当前 token 的 Q" data={trace.q} tone="query" /><Matrix label="当前 token 的 K" data={trace.row.k} tone="key" /><Matrix label="当前 token 的 V" data={trace.row.v} tone="value" /></div>
  {:else if step === 4}
    <label class="inline-param">注意力头 <select bind:value={head}>{#each trace.read as _, i}<option value={i}>头 {i + 1}</option>{/each}</select></label>
    <p>最后一个位置的查询只能看到已读位置，权重这一行有 {tokens.length} 列，每列对应一个位置的键。分数除以头维度的平方根，再沿位置取 Softmax。四个头的输出拼接后形状为 1 × {HIDDEN}。</p>
    <div class="matrix-grid"><Matrix label="缩放分数" data={trace.read[head].scaled} columnNames={tokens} /><Matrix label="注意力权重" data={trace.read[head].weights} columnNames={tokens} tone="weight" /><Matrix label="当前头的加权值" data={trace.read[head].output} tone="value" /></div>
    <Matrix label="四头拼接" data={[trace.context]} />
  {:else if step === 5}
    <label class="inline-param">缓存中的头 <select bind:value={head}>{#each trace.read as _, i}<option value={i}>头 {i + 1}</option>{/each}</select></label>
    <p>Prefill 结束后 K 和 V 各为 <strong>1 × {QUERY_HEADS} × {tokens.length} × {HEAD_DIM}</strong>。前向已经把提示词的 K/V 写入，屏幕中的头只取其中一片。后续解码会向同一个缓存继续追加。</p>
    <div class="matrix-grid"><Matrix label="缓存 K" data={trace.cache.map(({ k }) => k[head])} rowNames={tokens} tone="key" /><Matrix label="缓存 V" data={trace.cache.map(({ v }) => v[head])} rowNames={tokens} tone="value" /></div>
  {:else if step === 6}
    <p>注意力的输出投影加回残差。FFN 先把维度扩到 12、经过 ReLU、再投回 8 维并加回。最后一次 RMSNorm 后，与词表的每行做点积得到一个 logit。</p>
    <div class="matrix-grid">
      <Matrix label="注意力残差" data={[trace.residual]} />
      <Matrix label="FFN ReLU" data={[trace.activated]} />
      <Matrix label="Block 输出" data={[trace.output]} />
      <Matrix label="Logits" data={trace.logits.map((value) => [value])} rowNames={[...vocab]} />
    </div>
  {:else if step === 7}
    <p>{temperature ? '只对普通词的 logits 除以温度、取 Softmax。用同一个抽样数 u = ' + draw.toFixed(2) + ' 落到第一个累计概率大于它的词片。' : '当前温度为 0，直接取普通词里最大 logit，抽样数不参与选择。'} 两个特殊 ID 只用于输入。</p>
    {#if temperature}<p class="lab-note">当前选中「{vocab[output.id]}」。抽样数 {draw.toFixed(2)} 落在 {interval(output.intervals[output.id])}，区间端点显示到四位小数。</p>{/if}
    <div class="lab-overflow" role="region" tabindex="0" aria-label="词表概率">
      <table class="lab-table"><thead><tr><th scope="col">词片</th><th scope="col">Logit</th><th scope="col">采样概率</th>{#if temperature}<th scope="col">累计概率区间</th>{/if}</tr></thead>
        <tbody>{#each vocab as token, i}<tr><th scope="row" data-selected={i === output.id}>{token}{i === output.id ? ' · 选中' : ''}</th><td>{trace.logits[i].toFixed(4)}</td><td><meter min="0" max="1" value={output.probabilities[i]} aria-label={token + '采样概率'}></meter> {percent(output.probabilities[i])}</td>{#if temperature}<td>{output.probabilities[i] ? interval(output.intervals[i]) : '—'}</td>{/if}</tr>{/each}</tbody>
      </table>
    </div>
  {:else}
    <p>这一轮生成了 <strong>「{vocab[output.id]}」</strong>（ID {output.id}，采样概率 {percent(output.probabilities[output.id])}）。下一轮将这个 ID 喂回模型，才会把它的 K/V 写进缓存。</p>
    <div class="token-line" aria-label="提示词与新生成的词片">
      {#each segmented.tokens as token}<span>{token.text} <small>#{token.id}</small></span>{/each}
      <span class="reused">{vocab[output.id]} <small>#{output.id} · 新生成</small></span>
    </div>
    <p><a href={import.meta.env.BASE_URL + 'labs/kv-cache/'}>用独立示例查看逐 token 解码 →</a></p>
  {/if}
</LabFrame>
