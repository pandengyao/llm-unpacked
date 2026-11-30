<script lang="ts">
  import ReadyControls from './ReadyControls.svelte';
  import { buildTrace,label } from './trace';
  let order = $state(0);
  const pairs = [['62','63'],['61','62']];
  const vocab = { '61':0, '62':1, '63':2, '6162':3, '6263':4 };
  const sample = { text:'abc', segments:['abc'], expected:[] };
  const traces = [pairs,[...pairs].reverse()].map(list => buildTrace(sample,
    list.map(([a,b],rank) => [a,b,rank]),vocab).frames.at(-1)!.pieces.map(p => label(p.hex)));
  // Longest-match from the current position, with BERT-style continuation markers.
  const wordVocab = new Set(['a','ab','##b','##c','##bc']);
  function wordPieces(text:string) {
    const pieces:string[] = [];
    for(let start=0;start<text.length;) {
      let end=text.length;
      const token = () => (start ? '##' : '') + text.slice(start,end);
      while(end>start && !wordVocab.has(token())) end--;
      if(end===start) return ['[UNK]'];
      pieces.push(token()); start=end;
    }
    return pieces;
  }
  const word = wordPieces(sample.text);
</script>

<ReadyControls>
<details class="compare">
  <summary>同样是 abc，BPE 和 WordPiece 会在哪儿切开？</summary>
  <div class="bench">
    <div class="orders" role="group" aria-label="改变示例 BPE 的规则顺序"><span>BPE 优先合并</span>
      {#each ['b + c','a + b'] as pair,i}<button type="button" aria-pressed={order===i} onclick={() => order=i}>{pair}</button>{/each}
    </div>
    {#each [traces[order],word] as row,i}
      <div class="cut"><b>{i ? 'WordPiece' : 'BPE'}</b>
        <div class="tape"><span>a</span><span>b</span><span>c</span><i style:left={row[0].length/3*100+'%'}></i></div>
        <code>{row.join(' │ ')}</code>
      </div>
    {/each}
    <p>BPE 依顺位合并。WordPiece 从左向右取最长匹配，教学词表含 a、ab、##b、##c、##bc。## 标记词中的片段。<a href="https://huggingface.co/learn/llm-course/en/chapter6/6">编码算法 ↗</a></p>
  </div>
</details>
</ReadyControls>

<style>
  .compare { margin:.8rem 0; border-block:1px solid var(--line); padding:.65rem 0; font:.88rem/1.55 var(--font-ui); }
  summary { cursor:pointer; font-weight:600; }
  .bench { padding:.75rem; margin-top:.55rem; border-radius:var(--r-sm); background:var(--surface); }
  .orders,.cut { display:flex; align-items:center; gap:.45rem; margin:.4rem 0; }
  .orders { flex-wrap:wrap; margin-bottom:.75rem; }
  .orders span,.bench p { font-size:.8rem; color:var(--soft); }
  button { padding:.35rem .6rem; background:var(--bg); color:var(--ink); border:1px solid var(--line); border-radius:.35rem; font:inherit; cursor:pointer; }
  [aria-pressed=true] { border-color:var(--brand); color:var(--brand); }
  .cut { display:grid; grid-template-columns:5.6rem minmax(4.5rem,12rem) 1fr; }
  .tape { display:flex; position:relative; border:1px solid var(--line); border-radius:3px; background:var(--bg); }
  .tape span { flex:1; text-align:center; padding:.35rem 0; font-family:var(--font-code); }
  .tape i { position:absolute; top:-2px; bottom:-2px; border-left:2px solid var(--fig-ink); }
  code { font:.81rem var(--font-code); white-space:nowrap; }
  .bench p { margin:.75rem 0 0; }
  @media(prefers-reduced-motion:no-preference) { .tape i { transition:left var(--dur-3) var(--ease-move); } }
</style>
