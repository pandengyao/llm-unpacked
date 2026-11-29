<script lang="ts">
  import data from '../token-bpe.json';
  import { label } from './trace';
  const input = data.samples[4];
  const bytes = Array.from(new TextEncoder().encode(input.text), n => n.toString(16).padStart(2,'0'));
  const vocabulary = new Map(Object.entries(data.ids).map(([hex, id]) => [id, hex]));
  const methods = [
    {name:'按字节', pieces:bytes.map(h => h.toUpperCase()), ids:bytes.map(h => parseInt(h,16)), note:'每个 UTF-8 字节占一个位置。这里直接用字节值 0–255 作编号。'},
    {name:'按字', pieces:[...input.text], ids:[0,1,2], note:'每个 Unicode 码点占一个位置。这里为三个字各设一行，编号为教学示例。'},
    {name:'按词', pieces:['模型','〈未知〉'], ids:[1,0], note:'示例词表只收录“模型”和未知项。换一个未收录的字也会落到同一行。'},
    {name:'Qwen3 BPE', pieces:input.expected.map(id => label(vocabulary.get(id)!)), ids:input.expected, note:'“模型”共用一个位置，“龘”占两个。两个字节片段拼回去，仍是原来的字。'},
  ];
  let mode = $state(3), selected = $state(0);
  const route = $derived(methods[mode]), n = $derived(route.ids.length);
</script>

<figure class="routes" aria-label="比较同一串文字的四种切法">
  <div class="head"><strong>同一串文字</strong><b>模型龘</b></div>
  <div class="switch" role="group" aria-label="切分方法">{#each methods as m,i}
    <button type="button" aria-pressed={i === mode} onclick={() => { mode=i; selected=0; }}>{m.name}</button>
  {/each}</div>
  <div class="tokens" role="group" aria-label="选择片段查看 Embedding 行">
    {#each route.pieces as p,i}<button type="button" style={'--tone:var(--c-obj-'+(i%4+1)+')'} aria-pressed={selected===i} onclick={() => selected=i}><small>位置 {i+1}</small>{p}</button>{/each}
  </div>
  <p class="note">{route.note}</p>
  <div class="panels">
    <div class="panel">
      <div class="label">Embedding 查表</div>
      <div class="lookup"><b>{route.pieces[selected]}</b><span>→</span><code>ID {route.ids[selected]}</code></div>
      <div class="vector"><span>第 {route.ids[selected]} 行</span><i></i><i></i><i></i><em>…</em><i></i></div>
      <small>{mode===3 ? 'Qwen3-0.6B 每行 1,024 维，格子示意维度。' : '示意词表。每个位置按自己的 ID 取一行向量。'}</small>
    </div>
    <div class="panel">
      <div class="label">因果注意力 · 单头</div>
      <div class="causal">
        <svg viewBox="0 0 91 91" role="img" aria-label={'因果遮罩有 '+n*(n+1)/2+' 个可见位置对'}>
          {#each route.ids as _,i}{#each route.ids as _,j}
            <rect x={j*90/n} y={i*90/n} width={90/n-1.5} height={90/n-1.5} rx="1.5" class:valid={j<=i} class:chosen={i===selected && j<=i} />
          {/each}{/each}
        </svg>
        <div><strong>{n*(n+1)/2}</strong> 个可见位置对<br/><small>{n} 个位置 · 计入自身<br/>描边是位置 {selected+1} 可看的前文与自身</small></div>
      </div>
    </div>
  </div>
  <figcaption>比较切法对序列长度的影响。方格统计可见的注意力关系；实际耗时取决于模型和内核。</figcaption>
</figure>
<style>
  .routes { margin:1rem 0 1.5rem; background:var(--surface); border:1px solid var(--rule); border-radius:var(--r-lg); overflow:hidden; font:.88rem/1.5 var(--font-ui); }
  .head,.switch,.tokens,.note,.panels { margin-inline:clamp(.9rem,2vw,1.5rem); }
  .head { display:flex; align-items:baseline; gap:1rem; padding:1.15rem 0 .7rem; }
  .head strong,.label { font-size:.82rem; color:var(--soft); } .head b { font:600 1.6rem var(--font-serif); }
  button { color:var(--text); background:var(--bg); border:1px solid var(--line); border-radius:var(--r-sm); font:inherit; cursor:pointer; }
  .switch,.tokens { display:flex; flex-wrap:wrap; gap:.35rem; }
  .switch button { padding:.35rem .65rem; } .switch button[aria-pressed=true] { background:var(--brand-wash); border-color:var(--brand); color:var(--brand); }
  .tokens { margin-top:1rem; } .tokens button { min-width:3.3rem; padding:.32rem .52rem; border-color:color-mix(in srgb,var(--tone) 65%,var(--surface)); background:color-mix(in srgb,var(--tone) 10%,var(--surface)); font:600 .96rem var(--font-code); }
  .tokens button[aria-pressed=true] { outline:2px solid var(--fig-ink); outline-offset:-2px; }
  .tokens small { display:block; font:.67rem/1.65 var(--font-ui); color:var(--soft); }
  .routes p.note { margin:.65rem clamp(.9rem,2vw,1.5rem) .9rem; min-height:2.7em; font-size:.86rem; }
  .panels { display:grid; grid-template-columns:1fr 1fr; border-block-start:1px solid var(--line); padding-block:1rem; }
  .panel { min-width:0; } .panel+.panel { padding-left:1rem; border-left:1px solid var(--line); }
  .lookup,.vector,.causal { display:flex; align-items:center; gap:.5rem; margin:.65rem 0; flex-wrap:wrap; }
  .lookup code { font:.85rem var(--font-code); }
  .vector span { font-size:.78rem; margin-right:.2rem; } .vector { gap:.2rem; } .vector i { width:1.1rem; height:1.2rem; background:var(--fig-fill); border:1px solid var(--fig-soft); }
  .vector em { font-style:normal; } .panel small,figcaption { font-size:.74rem; color:var(--soft); } .causal { gap:.75rem; flex-wrap:nowrap; } .causal strong { font:650 1.5rem var(--font-display); } .causal svg { flex:none; width:4.8rem; } rect { fill:var(--surface); stroke:var(--line); } rect.valid { fill:var(--fig-line); } rect.chosen { fill:var(--fig-soft); stroke:var(--fig-ink); }
  figcaption { background:var(--bg); padding:.65rem 1rem; border-top:1px solid var(--line); }
  @media(max-width:42rem) { .panels { grid-template-columns:1fr; gap:1rem; } .panel+.panel { padding:.75rem 0 0; border:0; border-top:1px solid var(--line); } }
</style>
