<script lang="ts">
  import { utf8Groups } from './trace';
  let { text, pause }: { text: string; pause: () => void } = $props();
  const chars = $derived([...new Set(Array.from(text))]);
  let index = $state(0), count = $state(1);
  const char = $derived(chars[index]);
  const groups = $derived(utf8Groups(char));
  const point = $derived('U+' + char.codePointAt(0)!.toString(16).toUpperCase().padStart(4,'0'));
  const name = (c: string) => c === ' ' ? '␣' : c === '𠀀' ? 'U+20000' : c;
</script>

<details class="lens" ontoggle={e => { if (e.currentTarget.open) pause(); }}>
  <summary>拆看 UTF-8 字节</summary>
  <div class="letters" role="group" aria-label="选择要解码的字符">
    {#each chars as c,i}<button type="button" aria-pressed={i === index} onclick={() => { index=i; count=1; }}>{name(c)}</button>{/each}
  </div>
  <div class="caption">点字节，依次拼入有效位</div>
  <div class="octets" role="group" aria-label="选择拼到第几个字节">
    {#each groups as g,i}
      <button type="button" class:included={i<count} aria-pressed={i+1===count} aria-label={'拼入前 '+(i+1)+' 个字节'} onclick={() => count=i+1}>
        <strong>{g.hex}</strong><span><i>{g.prefix}</i><b>{g.payload}</b></span>
      </button>
    {/each}
  </div>
  <div class="assembly" aria-live="polite">
    <span>有效位</span>
    <code>{#each groups as g,i}<b class:filled={i<count}>{i<count ? g.payload : '·'.repeat(g.payload.length)}</b>{/each}</code>
    <strong>{count === groups.length ? '→ '+point : '再拼 '+(groups.length-count)+' 组'}</strong>
  </div>
  <div class="caption">灰色前缀标明字节格式，剩余位按顺序组成 Unicode 码点。</div>
</details>

<style>
  .lens { padding:.55rem clamp(.85rem,2vw,1.5rem); border-bottom:1px solid var(--line); background:var(--surface); }
  summary { min-height:44px; line-height:44px; width:fit-content; cursor:pointer; font-weight:600; font-size:.8rem; color:var(--brand); }
  .letters,.octets,.assembly { display:flex; flex-wrap:wrap; align-items:center; gap:.35rem; margin:.55rem 0; }
  button { min-width:44px; min-height:44px; color:var(--ink); font:inherit; background:var(--bg); border:1px solid var(--rule); border-radius:.35rem; padding:.25rem .55rem; cursor:pointer; }
  .letters button[aria-pressed=true] { border-color:var(--brand); background:var(--brand-wash); }
  .caption,.assembly > span { font-size:.75rem; color:var(--soft); }
  .octets button { flex:1 1 4.5rem; max-width:8.6rem; padding:.4rem .2rem; }
  .octets strong,.octets span { display:block; font-family:var(--font-code); }
  .octets strong { font-size:1rem; } .octets span { font-size:.72rem; }
  .octets i { color:var(--soft); font-style:normal; font-weight:400; }
  .included b,.filled { background:color-mix(in srgb,var(--c-obj-1) 20%,var(--surface)); }
  .octets [aria-pressed=true] { border-color:var(--fig-ink); }
  .assembly code { display:inline-flex; flex-wrap:wrap; gap:2px; font:.81rem var(--font-code); }
  .assembly b { padding:.12rem .15rem; border-radius:2px; }
  .assembly strong { font:600 .79rem var(--font-code); }
  @media(prefers-reduced-motion:no-preference) { .filled { animation:join var(--dur-3) var(--ease-out); } @keyframes join { from { transform:translateY(-.4rem); opacity:.45; } } }
</style>
