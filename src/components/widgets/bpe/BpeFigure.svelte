<script lang="ts">
  // 分词页的一张图。图的逻辑在同目录的 s*.js / sc.js（直接操作 DOM 的逐帧动画），这里只搭外壳、在浏览器里挂上去。
  // 场景模块用到 matchMedia、document，所以只在 onMount 里动态加载，不在服务端执行。
  import { onMount } from 'svelte';
  import './bpe.css';
  import './scenes.css';

  type Scene = 's0' | 'sc' | 's1' | 's2' | 's3' | 's4' | 's5' | 's6' | 's7';
  let { scene, label, caption = '' }: { scene: Scene; label: string; caption?: string } = $props();

  const loaders: Record<Scene, () => Promise<{ default: (el: HTMLElement) => void }>> = {
    s0: () => import('./s0.js'), sc: () => import('./sc.js'), s1: () => import('./s1.js'),
    s2: () => import('./s2.js'), s3: () => import('./s3.js'), s4: () => import('./s4.js'),
    s5: () => import('./s5.js'), s6: () => import('./s6.js'), s7: () => import('./s7.js'),
  };

  let el: HTMLElement;
  onMount(() => {
    let alive = true;
    loaders[scene]().then((m) => { if (alive) m.default(el); });
    return () => { alive = false; };
  });
</script>

<figure class="figure bpe bpe-{scene}" bind:this={el}>
  <div class="figure-body">
    <p class="fig-label">{label}</p>
    {#if scene === 's3'}<div class="pick"></div>{/if}
    <div class="stage"></div>
    <p class="cap" aria-live="polite"></p>
    <div class="ctl"></div>
  </div>
  {#if caption}<figcaption class="caption">{caption}</figcaption>{/if}
</figure>
