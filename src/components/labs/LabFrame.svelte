<script lang="ts">
  import { untrack, type Snippet } from 'svelte';

  let { stages, step = $bindable(0), revision = '', reset, id, compact = false, children }: {
    stages: string[];
    step?: number;
    revision?: string;
    reset: () => void;
    id: string;
    compact?: boolean;
    children: Snippet;
  } = $props();

  let playing = $state(false);
  let strip = $state<HTMLDivElement>();
  const last = $derived(stages.length - 1);

  const playbackLabel = $derived(playing ? '暂停' : step === last ? '重播' : '播放');

  function togglePlayback() {
    if (!playing && step === last) step = 0;
    playing = !playing;
  }

  function jump(index: number) {
    playing = false;
    step = index;
  }

  $effect(() => {
    // Editing an input stops playback before the next timed step.
    void revision;
    playing = false;
    const end = last;
    if (untrack(() => step) > end) step = end;
  });

  $effect(() => {
    const button = strip?.children[step];
    if (!strip || !button || strip.scrollWidth <= strip.clientWidth) return;
    const bounds = strip.getBoundingClientRect();
    const active = button.getBoundingClientRect();
    if (active.right > bounds.right) strip.scrollLeft += active.right - bounds.right + 8;
    if (active.left < bounds.left) strip.scrollLeft += active.left - bounds.left - 8;
  });

  $effect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      if (step < last) step++;
      if (step === last) playing = false;
    }, 1050);
    return () => window.clearInterval(timer);
  });
</script>

<svelte:window onpagehide={() => playing = false} />

<section class="lab-frame" aria-label="计算过程">
  <div class="lab-controls">
    <div class="lab-buttons" role="group" aria-label="播放控制">
      <button type="button" class="chip-btn" disabled={last === 0} onclick={togglePlayback}>{playbackLabel}</button>
      <button type="button" class="chip-btn" disabled={step === 0} onclick={() => jump(step - 1)}>上一步</button>
      <button type="button" class="chip-btn" data-active="true" disabled={step === last} onclick={() => jump(step + 1)}>下一步</button>
      <button type="button" class="chip-btn restore" onclick={() => { jump(0); reset(); }}>恢复默认</button>
    </div>
    <p id={id + '-status'} class="step-status" aria-live={playing ? 'off' : 'polite'} aria-atomic="true">当前 · {stages[step] ?? stages[0]}</p>
  </div>
  {#if !compact}<div class="lab-steps" bind:this={strip} role="group" aria-label="跳到步骤">
    {#each stages as stage, index (stage)}
      <button type="button" class="chip-btn" aria-current={step === index ? 'step' : undefined} data-active={step === index ? 'true' : undefined} onclick={() => jump(index)}>{stage}</button>
    {/each}
  </div>{/if}
  <div class="lab-stage" aria-labelledby={id + '-status'}>
    {@render children()}
  </div>
</section>
