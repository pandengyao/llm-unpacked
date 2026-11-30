<script lang="ts">
  import { onMount, type Snippet } from 'svelte';
  let { children }: { children: Snippet } = $props();
  let ready = $state(false);
  onMount(() => { ready = true; });
</script>

<fieldset disabled={!ready} aria-busy={!ready}>
  {@render children()}
</fieldset>

<style>
  fieldset { display:contents; }
  fieldset[disabled] :global(button) { opacity:.55; cursor:default; }
</style>
