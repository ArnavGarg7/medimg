<script lang="ts">
	import type { Snippet } from 'svelte';
	let { title, info, actions }: { title: Snippet; info?: Snippet; actions?: Snippet } = $props();
</script>

<header>
	<div class="t"><h1>{@render title()}</h1>{#if info}<p class="mono muted">{@render info()}</p>{/if}</div>
	{#if actions}<div class="act noprint">{@render actions()}</div>{/if}
</header>

<style>
	header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px 24px; min-height: 72px; padding: 12px 24px; background: var(--surface); border-bottom: 1px solid var(--line); }
	.t { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 20px; min-width: 0; } h1 { font-size: 20px; line-height: 28px; overflow-wrap: anywhere; } p { font-size: 14px; } .act { display: flex; gap: 8px; }
	@media (max-width: 899px) { header { padding: 12px 16px; min-height: 0; } }
</style>
