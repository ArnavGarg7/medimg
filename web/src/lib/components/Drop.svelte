<script lang="ts">
	import type { Snippet } from 'svelte';
	import { engine } from '#lib/engine/engine.svelte.ts';
	let { children, disabled = false }: { children: Snippet; disabled?: boolean } = $props();
	let over = $state(false);
	function drop(e: DragEvent) { e.preventDefault(); over = false; if (!disabled) engine.add([...(e.dataTransfer?.files ?? [])].filter((f) => f.type.startsWith('image/')).map((f) => ({ blob: f, name: f.name }))); }
</script>

<!-- svelte-ignore a11y_no_static_element_interactions -->
<div class={['drop', { over }]} ondragover={(e) => { e.preventDefault(); over = !disabled; }} ondragleave={() => (over = false)} ondrop={drop}>{@render children()}</div>

<style>
	.drop { display: flex; flex: 1; flex-direction: column; min-width: 0; min-height: 0; } .over { outline: 2px solid var(--teal); outline-offset: -2px; }
</style>
