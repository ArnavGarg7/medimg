<script lang="ts">
	import { engine } from '#lib/engine/engine.svelte.ts';
	import { ACCEPT } from '#lib/format.ts';
	let { label, primary = true, multiple = false }: { label: string; primary?: boolean; multiple?: boolean } = $props();
	let input: HTMLInputElement;
	function pick() { engine.add([...(input.files ?? [])].map((f) => ({ blob: f, name: f.name }))); input.value = ''; }
</script>

<button class={['btn', { primary }]} disabled={engine.status !== 'ready'} onclick={() => input.click()}>{label}</button>
<input bind:this={input} type="file" accept={ACCEPT} {multiple} onchange={pick} class="sr" tabindex="-1" aria-label={label} />
