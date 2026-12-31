<script lang="ts">
	import '@fontsource/ibm-plex-sans/latin-400.css';
	import '@fontsource/ibm-plex-sans/latin-500.css';
	import '@fontsource/ibm-plex-sans/latin-600.css';
	import '@fontsource/ibm-plex-mono/latin-400.css';
	import '@fontsource/ibm-plex-mono/latin-500.css';
	import '../app.css';
	import { onMount } from 'svelte';
	import { engine } from '#lib/engine/engine.svelte.ts';
	let { children } = $props();
	onMount(() => { engine.info(); });
</script>

{@render children()}
