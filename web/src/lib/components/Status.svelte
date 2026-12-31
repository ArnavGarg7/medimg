<script lang="ts">
	import { engine } from '#lib/engine/engine.svelte.ts';
	import { mb } from '#lib/format.ts';
</script>

<div class="s small" role="status">
	{#if engine.status === 'ready'}<b class="on"></b><span class="mono">Model loaded, {mb(engine.total)} MB, running on this device</span>
	{:else if engine.status === 'loading'}<b></b><span class="mono">{engine.loaded < engine.total ? `Loading model, ${mb(engine.loaded)} of ${mb(engine.total)} MB` : 'Starting model'}</span><progress max={engine.total} value={engine.loaded} aria-label="Model download"></progress>
	{:else if engine.status === 'missing'}<b class="off"></b><span>The trained model has not been added yet.</span>
	{:else if engine.status === 'failed'}<b class="off"></b><span>The model could not load. {engine.problem}</span>
	{:else}<b></b><span class="mono">Checking model</span>{/if}
</div>

<style>
	.s { display: flex; align-items: center; gap: 12px; padding: 14px 24px; background: var(--surface); border-top: 1px solid var(--line); }
	b { width: 8px; height: 8px; border: 1px solid var(--ink-2); flex: none; } .on { background: var(--teal); border-color: var(--teal); } .off { background: var(--ochre); border-color: var(--ochre); }
	progress { appearance: none; flex: 1; max-width: 280px; height: 4px; margin-left: auto; border: 0; background: var(--line); } progress::-webkit-progress-bar { background: var(--line); } progress::-webkit-progress-value { background: var(--teal); } progress::-moz-progress-bar { background: var(--teal); }
	@media (max-width: 899px) { .s { padding: 14px 16px; } progress { max-width: 90px; } }
</style>
