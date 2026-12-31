<script lang="ts">
	import { engine } from '#lib/engine/engine.svelte.ts';
</script>

<div class="pad u">{#if engine.status === 'missing'}<h2>Not measured yet</h2><p class="muted">These figures come from the trained model, which has not been added. Nothing is shown until there are real results.</p>{:else if engine.status === 'failed'}<h2>Could not load the results</h2><p class="muted">{engine.problem}</p>{:else}<p class="muted">Loading results</p>{/if}</div>

<style>
	.u { flex: 1; min-height: 360px; } h2 { font-size: 20px; line-height: 28px; margin-bottom: 8px; } p { max-width: 520px; }
</style>
