<script lang="ts">
	import { ZONE } from '#lib/format.ts';
	import type { Zone } from '#lib/types.ts';
	let { zone }: { zone: Zone } = $props();
</script>

<span class={zone}>{ZONE[zone]}</span>

<style>
	span { display: inline-block; padding: 3px 8px; border: 1px solid; border-radius: 2px; font-size: 13px; line-height: 16px; font-weight: 500; white-space: nowrap; }
	.review { background: var(--ochre); border-color: var(--ochre); color: #fff; }
	.uncertain { background: var(--surface); border-color: var(--ink-2); color: var(--ink); }
	.clear { background: var(--slate); border-color: var(--slate); color: #fff; }
	.withheld { background: var(--ink); border-color: var(--ink); color: #fff; }
</style>
