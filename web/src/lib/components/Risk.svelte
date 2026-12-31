<script lang="ts">
	import { pct } from '#lib/format.ts';
	let { low, high, risk }: { low: number; high: number; risk?: { p: number; low: number; high: number } } = $props();
	const gap = $derived(high - low);
</script>

<section aria-label="Risk">
	<div class="head"><h3 class="label">Risk of malignancy</h3>
		{#if risk}<p class="mono"><strong>{pct(risk.p)}</strong> <span class="muted small">({pct(risk.low)}–{pct(risk.high)})</span></p>{:else}<p class="mono muted">No score given</p>{/if}
	</div>
	<ul class="names small" aria-hidden="true"><li><i class="a"></i>Not flagged</li><li><i class="b hatch"></i>Uncertain</li><li><i class="c"></i>Review first</li></ul>
	<div class="bar" role="img" aria-label={risk ? `Risk ${pct(risk.p)}. Uncertain between ${pct(low)} and ${pct(high)}, review first above that.` : 'No score given'}>
		<i class="a" style:width="{low * 100}%"></i><i class="b hatch" style:width="{gap * 100}%"></i><i class="c" style:width="{(1 - high) * 100}%"></i>
		{#if risk}<i class="range" style:left="{risk.low * 100}%" style:width="{Math.max(0.4, (risk.high - risk.low) * 100)}%"></i><i class="mark" style:left="{risk.p * 100}%"></i>{/if}
	</div>
	<div class="ticks mono" aria-hidden="true">{#if low > 0.12}<span>0%</span>{:else}<span></span>{/if}{#if low > 0.03}<span class="at" style:left="{low * 100}%">{pct(low)}</span>{/if}{#if gap > 0.09 && high < 0.88}<span class="at" style:left="{high * 100}%">{pct(high)}</span>{/if}<span>100%</span></div>
	{#if risk}<p class="small muted">Brackets show how far the score moves when the image is mirrored.</p>{/if}
</section>

<style>
	.head { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; }
	strong { font-size: 22px; line-height: 28px; font-weight: 500; }
	.names { display: flex; flex-wrap: wrap; gap: 4px 18px; margin: 12px 0 10px; font-weight: 500; } li { display: flex; align-items: center; gap: 7px; } li i { width: 10px; height: 10px; border: 1px solid var(--ink-2); }
	.ticks { position: relative; display: flex; justify-content: space-between; }
	.ticks { min-height: 22px; margin: 6px 0 8px; font-size: 13px; color: var(--ink-2); }
	.at { position: absolute; transform: translateX(-50%); }
	.bar { position: relative; display: flex; height: 10px; border: 1px solid var(--line); }
	.bar i { display: block; height: 100%; }
	.a { background: #d3d8db; } .b { background-color: #fff; } .c { background: #e3c6b0; }
	.bar .range { position: absolute; top: 2px; height: 4px; background: var(--ochre); }
	.bar .mark { position: absolute; top: -7px; width: 2px; height: 22px; margin-left: -1px; background: var(--ink); }
</style>
