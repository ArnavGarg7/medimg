<script lang="ts">
	import Icon from '#lib/components/Icon.svelte';
	import Top from '#lib/components/Top.svelte';
	import Unmeasured from '#lib/components/Unmeasured.svelte';
	import { appFile, engine } from '#lib/engine/engine.svelte.ts';
	import { pct, range } from '#lib/format.ts';

	const m = $derived(engine.manifest), e = $derived(m?.evaluation);
	let moved = $state<number | null>(null), tab = $state('blur');
	const cut = $derived(moved ?? Math.round((m?.calibration.low ?? 0.5) * 100)), at = $derived(moved === null && m ? m.calibration.low : cut / 100);
	const missed = $derived(e ? e.malignant.filter((p) => p < at).length : 0), alarms = $derived(e ? e.benign.filter((p) => p >= at).length : 0);
	const of100 = (k: number, n: number) => (n ? Math.round((k / n) * 100) : 0);
	const s = $derived(m?.stress.find((x) => x.key === tab)), from = $derived(e?.source === 'test' ? 'final test images' : 'development images');
	const level = (v: number, unit: string) => (unit === 'px' ? `${v} px` : unit === '%' ? `${v}%` : unit === '% light' ? `${v}% light` : `Quality ${v}`);
</script>

<svelte:head><title>Where it fails – Medimg</title><meta name="description" content="The cancers this model misses, how it handles bad photos, and who it works less well for." /></svelte:head>

<Top>
	{#snippet title()}Where it fails{/snippet}
	{#snippet info()}{#if e}{(e.malignant.length + e.benign.length).toLocaleString('en')} {from}{/if}{/snippet}
	{#snippet actions()}<button class="btn" disabled={!m} onclick={() => print()}><Icon name="print" />Export PDF</button>{/snippet}
</Top>

{#snippet waffle(n: number, kind: string, label: string)}<div class="waffle" role="img" aria-label="{n} of 100 {label}">{#each { length: 100 } as _, i (i)}<i class={i < n ? kind : ''}></i>{/each}</div>{/snippet}

{#if m && e}
	{#if e.source !== 'test'}<p class="flag small hatch">These figures use images that also helped set the cutoffs, so they may look slightly better than they should. The final test has not been run yet.</p>{/if}
	<section>
		<div class="h"><div><p class="label">Figure 1</p><h2>Cancers missed against false alarms</h2></div><p class="muted">Move the cutoff to see what you trade. Lesions below it would not be flagged.</p></div>
		<div class="two">
			<div class="pad w"><div><h3>Cancers missed</h3><p><b class="miss">{of100(missed, e.malignant.length)}</b> <span class="mono muted">of 100</span></p><p class="muted small">{missed} of {e.malignant.length} malignant lesions here</p></div>{@render waffle(of100(missed, e.malignant.length), 'm', 'cancers missed')}</div>
			<div class="pad w"><div><h3>False alarms</h3><p><b class="false">{of100(alarms, e.benign.length)}</b> <span class="mono muted">of 100</span></p><p class="muted small">{alarms} of {e.benign.length} benign lesions here</p></div>{@render waffle(of100(alarms, e.benign.length), 'f', 'false alarms')}</div>
		</div>
		<div class="slide noprint"><label for="cut"><strong>Flag at or above</strong></label><input id="cut" type="range" min="0" max="100" value={cut} oninput={(x) => (moved = +x.currentTarget.value)} /><output class="mono" for="cut">{cut}%</output><button class="btn" disabled={moved === null} onclick={() => (moved = null)}>Use the app's cutoff</button></div>
	</section>

	{#if s}
		<section>
			<div class="h"><div><p class="label">Figure 2</p><h2>Bad photos</h2></div><div class="seg noprint" role="group" aria-label="Kind of damage">{#each m.stress as x (x.key)}<button aria-pressed={tab === x.key} onclick={() => (tab = x.key)}>{x.name}</button>{/each}</div></div>
			<div class="stress">
				<ol>{#each s.rows as r, i (i)}<li><img src={appFile(`stress/${s.key}_${i}.jpg`)} alt="Sample lesion, {level(r.level, s.unit)}" /><span class="mono small muted">{level(r.level, s.unit)}</span><span class="mono">{r.example === null ? 'No score' : pct(r.example)}</span></li>{/each}</ol>
				<div class="pad"><h3 class="label">What happened to {s.rows[0].cancers} cancers</h3>
					<div class="bars">{#each s.rows as r, i (i)}<span class="mono small">{level(r.level, s.unit)}</span><div role="img" aria-label="{r.caught} flagged or uncertain, {r.withheld} can't assess, {r.dismissed} missed"><i class="ok" style:flex={r.caught}></i><i class="hatch" style:flex={r.withheld}></i><i class="bad" style:flex={r.dismissed}></i></div>{/each}</div>
					<ul class="key small"><li><i class="ok"></i>Flagged or uncertain</li><li><i class="hatch"></i>Can't assess</li><li><i class="bad"></i>Missed</li></ul></div>
			</div>
		</section>
	{/if}

	<section>
		<div class="h"><div><p class="label">Figure 3</p><h2>Cancers it missed</h2></div><p class="muted">{m.failures.total} of {m.failures.of} were not flagged. {m.failures.cases.length < m.failures.total ? `The ${m.failures.cases.length} lowest scores are shown.` : ''} Right: the areas that looked most like the true diagnosis.</p></div>
		{#if m.failures.cases.length}<ol class="gal">{#each m.failures.cases as f (f.id)}<li><div class="pair"><img src={appFile(`failures/${f.id}.jpg`)} alt="{engine.name(f.dx)}, missed" loading="lazy" /><img src={appFile(`failures/${f.id}_map.jpg`)} alt="Heatmap" loading="lazy" /></div><div class="row"><strong>{engine.name(f.dx)}</strong><span class="mono">{pct(f.p)}</span></div><span class="mono small muted">{f.id}</span></li>{/each}</ol>{:else}<p class="pad">No malignant lesion fell below the cutoff in these images.</p>{/if}
	</section>

	{#if m.groups.length}
		<section>
			<div class="h"><div><p class="label">Figure 4</p><h2>Who it works less well for</h2></div><p class="muted">Share of cancers flagged or uncertain in each group, with 95% ranges. Measured on development images. Skin tone is not recorded in this dataset, so it can't be checked.</p></div>
			<div class="groups">{#each m.groups as g (g.title)}<div class="pad"><h3 class="label">{g.title}</h3>{#each g.rows as r (r.name)}<div class="g"><span>{r.name}</span><div class="axis" role="img" aria-label="{pct(r.caught.rate ?? 0)}, range {range(r.caught)}">{#if r.caught.ci95}<i style:left="{r.caught.ci95[0] * 100}%" style:width="{(r.caught.ci95[1] - r.caught.ci95[0]) * 100}%"></i>{/if}<b style:left="{(r.caught.rate ?? 0) * 100}%"></b></div><span class="mono small">{pct(r.caught.rate ?? 0)}</span><span class="mono small muted">n={r.caught.n}</span></div>{/each}<p class="mono small muted ends"><span>0%</span><span>100%</span></p></div>{/each}</div>
		</section>
	{/if}
{:else}<Unmeasured />{/if}

<style>
	.flag { padding: 12px 24px; border-bottom: 1px solid var(--line); } section { border-bottom: 1px solid var(--line); }
	.h { display: flex; flex-wrap: wrap; align-items: end; justify-content: space-between; gap: 8px 32px; padding: 20px 24px; border-bottom: 1px solid var(--line); } .h > p { max-width: 560px; } h2 { font-size: 20px; line-height: 28px; } h3:not(.label) { font-size: 15px; font-weight: 500; }
	.two { display: grid; grid-template-columns: 1fr 1fr; } .two > * + * { border-left: 1px solid var(--line); } .w { display: flex; align-items: center; justify-content: space-between; gap: 24px; } .w b { font-size: 48px; line-height: 60px; font-weight: 600; font-variant-numeric: tabular-nums; } .miss { color: var(--ochre); } .false { color: var(--slate); }
	.waffle { display: grid; grid-template-columns: repeat(10, 12px); gap: 4px; flex: none; } .waffle i { height: 12px; border: 1px solid var(--line); border-radius: 2px; } .waffle .m { background: var(--ochre); border-color: var(--ochre); } .waffle .f { background: var(--slate); border-color: var(--slate); }
	.slide { display: flex; align-items: center; gap: 20px; padding: 14px 24px; background: var(--ground); border-top: 1px solid var(--line); } .slide input { flex: 1; } output { width: 56px; font-size: 20px; text-align: right; } strong { font-weight: 500; }
	.stress { display: grid; grid-template-columns: 7fr 5fr; } .stress > .pad { border-left: 1px solid var(--line); } ol { display: grid; } .stress ol { grid-template-columns: repeat(5, 1fr); } .stress ol li { display: grid; gap: 6px; align-content: start; padding: 24px 12px; } .stress ol li + li { border-left: 1px solid var(--line); } img { width: 100%; aspect-ratio: 1; object-fit: cover; }
	.bars { display: grid; grid-template-columns: auto 1fr; align-items: center; gap: 10px 14px; margin: 16px 0; } .bars div { display: flex; height: 16px; border: 1px solid var(--line); } .ok { background: var(--teal); } .bad { background: var(--ochre); } .key { display: flex; flex-wrap: wrap; gap: 6px 20px; } .key li { display: flex; align-items: center; gap: 8px; } .key i { width: 12px; height: 12px; border: 1px solid var(--line); }
	.gal { grid-template-columns: repeat(4, 1fr); } .gal li { padding: 20px 24px; border-right: 1px solid var(--line); border-top: 1px solid var(--line); margin-top: -1px; min-width: 0; } .gal li:nth-child(4n) { border-right: 0; } .pair { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 12px; padding: 6px; background: var(--viewer); } .row { display: flex; justify-content: space-between; gap: 12px; }
	.groups { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); } .groups > * + * { border-left: 1px solid var(--line); } .g { display: grid; grid-template-columns: 108px 1fr 40px 48px; align-items: center; gap: 12px; margin-top: 14px; } .axis { position: relative; height: 12px; } .axis::before { content: ''; position: absolute; top: 5px; left: 0; right: 0; height: 1px; background: var(--line); } .axis i { position: absolute; top: 5px; height: 2px; background: var(--slate); } .axis b { position: absolute; top: 2px; width: 8px; height: 8px; margin-left: -4px; background: var(--teal); } .ends { display: flex; justify-content: space-between; margin: 6px 112px 0 120px; }
	@media (max-width: 1199px) { .w { align-items: start; flex-direction: column; } .stress { grid-template-columns: minmax(0, 1fr); } .stress > .pad { border-left: 0; border-top: 1px solid var(--line); } .gal { grid-template-columns: 1fr 1fr; } .gal li:nth-child(2n) { border-right: 0; } }
	@media (max-width: 899px) { .h { padding: 16px; } .slide { flex-wrap: wrap; padding: 14px 16px; gap: 8px 16px; } .slide input { order: 3; flex-basis: 100%; } .waffle { grid-template-columns: repeat(10, 10px); gap: 3px; } .waffle i { height: 10px; } .stress ol { grid-template-columns: repeat(5, 120px); overflow-x: auto; } .stress ol li { padding: 16px 10px; } .groups > * + * { border-left: 0; border-top: 1px solid var(--line); } .h .seg { width: 100%; } .h .seg button { flex: 1; padding-inline: 4px; } }
	@media (max-width: 520px) { .gal { grid-template-columns: 1fr; } .gal li { border-right: 0; padding: 16px; } }
	@media print { section { break-inside: avoid; } }
</style>
