<script lang="ts">
	import { onMount } from 'svelte';
	import Badge from '#lib/components/Badge.svelte';
	import Drop from '#lib/components/Drop.svelte';
	import Icon from '#lib/components/Icon.svelte';
	import Pick from '#lib/components/Pick.svelte';
	import Risk from '#lib/components/Risk.svelte';
	import Status from '#lib/components/Status.svelte';
	import Top from '#lib/components/Top.svelte';
	import Viewer from '#lib/components/Viewer.svelte';
	import { appFile, engine } from '#lib/engine/engine.svelte.ts';
	import { pct, ZONE } from '#lib/format.ts';

	let view = $state<'original' | 'outline' | 'heatmap'>('outline'), opacity = $state(85);
	const c = $derived(engine.active), r = $derived(c?.result), m = $derived(engine.manifest), shown = $derived(r?.zone === 'withheld' ? 'original' : view);
	onMount(() => { engine.start(); const s = new URLSearchParams(location.search).get('sample'); if (s) engine.info().then(() => { const x = m?.samples.find((k) => k.id === s); if (x) engine.addSample(x); }); });
</script>

<svelte:head><title>{c ? `${c.name} – Medimg` : 'Analyse – Medimg'}</title><meta name="description" content="Analyse a dermoscopy image in your browser. Nothing is uploaded." /></svelte:head>

<Top>
	{#snippet title()}{#if c}<span class="mono case">{c.name}</span>{:else}Analyse{/if}{/snippet}
	{#snippet info()}{#if r}{r.width} × {r.height} px &nbsp;{Math.round(r.ms)} ms{/if}{/snippet}
	{#snippet actions()}{#if c}<button class="btn" disabled={!r} onclick={() => print()}><Icon name="print" />Export PDF</button><button class="btn primary" onclick={() => (engine.current = null)}>New image</button>{/if}{/snippet}
</Top>

{#if !c}
	<div class="start">
		<Drop disabled={engine.status !== 'ready'}>
			<div class="empty">
				<div><Icon name="add" size={28} /><h2>Drop a dermoscopy image</h2><p>JPEG, PNG or WebP. The analysis runs in this browser and the file stays on your device.</p><Pick label="Choose file" /></div>
			</div>
		</Drop>
		<section class="pad samples" aria-labelledby="try">
			<h2 class="label" id="try">Try a real case</h2>
			{#if m}
				<p class="muted">Images the model never trained on, including ones it gets wrong.</p>
				<ul>{#each m.samples as s (s.id)}<li><button disabled={engine.status !== 'ready'} onclick={() => engine.addSample(s)}><img src={appFile(`samples/${s.id}.jpg`)} alt="" loading="lazy" /><span><b>{s.label}</b><span class="mono small muted">{s.id}</span></span><span class="small go">Load</span></button></li>{/each}</ul>
			{:else if engine.status === 'missing'}
				<p class="muted">Sample cases appear here once the trained model is added. To add it, run:</p><pre class="mono">python -m medimg.triage web</pre>
			{/if}
		</section>
	</div>
	<Status />
{:else}
	<div class="grid">
		<div class="view">
			<Viewer url={c.url} name={c.name} width={r?.width ?? 4} height={r?.height ?? 3} view={shown} opacity={opacity / 100} outline={r?.outline} heat={r?.heat} />
			<div class="bar noprint">
				<div class="seg" role="group" aria-label="Overlay">{#each ['original', 'outline', 'heatmap'] as const as v (v)}<button aria-pressed={shown === v} disabled={!r || (r.zone === 'withheld' && v !== 'original')} onclick={() => (view = v)}>{v[0].toUpperCase() + v.slice(1)}</button>{/each}</div>
				<label class="small">Overlay opacity <input type="range" min="0" max="100" bind:value={opacity} disabled={shown === 'original'} /><span class="mono">{opacity}%</span></label>
			</div>
			{#if shown === 'heatmap' && r?.heat}<p class="note small muted">Orange marks the areas that raised the score for {engine.name(r.heat.code).toLowerCase()}. The model sees only the centre square.</p>{/if}
		</div>
		<div class="side" aria-live="polite">
			{#if c.state === 'waiting'}
				<section class="pad"><h2 class="label">Decision</h2><p class="big">Analysing</p><p class="muted">This takes a few seconds.</p></section><Status />
			{:else if c.state === 'failed'}
				<section class="pad hatch"><h2 class="label">Decision</h2><p class="big">Couldn't read this image</p><p>{c.error}</p></section>
			{:else if r && m}
				<section class={['pad', { hatch: r.zone === 'withheld' }]}><div class="row"><h2 class="label">Decision</h2><Badge zone={r.zone} /></div><p class="big">{ZONE[r.zone]}</p><p class={r.zone === 'withheld' ? '' : 'muted'}>{r.reason}</p>{#if c.truth}<p class="truth small">Confirmed diagnosis: <strong>{c.truth}</strong></p>{/if}</section>
				<div class="pad"><Risk low={m.calibration.low} high={m.calibration.high} risk={r.risk} /></div>
				<section class="pad"><h3 class="label">Image quality</h3><table><tbody>{#each r.checks as k (k.key)}<tr><td>{k.label}</td><td class="num small muted">{k.value}{#if !k.pass}&nbsp;({k.limit}){/if}</td><td class="num small end"><span class={{ fail: !k.pass }}>{k.pass ? 'Pass' : 'Fail'}</span></td></tr>{/each}</tbody></table></section>
				{#if r.shape}
					<section class="pad"><h3 class="label">Measurements</h3>
						<table><tbody><tr><td>Lesion area</td><td class="num">{pct(r.shape.area, 1)} <span class="small muted">of image</span></td></tr><tr><td>Asymmetry</td><td class="num">{r.shape.asymmetry.toFixed(2)} <span class="small muted">0 is even</span></td></tr><tr><td>Border irregularity</td><td class="num">{r.shape.border.toFixed(2)} <span class="small muted">1 is a circle</span></td></tr></tbody></table>
						<p class="small muted">Measured from the outline. They do not affect the risk score.</p></section>
				{/if}
			{/if}
		</div>
		{#if r?.similar.length}
			<section class="pad like"><div class="row"><h3 class="label">Most similar known cases</h3><span class="small muted">From the training images. Similar looks do not mean the same diagnosis.</span></div>
				<ol>{#each r.similar as s (s.id)}<li><img src={appFile(`cases/${s.id}.jpg`)} alt="" loading="lazy" /><div class="row"><b>{engine.name(s.dx)}</b><span class="mono">{s.score.toFixed(2)}</span></div><span class="mono small muted">{s.id}</span></li>{/each}</ol></section>
		{/if}
	</div>
{/if}

<style>
	.case { font-weight: 500; }
	.start { display: grid; grid-template-columns: 7fr 5fr; flex: 1; }
	.empty { display: grid; flex: 1; place-items: center; min-height: 480px; padding: 24px; background: var(--viewer); color: var(--viewer-ink); } .empty div { max-width: 340px; } .empty h2 { margin: 16px 0 8px; font-size: 20px; line-height: 28px; } .empty p { margin-bottom: 20px; color: var(--viewer-2); }
	.samples > p { margin: 8px 0 16px; } .samples li { border-top: 1px solid var(--line); } .samples li:last-child { border-bottom: 1px solid var(--line); }
	.samples button { display: grid; grid-template-columns: 72px 1fr auto; align-items: center; gap: 16px; width: 100%; padding: 12px 0; border: 0; background: none; text-align: left; } .samples button:hover:not(:disabled) { background: var(--ground); } .samples button:disabled { opacity: 0.55; cursor: default; }
	.samples img { width: 72px; height: 54px; object-fit: cover; } .samples b, .like b { font-weight: 500; } .samples span > * { display: block; } .go { color: var(--blue); }
	pre { margin: 0; padding: 12px; background: var(--ground); border: 1px solid var(--line); overflow-x: auto; }
	.grid { display: grid; grid-template-columns: 7fr 5fr; grid-template-rows: 1fr auto; flex: 1; }
	.view { display: flex; flex-direction: column; min-height: 560px; border-right: 1px solid var(--line); }
	.bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px 24px; padding: 12px 24px; border-top: 1px solid var(--line); } .bar label { display: flex; align-items: center; gap: 12px; } .bar input { width: 120px; } .bar label span { width: 40px; text-align: right; } .note { padding: 0 24px 14px; }
	.side > :global(* + *) { border-top: 1px solid var(--line); } .side .pad { padding-block: 20px; }
	.row { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 4px 16px; }
	.big { margin: 6px 0; font-size: 32px; line-height: 38px; font-weight: 600; } .truth { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--line); }
	table { margin-top: 8px; } tr:first-child td { border-top: 1px solid var(--line); } table + p { margin-top: 10px; } .end { width: 56px; } .fail { padding: 2px 8px; background: var(--ink); color: #fff; }
	.like { grid-column: 1 / -1; border-top: 1px solid var(--line); } ol { display: grid; grid-template-columns: repeat(5, 1fr); margin-top: 14px; border: 1px solid var(--line); } .like li { padding: 12px; min-width: 0; } .like li + li { border-left: 1px solid var(--line); } .like img { width: 100%; aspect-ratio: 4 / 3; object-fit: cover; margin-bottom: 8px; background: var(--ground); }
	@media (max-width: 1099px) { ol { grid-template-columns: repeat(5, 170px); overflow-x: auto; } }
	@media (max-width: 899px) { .start, .grid { grid-template-columns: minmax(0, 1fr); grid-template-rows: none; } .empty { min-height: 320px; } .view { min-height: 420px; border: 0; } .bar { padding: 12px 16px; } .bar .seg { width: 100%; } .bar .seg button { flex: 1; } .bar label { width: 100%; } .bar input { flex: 1; } .note { padding: 0 16px 14px; } .side { border-top: 1px solid var(--line); } }
	@media print { .grid { grid-template-columns: 1fr 1fr; grid-template-rows: auto; } .view { height: 300px; min-height: 0; border: 0; } .side .pad { padding: 6px 16px; } .side td { padding-block: 5px; } .like { break-inside: avoid; padding: 10px 16px; } .like ol { grid-template-columns: repeat(5, minmax(0, 1fr)); overflow: visible; } .like li { padding: 8px; font-size: 12px; } .like li .small { font-size: 11px; } }
</style>
