<script lang="ts">
	import { resolve } from '$app/paths';
	import Badge from '#lib/components/Badge.svelte';
	import Risk from '#lib/components/Risk.svelte';
	import Viewer from '#lib/components/Viewer.svelte';
	import { appFile, engine } from '#lib/engine/engine.svelte.ts';
	import { mb, REPO } from '#lib/format.ts';
	const m = $derived(engine.manifest), s = $derived(m?.samples[0]);
</script>

<svelte:head><title>Medimg – a lesion model that knows when not to trust itself</title><meta name="description" content="Skin lesion triage that runs in your browser, refuses images it can't judge, and shows its own mistakes. Research prototype." /></svelte:head>

<div class="page">
	<header><a class="brand" href={resolve('/')}>Medimg</a><nav aria-label="Main"><a href={resolve('/(app)/analyse')}>Analyse</a><a href={resolve('/(app)/where-it-fails')}>Where it fails</a><a href={resolve('/(app)/about')}>About the model</a></nav></header>
	<main>
		<div class="say"><h1>A lesion model that knows when not to trust itself</h1><p>Medimg ranks dermoscopy images by risk, in your browser. When an image is too poor to judge, it says so. When it gets cancers wrong, it shows you which.</p>
			<div class="go"><a class="btn primary" href="{resolve('/(app)/analyse')}{s ? `?sample=${s.id}` : ''}">Try a sample case</a><a class="btn" href={resolve('/(app)/where-it-fails')}>See where it fails</a></div></div>
		<div class="show">
			<div class="card"><div class="bar"><span class="mono">{s?.id ?? 'Sample case'}</span>{#if s}<Badge zone={s.zone} />{/if}</div>
				<div class="img">{#if s}<Viewer url={appFile(`samples/${s.id}.jpg`)} name={s.id} width={s.width} height={s.height} view="outline" outline={s.outline} tools={false} />{:else}<p class="mono small">{engine.status === 'missing' ? 'Trained model not added yet' : ''}</p>{/if}</div>
				<div class="r">{#if m && s}<Risk low={m.calibration.low} high={m.calibration.high} risk={s.risk} />{:else}<p class="label">Risk of malignancy</p>{/if}</div></div>
		</div>
		<ul><li><h2>Runs on your device</h2><p>{m ? `The ${mb(engine.total)} MB model` : 'The model'} loads once, then works in your browser. Images are never sent or stored.</p></li><li><h2>Says when it can't assess</h2><p>Dark, blurred or unfamiliar images get no score, only advice to retake them.</p></li><li><h2>Shows its mistakes</h2><p>See the cancers it missed, how it copes with bad photos, and who it works less well for.</p></li></ul>
	</main>
	<footer class="small"><p>Research prototype. Not a medical device. Do not use it to make health decisions.</p><p><a href={REPO}>GitHub</a> &nbsp; Images: HAM10000, CC BY-NC 4.0</p></footer>
</div>

<style>
	.page { display: flex; flex-direction: column; min-height: 100vh; background: var(--surface); }
	header { display: flex; align-items: center; justify-content: space-between; gap: 24px; min-height: 72px; padding: 0 32px; border-bottom: 1px solid var(--line); } .brand { font-size: 20px; font-weight: 600; } nav { display: flex; gap: 28px; } header a { color: var(--ink); text-decoration: none; font-weight: 500; } nav a:hover { color: var(--teal); } header .brand { font-weight: 600; }
	main { display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr auto; flex: 1; } .say { align-self: center; padding: 48px 48px 48px 32px; } h1 { max-width: 540px; font-size: 48px; line-height: 52px; letter-spacing: -0.5px; } .say p { max-width: 500px; margin: 20px 0 28px; font-size: 17px; line-height: 26px; color: var(--ink-2); } .go { display: flex; flex-wrap: wrap; gap: 12px; }
	.show { display: grid; place-items: center; padding: 40px 32px; background: var(--ground); border-left: 1px solid var(--line); } .card { width: min(100%, 600px); background: var(--surface); border: 1px solid var(--line); } .bar { display: flex; align-items: center; justify-content: space-between; min-height: 48px; padding: 8px 16px; } .img { display: flex; height: 380px; background: var(--viewer); color: var(--viewer-2); } .img > p { margin: auto; } .r { padding: 16px; }
	ul { grid-column: 1 / -1; display: grid; grid-template-columns: repeat(3, 1fr); border-top: 1px solid var(--line); } li { padding: 24px 32px; } li + li { border-left: 1px solid var(--line); } h2 { font-size: 17px; line-height: 24px; margin-bottom: 6px; } li p { color: var(--ink-2); max-width: 380px; }
	footer { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 32px; padding: 16px 32px; background: var(--ground); border-top: 1px solid var(--line); }
	@media (max-width: 899px) { header { flex-wrap: wrap; padding: 12px 16px; gap: 8px 20px; min-height: 0; } nav { gap: 18px; font-size: 14px; } nav a { padding: 8px 0; } main { grid-template-columns: minmax(0, 1fr); grid-template-rows: none; } .say { padding: 40px 16px; } h1 { font-size: 34px; line-height: 38px; } .show { padding: 16px; border-left: 0; border-top: 1px solid var(--line); } .img { height: 280px; } ul { grid-template-columns: 1fr; } li { padding: 20px 16px; } li + li { border-left: 0; border-top: 1px solid var(--line); } footer { padding: 16px; } }
</style>
