<script lang="ts">
	import Top from '#lib/components/Top.svelte';
	import Unmeasured from '#lib/components/Unmeasured.svelte';
	import { engine } from '#lib/engine/engine.svelte.ts';
	import { mb, pct, range, REPO } from '#lib/format.ts';
	const m = $derived(engine.manifest), t = $derived(m?.test), n = (x: number) => x.toLocaleString('en');
	const ARCH: Record<string, string> = { efficientnet_b0: 'EfficientNet-B0', resnet18: 'ResNet-18' };
	const steps = [['Image', 'Read in your browser'], ['Quality check', 'Focus, grain, light, image type'], ['Outline', 'Edge and size of the lesion'], ['Score', 'Seven diagnoses, one risk'], ['Decision', 'Four possible answers']];
	const can = ['Flag dermoscopy images that should be looked at first', 'Refuse to score images that are dark, blurred or unlike dermoscopy', 'Run entirely in the browser, without sending the image anywhere', 'Show similar cases with a confirmed diagnosis'];
	const cannot = ['Diagnose cancer, or replace a clinician or a biopsy', 'Clear a lesion: "Not flagged" does not mean harmless', 'Judge ordinary phone photos taken without a dermatoscope', 'Promise equal accuracy for darker skin, which the training data likely lacks'];
</script>

<svelte:head><title>About the model – Medimg</title><meta name="description" content="What the Medimg model can and can't do, how it was tested, and the data behind it." /></svelte:head>
<Top>{#snippet title()}About the model{/snippet}{#snippet info()}{#if m}{ARCH[m.model.arch] ?? m.model.arch}, {mb(engine.total)} MB{/if}{/snippet}</Top>

<section class="hero pad"><h2>What this can and can't do</h2><p>Medimg looks at dermoscopy images of skin lesions and suggests which ones a clinician should see first. It checks the image before scoring it, and says so when it can't give a useful answer.</p></section>
<section class="two"><div class="pad"><h3>It can</h3><ul>{#each can as x (x)}<li>{x}</li>{/each}</ul></div><div class="pad"><h3>It can't</h3><ul>{#each cannot as x (x)}<li>{x}</li>{/each}</ul></div></section>
<section class="pad tint"><h3>How an image is assessed</h3><ol>{#each steps as [a, b], i (a)}<li><span class="mono small muted">{i + 1}</span><strong>{a}</strong><span class="small muted">{b}</span></li>{/each}</ol><p class="muted">If the quality check fails, the answer is "Can't assess" and no score is shown.</p></section>

{#if m}
	<section class="two">
		<div class="pad"><h3>Final test</h3>
			{#if t}
				<p class="muted">{n(t.images)} official ISIC 2018 test images, {n(t.malignant)} of them malignant, kept out of all training.</p>
				<table><thead><tr><th>Measure</th><th class="num">Result</th><th class="num">95% range</th></tr></thead><tbody>
					<tr><td>Cancers flagged or uncertain</td><td class="num">{pct(t.caught_or_uncertain_sensitivity.rate ?? 0, 1)}</td><td class="num muted">{range(t.caught_or_uncertain_sensitivity)}</td></tr>
					<tr><td>Cancers marked Review first</td><td class="num">{pct(t.review_first_sensitivity.rate ?? 0, 1)}</td><td class="num muted">{range(t.review_first_sensitivity)}</td></tr>
					<tr><td>Benign lesions not flagged</td><td class="num">{pct(t.benign_not_flagged.rate ?? 0, 1)}</td><td class="num muted">{range(t.benign_not_flagged)}</td></tr>
					<tr><td>AUROC, malignant or benign</td><td class="num">{t.malignant_auroc.toFixed(3)}</td><td class="num muted">{t.malignant_auroc_ci95.map((x) => x.toFixed(3)).join('–')}</td></tr>
					<tr><td>Calibration error</td><td class="num">{t.ece.toFixed(3)}</td><td class="num muted">–</td></tr>
					<tr><td>Outline overlap (Dice)</td><td class="num">{t.outline.dice.toFixed(3)}</td><td class="num muted">{n(t.outline.images)} images</td></tr></tbody></table>
				<p class="small muted">These results score every image. In use, the quality check would also hold back about {pct(m.withheld.rate ?? 0)} of similar images.</p>
				<h3 class="gap">By confirmed diagnosis</h3>
				<div class="scroll"><table><thead><tr><th>Diagnosis</th><th class="num">Images</th><th class="num">Review first</th><th class="num">Uncertain</th><th class="num">Not flagged</th></tr></thead><tbody>{#each Object.values(t.by_diagnosis) as d (d.name)}<tr><td>{d.name}{#if d.malignant}{" "}<span class="small muted">(malignant)</span>{/if}</td><td class="num">{d.images}</td><td class="num">{d.review_first}</td><td class="num">{d.uncertain}</td><td class="num">{d.not_flagged}</td></tr>{/each}</tbody></table></div>
			{:else}<p>The final test has not been run on this model yet, so there are no headline results to show.</p>{/if}
		</div>
		<div class="pad"><h3>Data</h3>
			<dl><dt class="label">Source</dt><dd>HAM10000, through the ISIC 2018 challenge. ISIC 2018 Task 1 for outlines.</dd>
				<dt class="label">Training images</dt><dd>{n(m.splits.splits.train.images)} for the risk score, {n(m.splits.outline.train)} for outlines. Photos of one lesion are never split between training and checking.</dd>
				<dt class="label">Malignant means</dt><dd>Melanoma, basal cell carcinoma, and actinic keratosis or Bowen's disease, which is pre-cancerous or very early cancer.</dd>
				<dt class="label">Who is missing</dt><dd>The images come mostly from fair-skinned patients in Austria and Australia. Skin tone is not recorded.</dd>
				<dt class="label">Cutoffs</dt><dd>Not flagged below {pct(m.calibration.low)}, Review first from {pct(m.calibration.high)}. Chosen on {n(m.splits.splits.val.images + m.splits.splits.cal.images)} images kept out of training, aiming to catch 95% of cancers.</dd></dl></div>
	</section>
{:else}<Unmeasured />{/if}

<section class="pad tint three"><div><h3 class="label">Made by</h3><p>Arnav Garg. <a href={REPO}>Code on GitHub</a></p></div><div><h3 class="label">Data credit</h3><p>Tschandl, Rosendahl and Kittler, <a href="https://doi.org/10.1038/sdata.2018.161">HAM10000</a> (2018), CC BY-NC 4.0. Codella and others, <a href="https://arxiv.org/abs/1902.03368">ISIC 2018</a>. Images are resized copies.</p></div><div><h3 class="label">Status</h3><p>Research prototype for non-commercial use. Not a medical device and not reviewed by any regulator.</p></div></section>

<style>
	section { border-bottom: 1px solid var(--line); } .hero { padding-block: 48px; } h2 { max-width: 900px; font-size: 48px; line-height: 52px; letter-spacing: -0.5px; } .hero p { max-width: 620px; margin-top: 16px; font-size: 17px; line-height: 26px; color: var(--ink-2); }
	h3:not(.label) { font-size: 20px; line-height: 28px; margin-bottom: 12px; } .two { display: grid; grid-template-columns: 1fr 1fr; } .two > * + * { border-left: 1px solid var(--line); } ul li { padding: 10px 0; border-top: 1px solid var(--line); } .tint { background: var(--ground); }
	ol { display: grid; grid-template-columns: repeat(5, 1fr); margin-bottom: 14px; background: var(--surface); border: 1px solid var(--line); } ol li { display: grid; gap: 4px; padding: 14px 16px; } ol li + li { border-left: 1px solid var(--line); } strong { font-weight: 600; }
	table { margin: 14px 0; } th.num { font-family: var(--sans); } td.num, th.num { padding-left: 12px; } .gap { margin-top: 32px; } dl { display: grid; gap: 4px; } dd { margin-bottom: 14px; } .scroll { overflow-x: auto; } .three { display: grid; grid-template-columns: repeat(3, 1fr); gap: 32px; border: 0; margin-top: auto; } .three p { margin-top: 6px; }
	@media (max-width: 899px) { .hero { padding-block: 32px; } h2 { font-size: 32px; line-height: 36px; } .two, .three, ol { grid-template-columns: minmax(0, 1fr); } .two > * + * { border-left: 0; border-top: 1px solid var(--line); } ol li + li { border-left: 0; border-top: 1px solid var(--line); } .three { gap: 20px; } }
</style>
