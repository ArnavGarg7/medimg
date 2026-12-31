<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { resolve } from '$app/paths';
	import Badge from '#lib/components/Badge.svelte';
	import Drop from '#lib/components/Drop.svelte';
	import Icon from '#lib/components/Icon.svelte';
	import Pick from '#lib/components/Pick.svelte';
	import Status from '#lib/components/Status.svelte';
	import Top from '#lib/components/Top.svelte';
	import Viewer from '#lib/components/Viewer.svelte';
	import { engine, type Case } from '#lib/engine/engine.svelte.ts';
	import { pct, ZONE } from '#lib/format.ts';
	import type { Zone } from '#lib/types.ts';

	const ORDER: Zone[] = ['review', 'withheld', 'uncertain', 'clear'], KEYS = ['review', 'uncertain', 'clear', 'withheld'] as const;
	let filter = $state<Zone | 'all'>('all'), sort = $state<'rank' | 'name' | 'risk' | 'area'>('rank'), up = $state(true);
	onMount(() => { engine.start(); });

	/** Most urgent first. "Can't assess" sits just below "Review first": nobody has looked at those lesions yet. */
	const urgency = (a: Case, b: Case) => { if (!a.result || !b.result) return a.result ? -1 : b.result ? 1 : a.id - b.id; return ORDER.indexOf(a.result.zone) - ORDER.indexOf(b.result.zone) || (b.result.risk?.p ?? 0) - (a.result.risk?.p ?? 0) || a.id - b.id; };
	const ranked = $derived([...engine.cases].sort(urgency).map((c, i) => ({ c, rank: i + 1 })));
	const rows = $derived.by(() => {
		const v = { rank: (x: (typeof ranked)[0]) => x.rank, name: (x: (typeof ranked)[0]) => x.c.name, risk: (x: (typeof ranked)[0]) => -(x.c.result?.risk?.p ?? -1), area: (x: (typeof ranked)[0]) => -(x.c.result?.shape?.area ?? -1) }[sort];
		return ranked.filter((x) => filter === 'all' || x.c.result?.zone === filter).sort((a, b) => (v(a) < v(b) ? -1 : v(a) > v(b) ? 1 : 0) * (up ? 1 : -1));
	});
	const counts = $derived(Object.fromEntries(KEYS.map((k) => [k, engine.cases.filter((c) => c.result?.zone === k).length])) as Record<Zone, number>), done = $derived(engine.cases.filter((c) => c.state !== 'waiting').length);
	const by = (k: typeof sort) => { if (sort === k) up = !up; else { sort = k; up = true; } };
	const sel = $derived(engine.active);
</script>

<svelte:head><title>Queue – Medimg</title><meta name="description" content="Rank several dermoscopy images by urgency, on your own device." /></svelte:head>

<Top>
	{#snippet title()}Queue{/snippet}
	{#snippet info()}{#if engine.cases.length}{done < engine.cases.length ? `${done} of ${engine.cases.length} analysed` : `${engine.cases.length} ${engine.cases.length === 1 ? 'case' : 'cases'}, most urgent first`}{/if}{/snippet}
	{#snippet actions()}{#if engine.cases.length}<button class="btn" onclick={() => print()}><Icon name="print" />Export PDF</button><button class="btn" onclick={() => engine.clear()}>Clear</button>{/if}<Pick label="Add images" multiple />{/snippet}
</Top>

<Drop disabled={engine.status !== 'ready'}>
	{#if !engine.cases.length}
		<div class="empty pad"><h2>Rank several images at once</h2><p class="muted">Add or drop your images here. They are analysed one by one on this device, then listed with the most urgent first.</p>
			{#if engine.manifest?.samples.length}<button class="btn" disabled={engine.status !== 'ready'} onclick={async () => { for (const s of engine.manifest!.samples) await engine.addSample(s); }}>Try with the sample cases</button>{/if}</div>
	{:else}
		<section class="sum" aria-label="Summary">
			<ul>{#each KEYS as k (k)}<li class="small"><i class={[k, { hatch: k === 'withheld' || k === 'uncertain' }]}></i>{ZONE[k]} <span class="mono">{counts[k]}</span></li>{/each}</ul>
			<div class="stack" aria-hidden="true">{#each KEYS as k (k)}{#if counts[k]}<i class={[k, { hatch: k === 'withheld' || k === 'uncertain' }]} style:flex={counts[k]}></i>{/if}{/each}</div>
		</section>
		<div class="cols">
			<section class="list">
				<div class="filters noprint" role="group" aria-label="Show">{#each ['all', ...KEYS] as const as k (k)}<button aria-pressed={filter === k} onclick={() => (filter = k)}>{k === 'all' ? `All (${engine.cases.length})` : ZONE[k]}</button>{/each}</div>
				<div class="scroll"><table>
					<thead><tr>{#each [['rank', 'Rank'], ['', 'Image'], ['name', 'Case'], ['', 'Decision'], ['risk', 'Risk'], ['', 'Quality'], ['area', 'Area']] as const as [k, t] (t)}<th aria-sort={k && sort === k ? (up ? 'ascending' : 'descending') : undefined}>{#if k}<button onclick={() => by(k)}>{t}{sort === k ? (up ? ' ↓' : ' ↑') : ''}</button>{:else}{t}{/if}</th>{/each}</tr></thead>
					<tbody>
						{#each rows as { c, rank } (c.id)}
							<tr class={{ on: c.id === engine.current }} onclick={() => (engine.current = c.id)}>
								<td class="mono">{c.result ? rank : '–'}</td><td>{#if c.state !== 'failed'}<img src={c.url} alt="" />{/if}</td><td><button class="mono pick" onclick={() => (engine.current = c.id)} aria-pressed={c.id === engine.current}>{c.name}</button></td>
								{#if c.result}<td><Badge zone={c.result.zone} /></td><td class="mono risk">{#if c.result.risk}<i><b class={{ hot: c.result.zone === 'review' }} style:width="{c.result.risk.p * 100}%"></b></i>{pct(c.result.risk.p)}{:else}<span class="muted">No score</span>{/if}</td><td class="mono small">{c.result.checks.filter((k) => k.pass).length}/{c.result.checks.length} pass</td><td class="mono">{c.result.shape ? pct(c.result.shape.area) : '–'}</td>
								{:else}<td colspan="4" class="muted">{c.state === 'failed' ? c.error : 'Waiting'}</td>{/if}
							</tr>
						{:else}<tr><td colspan="7" class="muted none">No cases in this group.</td></tr>{/each}
					</tbody>
				</table></div>
			</section>
			{#if sel}
				<aside class="noprint">
					<div class="head"><div><p class="label">Selected case</p><p class="mono id">{sel.name}</p></div>{#if sel.result}<Badge zone={sel.result.zone} />{/if}</div>
					<div class="prev"><Viewer url={sel.url} name={sel.name} width={sel.result?.width ?? 4} height={sel.result?.height ?? 3} view={sel.result?.zone === 'withheld' ? 'original' : 'outline'} outline={sel.result?.outline} tools={false} /></div>
					<div class="pad">{#if sel.result}<p class="muted">{sel.result.reason}</p>{/if}{#if sel.truth}<p class="small">Confirmed diagnosis: <strong>{sel.truth}</strong></p>{/if}<button class="btn primary" onclick={() => goto(resolve('/(app)/analyse'))}>Open in Analyse</button></div>
				</aside>
			{/if}
		</div>
	{/if}
</Drop>
<Status />

<style>
	.empty { display: grid; gap: 12px; align-content: center; justify-items: start; flex: 1; max-width: 560px; min-height: 420px; } h2 { font-size: 20px; line-height: 28px; }
	.sum { padding: 16px 24px; border-bottom: 1px solid var(--line); } ul { display: flex; flex-wrap: wrap; gap: 6px 24px; margin-bottom: 10px; } li { display: flex; align-items: center; gap: 8px; font-weight: 500; } li i { width: 10px; height: 10px; border: 1px solid var(--ink-2); }
	.review { background-color: var(--ochre); } .uncertain { background-color: #fff; } .clear { background-color: var(--slate); } .withheld { background-color: #a4adad; }
	.stack { display: flex; height: 10px; border: 1px solid var(--line); } .stack i + i { border-left: 1px solid #fff; }
	.cols { display: grid; grid-template-columns: minmax(0, 8fr) minmax(280px, 4fr); flex: 1; } .list { min-width: 0; border-right: 1px solid var(--line); }
	.filters { display: flex; flex-wrap: wrap; gap: 4px; padding: 8px 24px; background: var(--ground); border-bottom: 1px solid var(--line); } .filters button { min-height: 32px; padding: 4px 12px; border: 0; border-radius: 2px; background: none; color: var(--ink-2); font-weight: 500; } .filters button[aria-pressed='true'] { background: var(--teal); color: #fff; }
	.scroll { overflow-x: auto; } th, td { padding: 8px 12px; white-space: nowrap; } th:first-child, td:first-child { padding-left: 24px; } th button { padding: 4px 0; border: 0; background: none; font-weight: 500; }
	tbody tr { height: 60px; cursor: pointer; } tbody tr:hover { background: var(--ground); } tr.on, tr.on:hover { background: var(--teal-tint); } img { width: 56px; height: 42px; object-fit: cover; } .pick { max-width: 190px; padding: 0; overflow: hidden; border: 0; background: none; text-overflow: ellipsis; } .none { height: 80px; }
	.risk i { display: inline-block; width: 48px; height: 4px; margin-right: 10px; background: var(--line); vertical-align: middle; } .risk b { display: block; height: 100%; background: var(--slate); } .risk .hot { background: var(--ochre); }
	aside { position: sticky; top: 0; align-self: start; } .head { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 16px 24px; } .id { font-size: 16px; overflow-wrap: anywhere; } .prev { display: flex; height: 260px; } aside .pad { display: grid; gap: 14px; }
	@media (max-width: 1099px) { .cols { grid-template-columns: minmax(0, 1fr); } .list { border: 0; } aside { position: static; border-top: 1px solid var(--line); } }
	@media (max-width: 899px) { .sum, .filters { padding-inline: 16px; } .filters button { min-height: 44px; } th:first-child, td:first-child { padding-left: 16px; } th:nth-child(6), td:nth-child(6), th:nth-child(7), td:nth-child(7), th:first-child, td:first-child { display: none; } td[colspan] { display: table-cell; } th:nth-child(2), td:nth-child(2) { padding-left: 16px; } .risk i { display: none; } .pick { max-width: 110px; } th, td { padding-inline: 8px; } }
	@media print { .cols { display: block; } }
</style>
