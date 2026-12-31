<script lang="ts">
	import type { Point, Result } from '#lib/types.ts';
	import Icon from './Icon.svelte';
	type View = 'original' | 'outline' | 'heatmap';
	let { url, name, width, height, view = 'original', opacity = 0.85, outline = [], heat, tools = true, dim = false }: { url: string; name: string; width: number; height: number; view?: View; opacity?: number; outline?: Point[]; heat?: Result['heat']; tools?: boolean; dim?: boolean } = $props();

	let zoom = $state(1), px = $state(0), py = $state(0), compare = $state(false), split = $state(50), canvas = $state<HTMLCanvasElement>(), stage = $state<HTMLElement>(), drag: { x: number; y: number } | null = null;
	const path = $derived(outline.length ? 'M' + outline.map(([x, y]) => `${(x * width).toFixed(1)} ${(y * height).toFixed(1)}`).join('L') + 'Z' : '');
	const side = $derived(Math.min(width, height)), stroke = $derived(Math.max(width, height) / 260);
	$effect(() => { void url; reset(); });

	/** Ochre where the evidence is, transparent elsewhere. */
	$effect(() => {
		if (!canvas || !heat) return;
		const n = heat.size, small = new OffscreenCanvas(n, n), s = small.getContext('2d')!, im = s.createImageData(n, n), top = Math.max(...heat.values, 1e-9);
		heat.values.forEach((v, i) => im.data.set([214, 116, 38, Math.round(Math.max(0, v / top) * 215)], i * 4)); s.putImageData(im, 0, 0);
		canvas.width = canvas.height = 288; const g = canvas.getContext('2d')!; g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(small, 0, 0, 288, 288);
	});

	function set(z: number) { zoom = Math.min(8, Math.max(1, z)); if (zoom === 1) px = py = 0; }
	function reset() { zoom = 1; px = py = 0; compare = false; split = 50; }
	function wheel(e: WheelEvent) { if (!tools || !(e.ctrlKey || zoom > 1)) return; e.preventDefault(); set(zoom * (e.deltaY < 0 ? 1.15 : 0.87)); }
	function down(e: PointerEvent) { if (zoom > 1 && !(e.target as HTMLElement).closest('input')) { drag = { x: e.clientX - px, y: e.clientY - py }; stage?.setPointerCapture(e.pointerId); } }
	function move(e: PointerEvent) { if (drag) { px = e.clientX - drag.x; py = e.clientY - drag.y; } }
	function key(e: KeyboardEvent) { const k = { ArrowLeft: [40, 0], ArrowRight: [-40, 0], ArrowUp: [0, 40], ArrowDown: [0, -40] }[e.key]; if (k && zoom > 1) { e.preventDefault(); px += k[0]; py += k[1]; } else if (e.key === '+' || e.key === '=') set(zoom * 1.4); else if (e.key === '-') set(zoom / 1.4); }
</script>

<div class="viewer">
	{#if tools}
		<div class="tools noprint" role="toolbar" aria-label="Viewer tools">
			<button aria-label="Zoom in" title="Zoom in" onclick={() => set(zoom * 1.4)}><Icon name="in" /></button>
			<button aria-label="Zoom out" title="Zoom out" onclick={() => set(zoom / 1.4)} disabled={zoom === 1}><Icon name="out" /></button>
			<button aria-label="Reset view" title="Reset view" onclick={reset}><Icon name="reset" /></button>
			<button aria-label="Compare with original" title="Compare with original" aria-pressed={compare} disabled={view === 'original'} onclick={() => (compare = !compare)}><Icon name="compare" /></button>
		</div>
	{/if}
	<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
	<div class={['stage', { grab: zoom > 1 }]} bind:this={stage} role="group" aria-label="Image of {name}. Use plus, minus and the arrow keys to zoom and move." tabindex={tools ? 0 : -1} onwheel={wheel} onpointerdown={down} onpointermove={move} onpointerup={() => (drag = null)} onpointercancel={() => (drag = null)} onkeydown={key}>
		<div class="frame" style:aspect-ratio="{width} / {height}" style:--r={width / height} style:transform="translate({px}px, {py}px) scale({zoom})">
			<img class={{ dim }} src={url} alt="Dermoscopy image {name}" draggable="false" />
			<div class="over" style:opacity style:clip-path={compare ? `inset(0 0 0 ${split}%)` : null}>
				{#if view === 'heatmap' && heat}
					<canvas bind:this={canvas} style:left="{((width - side) / 2 / width) * 100}%" style:top="{((height - side) / 2 / height) * 100}%" style:width="{(side / width) * 100}%"></canvas>
				{:else if view === 'outline' && path}
					<svg viewBox="0 0 {width} {height}" aria-hidden="true"><path d={path} stroke="#fff" stroke-width={stroke * 2.2} opacity="0.55" /><path d={path} stroke="#2f6f73" stroke-width={stroke * 1.3} /></svg>
				{/if}
			</div>
			{#if compare && view !== 'original'}<i class="split" style:left="{split}%"></i>{/if}
		</div>
		{#if compare && view !== 'original'}<input type="range" class="wipe" min="0" max="100" bind:value={split} aria-label="Move the comparison line" />{/if}
		{#if tools}<span class="mono zoom">{Math.round(zoom * 100)}%</span>{/if}
	</div>
</div>

<style>
	.viewer { display: flex; flex: 1; min-height: 0; background: var(--viewer); color: var(--viewer-ink); }
	.tools { display: flex; flex-direction: column; gap: 8px; padding: 16px 8px; border-right: 1px solid var(--viewer-line); }
	.tools button { display: grid; place-items: center; width: 36px; height: 36px; border: 1px solid var(--viewer-line); border-radius: 2px; background: none; color: inherit; }
	.tools button:hover:not(:disabled) { border-color: var(--viewer-2); } .tools button:disabled { opacity: 0.35; cursor: default; } .tools button[aria-pressed='true'] { background: var(--teal); }
	.stage { position: relative; display: grid; flex: 1; place-items: center; min-width: 0; padding: 24px; overflow: hidden; container-type: size; }
	.grab { cursor: grab; touch-action: none; }
	.frame { position: relative; width: min(100cqw, 100cqh * var(--r)); }
	img { width: 100%; height: 100%; user-select: none; } .dim { opacity: 0.9; }
	.over, .over svg { position: absolute; inset: 0; width: 100%; height: 100%; } .over { pointer-events: none; }
	path { fill: none; stroke-linejoin: round; }
	canvas { position: absolute; aspect-ratio: 1; }
	.split { position: absolute; top: 0; bottom: 0; width: 1px; background: #fff; }
	.wipe { position: absolute; bottom: 12px; left: 20%; width: 60%; }
	.zoom { position: absolute; right: 16px; bottom: 12px; font-size: 13px; color: var(--viewer-2); }
	@media (max-width: 899px) { .viewer { flex-direction: column-reverse; } .tools { flex-direction: row; border-right: 0; border-top: 1px solid var(--viewer-line); padding: 8px 16px; } .tools button { width: 44px; height: 44px; } .stage { padding: 12px; } }
</style>
