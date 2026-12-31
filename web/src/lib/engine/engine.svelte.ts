import { asset } from '$app/paths';
import type { FromWorker, Manifest, Result, ToWorker } from '../types.ts';

export interface Case { id: number; name: string; url: string; blob: Blob; state: 'waiting' | 'done' | 'failed'; result?: Result; error?: string; truth?: string }

/** `asset` for files made by the export step, which TypeScript can't know about. */
export const appFile = (path: string) => (asset as (p: string) => string)(`app/${path}`);

class Engine {
	manifest = $state.raw<Manifest | null>(null);
	/** missing: the model package has not been exported into static/app yet */
	status = $state<'idle' | 'missing' | 'waiting' | 'loading' | 'ready' | 'failed'>('idle');
	loaded = $state(0); total = $state(0); problem = $state('');
	cases = $state.raw<Case[]>([]); current = $state<number | null>(null);
	#worker: Worker | null = null; #next = 1; #info: Promise<void> | null = null;

	get active() { return this.cases.find((c) => c.id === this.current) ?? null; }

	/** Results and texts only: small, needed by every page. */
	info() {
		return (this.#info ??= (async () => {
			try {
				const r = await fetch(appFile('manifest.json')); if (!r.ok || !r.headers.get('content-type')?.includes('json')) { this.status = 'missing'; return; }
				this.manifest = await r.json(); this.total = this.manifest!.files.classifier.bytes + this.manifest!.files.outline.bytes; this.status = 'waiting';
			} catch { this.#info = null; this.status = 'failed'; this.problem = 'Check your connection, then reload the page.'; }
		})());
	}

	/** Downloads the models. Only the pages that analyse images call this. */
	async start() {
		await this.info(); if (this.status !== 'waiting' || !this.manifest) return;
		this.status = 'loading';
		const w = (this.#worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }));
		w.onmessage = ({ data }: MessageEvent<FromWorker>) => {
			if (data.type === 'progress') this.loaded = data.loaded;
			else if (data.type === 'ready') { this.loaded = this.total; this.status = 'ready'; }
			else if (data.type === 'failed') { this.status = 'failed'; this.problem = data.message; w.terminate(); }
			else this.#set(data.id, data.type === 'result' ? { state: 'done', result: data.result } : { state: 'failed', error: data.message });
		};
		w.onerror = (e) => { this.status = 'failed'; this.problem = e.message || 'The model could not start in this browser.'; };
		w.postMessage({ type: 'load', manifest: this.manifest, base: new URL(appFile(''), location.href).href.replace(/\/?$/, '/') } satisfies ToWorker);
	}

	#set(id: number, change: Partial<Case>) { this.cases = this.cases.map((c) => (c.id === id ? { ...c, ...change } : c)); }

	add(files: { blob: Blob; name: string; truth?: string }[]) {
		const fresh = files.map((f) => ({ id: this.#next++, name: f.name.replace(/\.[^.]+$/, ''), blob: f.blob, url: URL.createObjectURL(f.blob), state: 'waiting' as const, truth: f.truth }));
		if (!fresh.length) return;
		this.cases = [...this.cases, ...fresh]; this.current = fresh[0].id;
		for (const c of fresh) this.#worker?.postMessage({ type: 'analyse', id: c.id, blob: c.blob } satisfies ToWorker);
	}

	async addSample(s: { id: string; dx: string }) {
		const there = this.cases.find((c) => c.name === s.id); if (there) { this.current = there.id; return; }
		const r = await fetch(appFile(`samples/${s.id}.jpg`)); if (r.ok) this.add([{ blob: await r.blob(), name: s.id, truth: this.name(s.dx) }]);
	}

	clear() { for (const c of this.cases) URL.revokeObjectURL(c.url); this.cases = []; this.current = null; }
	name(code: string) { return this.manifest?.classes.find((c) => c.code === code)?.name ?? code; }
}

export const engine = new Engine();
