import type { RGB } from './resample.ts';

/** Same formulas as quality() in src/medimg/triage/web.py. */
export function quality({ data, width: w, height: h }: RGB) {
	const g = new Float64Array(w * h); let sum = 0;
	for (let i = 0; i < g.length; i++) sum += g[i] = (0.299 * data[i * 3] + 0.587 * data[i * 3 + 1] + 0.114 * data[i * 3 + 2]) / 255;
	const mean = sum / g.length; let v = 0, lap = 0;
	for (const x of g) v += (x - mean) ** 2;
	for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const i = y * w + x; lap += Math.abs(4 * g[i] - g[i - w] - g[i + w] - g[i - 1] - g[i + 1]); }
	return { brightness: mean, focus: lap / ((w - 2) * (h - 2)) / (Math.sqrt(v / g.length) + 0.02) };
}
