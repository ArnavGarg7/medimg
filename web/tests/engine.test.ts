import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { checks, reasonWithheld, risk, sigmoid, zoneOf } from '../src/lib/engine/decide.ts';
import { quality } from '../src/lib/engine/quality.ts';
import { centreSquare, resize, tensor, type RGB } from '../src/lib/engine/resample.ts';
import { contour, largestRegion, measure } from '../src/lib/engine/shape.ts';
import type { Manifest } from '../src/lib/types.ts';

const F = JSON.parse(readFileSync(new URL('./parity.json', import.meta.url), 'utf8')), rgb = (d: number[], w: number, h: number): RGB => ({ data: Uint8ClampedArray.from(d), width: w, height: h });
const worst = (a: ArrayLike<number>, b: ArrayLike<number>) => { expect(a.length).toBe(b.length); let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

describe('same pixels as the Python training code', () => {
	const im = rgb(F.image, 151, 113), sq = centreSquare(im), up = resize(sq, 160, 160, 'lanczos'), down = resize(up, 72, 72, 'bilinear');
	it('crops', () => expect(worst(sq.data, F.square)).toBe(0));
	it('resizes', () => { expect(worst(up.data, F.lanczos)).toBeLessThanOrEqual(1); expect(worst(down.data, F.bilinear)).toBeLessThanOrEqual(1); expect(worst(resize(im, 64, 64, 'lanczos').data, F.squash)).toBeLessThanOrEqual(1); });
	it('measures quality', () => { const q = quality(rgb(F.bilinear, 72, 72)); expect(q.brightness).toBeCloseTo(F.brightness, 9); expect(q.focus).toBeCloseTo(F.focus, 9); });
	it('normalises', () => { const t = new Float32Array(3 * 72 * 72); tensor(rgb(F.bilinear, 72, 72), t); expect(worst(t.filter((_, i) => i % 97 === 0), F.tensor)).toBeLessThan(1e-5); });
});

const m = { classes: ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC'].map((code, i) => ({ code, name: code, malignant: [0, 2, 3].includes(i) })), calibration: { scale: 0.8, shift: -0.2, low: 0.2, high: 0.6 }, quality: { brightness_min: 0.3, brightness_max: 0.9, focus_min: 0.05, grain_max: 0.4, similarity_min: 0.5, area_min: 0.003, area_max: 0.98 } } as Manifest;

describe('decision', () => {
	it('matches the Python risk', () => F.logits.forEach((l: number[], i: number) => expect(risk(l, 0, m)).toBeCloseTo(sigmoid(0.8 * F.malignant_logit[i] - 0.2), 9)));
	it('puts a score exactly on a cutoff in the more careful group', () => { expect(zoneOf(0.6, m)).toBe('review'); expect(zoneOf(0.2, m)).toBe('uncertain'); expect(zoneOf(0.1999, m)).toBe('clear'); });
	it('fails black, blurred and unfamiliar images', () => {
		const good = { brightness: 0.6, focus: 0.1, area: 0.2, similarity: 0.8 }, bad = (o: object) => checks({ ...good, ...o }, m.quality).filter((c) => !c.pass).map((c) => c.key);
		expect(bad({})).toEqual([]); expect(bad({ brightness: 0 })).toEqual(['brightness']); expect(bad({ focus: 0.01 })).toEqual(['focus']); expect(bad({ focus: 0.5 })).toEqual(['grain']); expect(bad({ similarity: 0.1 })).toEqual(['dermoscopy']); expect(bad({ area: 0 })).toEqual(['lesion']); expect(bad({ focus: NaN })).toEqual(['focus', 'grain']);
		const v = { ...good, brightness: 0.1, focus: 0.01 }; expect(reasonWithheld(checks(v, m.quality), v, m.quality)).toMatch(/^This image is too dark and out of focus\./);
	});
});

describe('lesion shape', () => {
	const n = 128, field = (f: (x: number, y: number) => number) => Float32Array.from({ length: n * n }, (_, i) => f(i % n, Math.floor(i / n)));
	it('measures a circle as round and even', () => { const z = field((x, y) => 30 - Math.hypot(x - 64, y - 60)), r = largestRegion(z, n), c = contour(r, z, n), s = measure(r, c, n, 1); expect(s.area).toBeCloseTo((Math.PI * 900) / n ** 2, 2); expect(s.border).toBeGreaterThan(0.98); expect(s.border).toBeLessThan(1.05); expect(s.asymmetry).toBeLessThan(0.05); for (const [x, y] of c) expect(Math.hypot(x * n - 64.5, y * n - 60.5)).toBeCloseTo(30, -0.5); });
	it('undoes the squash of a wide image', () => { const z = field((x, y) => 1 - Math.hypot((x - 64) / 24, (y - 64) / 32)), r = largestRegion(z, n); expect(measure(r, contour(r, z, n), n, 4 / 3).border).toBeLessThan(1.05); });
	it('scores a jagged, lopsided shape higher', () => { const z = field((x, y) => { const a = Math.atan2(y - 64, x - 64); return 26 + 9 * Math.sin(7 * a) + 9 * Math.cos(a) * Math.sin(2 * a + 1) - Math.hypot(x - 64, y - 64); }), r = largestRegion(z, n), s = measure(r, contour(r, z, n), n, 1); expect(s.border).toBeGreaterThan(1.4); expect(s.asymmetry).toBeGreaterThan(0.08); });
	it('keeps only the largest region and closes at the image edge', () => { const z = field((x, y) => Math.max(20 - Math.hypot(x, y - 64), 5 - Math.hypot(x - 100, y - 20))), r = largestRegion(z, n), c = contour(r, z, n); expect(r.every((i) => i % n < 25)).toBe(true); expect(c.length).toBeGreaterThan(20); expect(Math.min(...c.map((p) => p[0]))).toBeLessThan(0.01); });
	it('handles no lesion', () => { const z = field(() => -1), r = largestRegion(z, n); expect(r).toEqual([]); expect(contour(r, z, n)).toEqual([]); });
});
