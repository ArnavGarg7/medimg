import type { Point } from '../types.ts';

/** Largest connected region where the outline model says "lesion" (logit above 0). */
export function largestRegion(z: ArrayLike<number>, n: number) {
	const seen = new Uint8Array(n * n); let best: number[] = [];
	for (let s = 0; s < n * n; s++) {
		if (seen[s] || !(z[s] > 0)) continue;
		const region = [s]; seen[s] = 1;
		for (let k = 0; k < region.length; k++) {
			const i = region[k], x = i % n;
			for (const j of [x > 0 ? i - 1 : -1, x < n - 1 ? i + 1 : -1, i - n, i + n]) if (j >= 0 && j < n * n && !seen[j] && z[j] > 0) { seen[j] = 1; region.push(j); }
		}
		if (region.length > best.length) best = region;
	}
	return best;
}

/** Outer edge of the region as a smooth closed line, in 0-1 image coordinates. */
export function contour(region: number[], z: ArrayLike<number>, n: number): Point[] {
	if (region.length < 8) return [];
	const m = n + 2, v = new Float32Array(m * m).fill(-1);                // padded, so regions touching the edge still close
	for (const i of region) v[(Math.floor(i / n) + 1) * m + (i % n) + 1] = Math.min(z[i], 6);
	for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const q = (y + 1) * m + x + 1; if (v[q] === -1) v[q] = Math.min(-0.05, Math.max(z[y * n + x], -6)); }
	const pts = new Map<string, Point>(), link = new Map<string, string>();
	const cut = (ax: number, ay: number, bx: number, by: number) => {
		const a = v[ay * m + ax], b = v[by * m + bx], t = a / (a - b), key = `${Math.min(ax, bx)},${Math.min(ay, by)},${ax === bx ? 'v' : 'h'}`;
		pts.set(key, [ax + (bx - ax) * t, ay + (by - ay) * t]); return key;
	};
	for (let y = 0; y < m - 1; y++) for (let x = 0; x < m - 1; x++) {
		const c = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]] as const, on = c.map(([a, b]) => v[b * m + a] > 0);
		// Walk the four sides; the line enters where we go inside -> outside and leaves at the next outside -> inside.
		const out: string[] = [], inn: string[] = [];
		for (let k = 0; k < 4; k++) { const a = c[k], b = c[(k + 1) % 4]; if (on[k] !== on[(k + 1) % 4]) (on[k] ? out : inn).push(cut(a[0], a[1], b[0], b[1])); }
		if (out.length === 1) link.set(out[0], inn[0]);
		else if (out.length === 2) { const first = on[0] ? [inn[1], inn[0]] : [inn[0], inn[1]]; link.set(out[0], first[0]); link.set(out[1], first[1]); }
	}
	let best: string[] = []; const done = new Set<string>();
	for (const s of link.keys()) { if (done.has(s)) continue; const loop: string[] = []; let k: string | undefined = s; while (k !== undefined && !done.has(k)) { done.add(k); loop.push(k); k = link.get(k); } if (loop.length > best.length) best = loop; }
	let line = best.map((k) => pts.get(k)!);
	for (let r = 0; r < 3; r++) line = line.map((p, i) => { const a = line[(i + line.length - 1) % line.length], b = line[(i + 1) % line.length]; return [(a[0] + 2 * p[0] + b[0]) / 4, (a[1] + 2 * p[1] + b[1]) / 4]; });
	const clamp = (t: number) => Math.min(1, Math.max(0, (t - 0.5) / n));
	return line.filter((_, i) => i % 2 === 0).map(([x, y]) => [clamp(x), clamp(y)]);
}

/** Size, symmetry and edge measures. `aspect` is image width / height: the mask is square, the image may not be. */
export function measure(region: number[], line: Point[], n: number, aspect: number) {
	let cx = 0, cy = 0; const P = region.map((i) => [((i % n) + 0.5) * aspect, Math.floor(i / n) + 0.5] as Point);
	for (const [x, y] of P) { cx += x; cy += y; } cx /= P.length; cy /= P.length;
	let xx = 0, yy = 0, xy = 0; for (const [x, y] of P) { xx += (x - cx) ** 2; yy += (y - cy) ** 2; xy += (x - cx) * (y - cy); }
	const angle = 0.5 * Math.atan2(2 * xy, xx - yy), set = new Set(region);
	const mirror = (t: number) => { const c = Math.cos(2 * t), s = Math.sin(2 * t); let same = 0;
		for (const [x, y] of P) { const dx = x - cx, dy = y - cy, u = Math.floor((cx + dx * c + dy * s) / aspect), v = Math.floor(cy + dx * s - dy * c); if (u >= 0 && u < n && v >= 0 && v < n && set.has(v * n + u)) same++; }
		return 1 - same / P.length; };
	let peri = 0, area2 = 0; for (let i = 0; i < line.length; i++) { const a = line[i], b = line[(i + 1) % line.length], ax = a[0] * aspect, bx = b[0] * aspect; peri += Math.hypot(ax - bx, a[1] - b[1]); area2 += ax * b[1] - bx * a[1]; }
	return { area: region.length / (n * n), asymmetry: (mirror(angle) + mirror(angle + Math.PI / 2)) / 2, border: line.length > 2 ? (peri * peri) / (2 * Math.PI * Math.abs(area2)) : 1 };
}
