import type { Check, Manifest, Zone } from '../types.ts';

export const sigmoid = (x: number) => 1 / (1 + Math.exp(-Math.min(60, Math.max(-60, x))));
const lse = (a: number[]) => { const m = Math.max(...a); return m + Math.log(a.reduce((s, v) => s + Math.exp(v - m), 0)); };

/** Calibrated chance that the lesion is one of the three malignant diagnoses. */
export function risk(logits: ArrayLike<number>, at: number, m: Manifest) {
	const z = m.classes.map((_, i) => logits[at + i]), side = (mal: boolean) => lse(z.filter((_, i) => m.classes[i].malignant === mal));
	return sigmoid(m.calibration.scale * (side(true) - side(false)) + m.calibration.shift);
}

export const zoneOf = (p: number, m: Manifest): Zone => (p >= m.calibration.high ? 'review' : p >= m.calibration.low ? 'uncertain' : 'clear');

export function checks(v: { brightness: number; focus: number; area: number; similarity: number }, q: Manifest['quality']): Check[] {
	const grain = q.grain_max ?? Infinity, dark = v.brightness < q.brightness_min, pct = (x: number) => `${Math.round(x * 100)}%`;
	return [
		{ key: 'focus', label: 'Focus', pass: v.focus >= q.focus_min, value: v.focus.toFixed(3), limit: `min ${q.focus_min.toFixed(3)}` },
		{ key: 'grain', label: 'Low grain', pass: v.focus <= grain, value: v.focus.toFixed(3), limit: `max ${grain.toFixed(3)}` },
		{ key: 'brightness', label: 'Brightness', pass: !dark && v.brightness <= q.brightness_max, value: pct(v.brightness), limit: v.brightness > q.brightness_max ? `max ${pct(q.brightness_max)}` : `min ${pct(q.brightness_min)}` },
		{ key: 'lesion', label: 'Lesion visible', pass: v.area >= q.area_min && v.area <= q.area_max, value: v.area > 0 ? `${(v.area * 100).toFixed(1)}%` : 'none', limit: 'of image' },
		{ key: 'dermoscopy', label: 'Looks like dermoscopy', pass: v.similarity >= q.similarity_min, value: v.similarity.toFixed(2), limit: `min ${q.similarity_min.toFixed(2)}` }
	];
}

export function reasonWithheld(c: Check[], v: { brightness: number }, q: Manifest['quality']) {
	const bad = new Set(c.filter((x) => !x.pass).map((x) => x.key)), why: string[] = [];
	if (bad.has('brightness')) why.push(v.brightness < q.brightness_min ? 'too dark' : 'too bright');
	if (bad.has('focus')) why.push('out of focus');
	if (bad.has('grain')) why.push('too grainy');
	if (bad.has('dermoscopy')) why.push('unlike the dermoscopy images the model learned from');
	const list = why.length > 1 ? `${why.slice(0, -1).join(', ')} and ${why.at(-1)}` : why[0];
	const first = list ? `This image is ${list}.` : 'No clear lesion was found in this image.';
	return `${first} Retake it, or have a clinician look directly.`;
}

export function reasonScored(zone: Zone, m: Manifest, topMalignant: string) {
	const pct = (x: number) => `${Math.round(x * 100)}%`, name = m.classes.find((c) => c.code === topMalignant)!.name.replace(/^[A-Z]/, (s) => s.toLowerCase());
	if (zone === 'review') return `The risk is at or above the ${pct(m.calibration.high)} cutoff. Of the malignant types, it looks most like ${name}.`;
	if (zone === 'uncertain') return `The risk is between ${pct(m.calibration.low)} and ${pct(m.calibration.high)}, where the model can't tell reliably. A clinician should decide.`;
	return `The risk is below the ${pct(m.calibration.low)} cutoff. This does not mean the lesion is harmless.`;
}
