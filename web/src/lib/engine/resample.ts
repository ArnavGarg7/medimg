/** Image resizing that gives the same pixels as Pillow, which the model was trained with. Canvas resizing differs between browsers. */
export interface RGB { data: Uint8ClampedArray; width: number; height: number }

const sinc = (x: number) => (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x));
const FILTERS = {
	bilinear: { support: 1, f: (x: number) => Math.max(0, 1 - Math.abs(x)) },
	lanczos: { support: 3, f: (x: number) => (Math.abs(x) < 3 ? sinc(x) * sinc(x / 3) : 0) }
};
export type Filter = keyof typeof FILTERS;

function weights(from: number, to: number, filter: Filter) {
	const { support, f } = FILTERS[filter], scale = from / to, fs = Math.max(scale, 1), reach = support * fs;
	return Array.from({ length: to }, (_, i) => {
		const c = (i + 0.5) * scale, lo = Math.max(0, Math.trunc(c - reach + 0.5)), hi = Math.min(from, Math.trunc(c + reach + 0.5));
		const w = Float64Array.from({ length: hi - lo }, (_, k) => f((lo + k + 0.5 - c) / fs)), sum = w.reduce((a, b) => a + b, 0);
		return { lo, w: w.map((v) => v / sum) };
	});
}

const clip = (v: number) => (v <= 0 ? 0 : v >= 255 ? 255 : Math.floor(v + 0.5));

export function resize(im: RGB, width: number, height: number, filter: Filter): RGB {
	const wx = weights(im.width, width, filter), wy = weights(im.height, height, filter);
	const mid = new Uint8ClampedArray(width * im.height * 3), out = new Uint8ClampedArray(width * height * 3);
	for (let y = 0; y < im.height; y++) for (let x = 0; x < width; x++) {
		const { lo, w } = wx[x]; let r = 0, g = 0, b = 0, p = (y * im.width + lo) * 3;
		for (let k = 0; k < w.length; k++, p += 3) { r += im.data[p] * w[k]; g += im.data[p + 1] * w[k]; b += im.data[p + 2] * w[k]; }
		const q = (y * width + x) * 3; mid[q] = clip(r); mid[q + 1] = clip(g); mid[q + 2] = clip(b);
	}
	for (let y = 0; y < height; y++) { const { lo, w } = wy[y]; for (let x = 0; x < width * 3; x++) { let s = 0; for (let k = 0, p = lo * width * 3 + x; k < w.length; k++, p += width * 3) s += mid[p] * w[k]; out[y * width * 3 + x] = clip(s); } }
	return { data: out, width, height };
}

export function centreSquare(im: RGB): RGB {
	const s = Math.min(im.width, im.height), x = Math.floor((im.width - s) / 2), y = Math.floor((im.height - s) / 2), data = new Uint8ClampedArray(s * s * 3);
	for (let r = 0; r < s; r++) data.set(im.data.subarray(((y + r) * im.width + x) * 3, ((y + r) * im.width + x + s) * 3), r * s * 3);
	return { data, width: s, height: s };
}

const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
/** Channel-first, normalised model input, optionally mirrored. */
export function tensor(im: RGB, out: Float32Array, at = 0, flipX = false, flipY = false) {
	const { width: w, height: h, data } = im, n = w * h;
	for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
		const p = ((flipY ? h - 1 - y : y) * w + (flipX ? w - 1 - x : x)) * 3, q = at + y * w + x;
		for (let c = 0; c < 3; c++) out[q + c * n] = (data[p + c] / 255 - MEAN[c]) / STD[c];
	}
}
