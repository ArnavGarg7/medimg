/** Runs the models off the main thread. The image arrives here and goes nowhere else. */
import * as ort from 'onnxruntime-web/wasm';
import mjs from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url';
import wasm from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import type { FromWorker, Manifest, Result, ToWorker } from '../types.ts';
import { checks, reasonScored, reasonWithheld, risk, zoneOf } from './decide.ts';
import { quality } from './quality.ts';
import { centreSquare, resize, tensor, type RGB } from './resample.ts';
import { contour, largestRegion, measure } from './shape.ts';

const post = (m: FromWorker) => self.postMessage(m);
let m: Manifest, classifier: ort.InferenceSession, outline: ort.InferenceSession, reference: Int8Array;

async function load(manifest: Manifest, base: string) {
	m = manifest; ort.env.wasm.wasmPaths = { mjs, wasm }; ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
	const total = m.files.classifier.bytes + m.files.outline.bytes; let loaded = 0;
	const get = async (file: string) => {
		const r = await fetch(base + file); if (!r.ok || !r.body) throw new Error(`Could not download ${file}`);
		const parts: Uint8Array[] = [], reader = r.body.getReader();
		for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); loaded += value.length; post({ type: 'progress', loaded: Math.min(loaded, total), total }); }
		return new Uint8Array(await new Blob(parts as BlobPart[]).arrayBuffer());
	};
	const [a, b, c] = await Promise.all([get(m.files.classifier.file), get(m.files.outline.file), fetch(base + 'reference.bin').then((r) => r.arrayBuffer())]);
	const opt: ort.InferenceSession.SessionOptions = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
	classifier = await ort.InferenceSession.create(a, opt); outline = await ort.InferenceSession.create(b, opt); reference = new Int8Array(c);
	post({ type: 'ready', threads: ort.env.wasm.numThreads });
}

async function read(blob: Blob): Promise<RGB> {
	let bmp: ImageBitmap;
	try { bmp = await createImageBitmap(blob); } catch { throw new Error('This file could not be read as an image. Use a JPEG, PNG or WebP.'); }
	const k = Math.min(1, 3000 / Math.max(bmp.width, bmp.height)), w = Math.max(1, Math.round(bmp.width * k)), h = Math.max(1, Math.round(bmp.height * k));
	const g = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true })!; g.fillStyle = '#fff'; g.fillRect(0, 0, w, h); g.imageSmoothingQuality = 'high'; g.drawImage(bmp, 0, 0, w, h); bmp.close();
	const px = g.getImageData(0, 0, w, h).data, data = new Uint8ClampedArray(w * h * 3);
	for (let i = 0, j = 0; i < px.length; i += 4) { data[j++] = px[i]; data[j++] = px[i + 1]; data[j++] = px[i + 2]; }
	return { data, width: w, height: h };
}

function nearest(e: Float32Array) {
	const d = m.model.embedding, s = m.reference.scale;
	return m.reference.cases.map((c, r) => { let dot = 0; for (let k = 0, p = r * d; k < d; k++) dot += e[k] * reference[p + k]; return { ...c, score: dot / s }; }).sort((a, b) => b.score - a.score).slice(0, 5);
}

async function analyse(blob: Blob): Promise<Result> {
	const t0 = performance.now(), im = await read(blob), S = m.model.input, O = m.model.outline_input;
	if (Math.min(im.width, im.height) < 100) throw new Error('This image is too small. Use one at least 100 pixels on each side.');
	const sq = resize(resize(centreSquare(im), 336, 336, 'lanczos'), S, S, 'bilinear'), q = quality(sq), one = 3 * S * S;

	const om = new Float32Array(3 * O * O); tensor(resize(im, O, O, 'lanczos'), om);
	const z = (await outline.run({ image: new ort.Tensor('float32', om, [1, 3, O, O]) })).mask_logits.data as Float32Array;
	const region = largestRegion(z, O), line = contour(region, z, O), shape = region.length ? measure(region, line, O, im.width / im.height) : undefined;

	const x = new Float32Array(one); tensor(sq, x);
	const o = await classifier.run({ image: new ort.Tensor('float32', x, [1, 3, S, S]) }), logits = o.logits.data as Float32Array, similar = nearest(o.embedding.data as Float32Array);
	const v = { ...q, area: shape?.area ?? 0, similarity: similar[0].score }, c = checks(v, m.quality), base = { checks: c, outline: line, width: im.width, height: im.height };
	if (c.some((k) => !k.pass)) return { ...base, zone: 'withheld', reason: reasonWithheld(c, v, m.quality), similar: [], ms: performance.now() - t0 };

	// Same image mirrored three ways: a steady model should barely move.
	const f = new Float32Array(3 * one); tensor(sq, f, 0, true, false); tensor(sq, f, one, false, true); tensor(sq, f, 2 * one, true, true);
	const fl = (await classifier.run({ image: new ort.Tensor('float32', f, [3, 3, S, S]) })).logits.data as Float32Array, K = m.classes.length;
	const p = risk(logits, 0, m), all = [p, risk(fl, 0, m), risk(fl, K, m), risk(fl, 2 * K, m)], zone = zoneOf(p, m);
	const order = m.classes.map((k, i) => ({ ...k, i, v: logits[i] })).sort((a, b) => b.v - a.v), topMalignant = order.find((k) => k.malignant)!, focus = zone === 'clear' ? order[0] : topMalignant;
	const cam = o.cam, n = cam.dims[2] as number, heat = (cam.data as Float32Array).slice(focus.i * n * n, (focus.i + 1) * n * n);
	return { ...base, zone, risk: { p, low: Math.min(...all), high: Math.max(...all), top: order[0].code, topMalignant: topMalignant.code }, reason: reasonScored(zone, m, topMalignant.code), shape, heat: { code: focus.code, size: n, values: heat }, similar, ms: performance.now() - t0 };
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
let chain = Promise.resolve();                          // one image at a time
self.onmessage = ({ data }: MessageEvent<ToWorker>) => {
	if (data.type === 'load') chain = chain.then(() => load(data.manifest, data.base)).catch((e) => post({ type: 'failed', message: message(e) }));
	else chain = chain.then(async () => { try { post({ type: 'result', id: data.id, result: await analyse(data.blob) }); } catch (e) { post({ type: 'error', id: data.id, message: message(e) }); } });
};
