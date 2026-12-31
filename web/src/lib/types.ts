export type Zone = 'review' | 'uncertain' | 'clear' | 'withheld';
export type Rate = { k: number; n: number; rate: number | null; ci95: [number, number] | null };
export type Point = [number, number];

export interface Manifest {
	created: string;
	model: { arch: string; sha256: string; input: number; outline_input: number; embedding: number };
	classes: { code: string; name: string; malignant: boolean }[];
	calibration: { scale: number; shift: number; low: number; high: number };
	quality: { brightness_min: number; brightness_max: number; focus_min: number; grain_max: number; similarity_min: number; area_min: number; area_max: number };
	withheld: Rate;
	files: Record<'classifier' | 'outline', { file: string; bytes: number; sha256: string }>;
	reference: { scale: number; cases: { id: string; dx: string }[] };
	evaluation: { source: 'test' | 'development'; malignant: number[]; benign: number[] };
	failures: { total: number; of: number; cases: { id: string; dx: string; p: number }[] };
	samples: { id: string; dx: string; label: string; risk: { p: number; low: number; high: number }; zone: Zone; width: number; height: number; outline: Point[] }[];
	stress: { key: string; name: string; unit: string; rows: { level: number; example: number | null; caught: number; withheld: number; dismissed: number; cancers: number }[] }[];
	groups: { title: string; rows: { name: string; caught: Rate; cleared: Rate }[] }[];
	test: null | {
		images: number; malignant: number; malignant_auroc: number; malignant_auroc_ci95: [number, number]; melanoma_vs_rest_auroc: number; ece: number;
		caught_or_uncertain_sensitivity: Rate; review_first_sensitivity: Rate; benign_not_flagged: Rate; benign_review_first: Rate; uncertain: Rate;
		by_diagnosis: Record<string, { name: string; malignant: boolean; images: number; review_first: number; uncertain: number; not_flagged: number }>;
		outline: { images: number; dice: number; iou: number };
	};
	splits: { splits: Record<string, { images: number; lesions: number | null; malignant: number; by_diagnosis: Record<string, number> }>; outline: Record<string, number> };
}

export interface Check { key: 'focus' | 'grain' | 'brightness' | 'lesion' | 'dermoscopy'; label: string; pass: boolean; value: string; limit: string }

export interface Result {
	zone: Zone;
	/** Absent when the image can't be assessed. */
	risk?: { p: number; low: number; high: number; top: string; topMalignant: string };
	checks: Check[];
	reason: string;
	outline: Point[];
	shape?: { area: number; asymmetry: number; border: number };
	heat?: { code: string; size: number; values: Float32Array };
	similar: { id: string; dx: string; score: number }[];
	width: number;
	height: number;
	ms: number;
}

export type ToWorker = { type: 'load'; manifest: Manifest; base: string } | { type: 'analyse'; id: number; blob: Blob };
export type FromWorker = { type: 'progress'; loaded: number; total: number } | { type: 'ready'; threads: number } | { type: 'failed'; message: string } | { type: 'result'; id: number; result: Result } | { type: 'error'; id: number; message: string };
