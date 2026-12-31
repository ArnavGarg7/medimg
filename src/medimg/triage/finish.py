"""Calibration, export to ONNX, and the final test."""
import hashlib, time
import numpy as np, torch
from ..metrics import auroc, bootstrap_ci
from .common import CLASSES, MALIGNANT, NAMES, PREP, RESULTS, RUNS, SEG_SIZE, SIZE, load_json, malignant_logit, save_json, sigmoid
from .data import Lesions, Outlines
from .train import device, is_malignant, load_best, overlap, predict

def ece(y, p, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1); return float(sum((b == k).mean() * abs(y[b == k].mean() - p[b == k].mean()) for k in np.unique(b)))

def fit_platt(z, y, steps=100):
    """Two-number calibration (scale and shift), fitted by Newton's method."""
    w, X = np.array([1., 0.]), np.c_[z, np.ones_like(z)]
    for _ in range(steps):
        p = sigmoid(X @ w); g = X.T @ (p - y) + 1e-3 * (w - [1, 0]); H = (X * (p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(2)
        d = np.linalg.solve(H, g); d *= min(1, 2 / (np.abs(d).max() + 1e-12)); w = w - d
        if np.abs(d).max() < 1e-9: break
    return float(w[0]), float(w[1])

def zones(y, p, sens=.95, spec=.90):
    """low: at or above it, 95% of cancers are caught. high: 90% of benign lesions score below it. Between them: uncertain."""
    pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
    low = pos[int(np.floor((1 - sens) * len(pos) + 1e-9))]; high = np.nextafter(neg[min(len(neg) - 1, int(np.ceil(spec * len(neg))) - 1)], 1)
    return float(low), float(max(low, high))

def calibrate(a):
    m = load_best("classifier").to(device())      # both development splits: cutoffs set on few cancers move around too much
    o, y7 = (np.concatenate(k) for k in zip(*(predict(m, Lesions(s, limit=a.limit), device(), workers=a.workers) for s in ("cal", "val")))); y, z = is_malignant(y7), malignant_logit(o)
    s, b = fit_platt(z, y); p = sigmoid(s * z + b); low, high = zones(y, p)
    rep = {"fitted_on": "cal and val splits", "images": len(y), "scale": s, "shift": b, "low": low, "high": high, "target_sensitivity": .95, "target_specificity": .90, "ece_before": ece(y, sigmoid(z)), "ece_after_same_data": ece(y, p)}
    save_json(rep, RUNS / "calibration.json"); print(f"Calibrated. Not flagged < {low:.3f} <= uncertain < {high:.3f} <= review first"); return rep

class _Explain(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return self.m.explain(x)

def export(a):
    import onnxruntime as ort
    out = RUNS / "onnx"; out.mkdir(parents=True, exist_ok=True); info = {}
    for name, net, size, outs in (("classifier", _Explain(load_best("classifier")), SIZE, ["logits", "embedding", "cam"]), ("outline", load_best("outline"), SEG_SIZE, ["mask_logits"])):
        path, x = out / f"{name}.onnx", torch.randn(2, 3, size, size); net.eval()
        torch.onnx.export(net, x, str(path), input_names=["image"], output_names=outs, dynamic_axes={k: {0: "batch"} for k in ["image", *outs]}, opset_version=17, dynamo=False)
        with torch.no_grad(): want = net(x)
        got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})
        diff = max(float(np.abs(g - w.numpy()).max()) for g, w in zip(got, want if isinstance(want, tuple) else (want,)))
        if diff > 1e-2: raise SystemExit(f"{name}: exported model differs from the trained one by {diff:.4f}")
        info[name] = {"file": path.name, "mb": round(path.stat().st_size / 1e6, 1), "input": size, "max_difference": diff}; print(f"  {path}  {info[name]['mb']} MB")
    save_json(info, out / "info.json")

def _rate(k, n):
    """Share with a 95% Wilson interval."""
    if n == 0: return {"k": 0, "n": 0, "rate": None, "ci95": None}
    p, z = k / n, 1.96; c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return {"k": int(k), "n": int(n), "rate": float(p), "ci95": [float(max(0, c - h)), float(min(1, c + h))]}

def test(a):
    """Score the official test images. Every run is logged and published, so the count of looks stays honest."""
    log_path = RESULTS / "test_log.json"; log = load_json(log_path) if log_path.exists() else []
    model = RUNS / "classifier" / "best.pt"; m = load_best("classifier"); digest = hashlib.sha256(model.read_bytes()).hexdigest()[:16]
    if not (RUNS / "calibration.json").exists(): raise SystemExit("Calibrate first: python -m medimg.triage calibrate")
    if log and not a.again: raise SystemExit(f"The test set has already been used {len(log)} time(s). Results are in {RESULTS}. Use --again only if you must; it is recorded.")
    cal, ds = load_json(RUNS / "calibration.json"), Lesions("test", limit=a.limit); o, y7 = predict(m.to(device()), ds, device(), workers=a.workers)
    y, p = is_malignant(y7), sigmoid(cal["scale"] * malignant_logit(o) + cal["shift"]); low, high = p >= cal["low"], p >= cal["high"]; pos, neg = y == 1, y == 0
    dice, j = overlap(*predict(load_best("outline").to(device()), Outlines("test", limit=a.limit), device(), workers=a.workers))
    rep = {"test_set": "ISIC 2018 Task 3 official test images", "images": len(y), "malignant": int(pos.sum()), "model_sha256": digest, "calibration": cal,
           "malignant_auroc": auroc(y, p), "malignant_auroc_ci95": bootstrap_ci(auroc, y, p), "melanoma_vs_rest_auroc": auroc(y7 == 0, o[:, 0] - np.delete(o, 0, 1).max(1)), "ece": ece(y, p),
           "brier": float(((p - y) ** 2).mean()), "balanced_accuracy_7_class": float(np.mean([(o.argmax(1)[y7 == c] == c).mean() for c in np.unique(y7)])),
           "caught_or_uncertain_sensitivity": _rate((low & pos).sum(), pos.sum()), "review_first_sensitivity": _rate((high & pos).sum(), pos.sum()),
           "benign_not_flagged": _rate((~low & neg).sum(), neg.sum()), "benign_review_first": _rate((high & neg).sum(), neg.sum()), "uncertain": _rate((low & ~high).sum(), len(y)),
           "by_diagnosis": {c: {"name": NAMES[c], "malignant": c in MALIGNANT, "images": int((y7 == i).sum()), "review_first": int((high & (y7 == i)).sum()), "uncertain": int((low & ~high & (y7 == i)).sum()), "not_flagged": int((~low & (y7 == i)).sum())} for i, c in enumerate(CLASSES)},
           "outline": {"test_set": "held-out ISIC 2018 Task 1 training images", "images": len(dice), "dice": float(dice.mean()), "iou": float(j.mean())}, "splits": load_json(PREP / "report.json")["splits"]}
    save_json(rep, RESULTS / "test.json"); save_json(log + [{"time": time.strftime("%Y-%m-%d %H:%M"), "model_sha256": digest, "auroc": rep["malignant_auroc"]}], log_path)
    ds.df.assign(score=p.round(5)).drop(columns=["path", "lesion_id", "group"]).to_csv(RUNS / "test_scores.csv", index=False)
    r = rep["caught_or_uncertain_sensitivity"]; b = rep["benign_not_flagged"]
    print(f"\nFinal test on {len(y):,} new images\n  AUROC (malignant)       {rep['malignant_auroc']:.3f}  (95% CI {rep['malignant_auroc_ci95'][0]:.3f}-{rep['malignant_auroc_ci95'][1]:.3f})"
          f"\n  Cancers not dismissed   {r['k']}/{r['n']} ({100 * r['rate']:.1f}%)\n  Benign not flagged      {b['k']}/{b['n']} ({100 * b['rate']:.1f}%)\n  Outline Dice            {rep['outline']['dice']:.3f}\nSaved to {RESULTS / 'test.json'}")
