"""Package everything the web app shows into web/static/app: models, reference cases, failures, stress tests, groups.

Uses the final test images if the final test has been run, otherwise the development images (val + cal), and says which."""
import hashlib, io, shutil, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFilter
from .common import CLASSES, DATA, MALIGNANT, NAMES, PREP, RESULTS, RUNS, SEG_SIZE, SIZE, STORE_H, STORE_W, load_json, malignant_logit, save_json, sigmoid
from .data import centre_square, to_tensor
from .finish import _rate
from .train import device, load_best

OUT = Path("web/static/app")

# ---- image quality: web/src/lib/engine/quality.ts must compute exactly the same numbers
def quality(im):
    """brightness and focus of the centre square, from 0-255 RGB."""
    g = np.asarray(im, np.float64) @ [.299, .587, .114] / 255
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]).mean()
    return float(g.mean()), float(lap / (g.std() + .02))

def small_onnx(src, dst):
    """Store weights as 16-bit numbers and expand them on load: half the download, same 32-bit maths."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(str(src)); keep, casts = [], []
    for t in m.graph.initializer:
        a = numpy_helper.to_array(t)
        if t.data_type == TensorProto.FLOAT and a.size > 64 and np.abs(a).max() < 6e4:
            keep.append(numpy_helper.from_array(a.astype(np.float16), t.name + "_f16")); casts.append(helper.make_node("Cast", [t.name + "_f16"], [t.name], to=TensorProto.FLOAT))
        else: keep.append(t)
    nodes = list(m.graph.node); del m.graph.initializer[:]; del m.graph.node[:]; m.graph.initializer.extend(keep); m.graph.node.extend(casts + nodes)
    onnx.checker.check_model(m); onnx.save(m, str(dst))

@torch.no_grad()
def explain(net, ims, dev, bs=32):
    """Class logits, embeddings and class maps for a list or generator of centre squares."""
    L, E, C, batch = [], [], [], []
    def flush():
        with torch.autocast(dev.type, enabled=dev.type == "cuda"): o = net.explain(torch.stack(batch).to(dev))
        for a, b in zip((L, E, C), o): a.append(b.float().cpu().numpy())
        batch.clear()
    for im in ims:
        batch.append(to_tensor(im))
        if len(batch) == bs: flush()
    if batch: flush()
    return tuple(np.concatenate(a) for a in (L, E, C))

def _jpg(im, path, side):
    path.parent.mkdir(parents=True, exist_ok=True); w, h = im.size; k = side / max(w, h); im.resize((round(w * k), round(h * k)), Image.LANCZOS).save(path, "JPEG", quality=86)

def _overlay(im, cam):
    """Ochre heatmap over a dimmed image, same look as the app."""
    c = np.maximum(cam, 0); c = c / (c.max() + 1e-9); a = np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize(im.size, Image.BICUBIC), np.float32)[..., None] / 255 * .75
    return Image.fromarray((np.asarray(im, np.float32) * (1 - a) + np.array([214, 116, 38], np.float32) * a).astype(np.uint8))

def _noise(im, s):
    a = np.asarray(im, np.float32); return Image.fromarray(np.clip(a + np.random.default_rng(0).normal(0, s * 255, a.shape), 0, 255).astype(np.uint8))
def _jpeg(im, q):
    if q >= 100: return im
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); return Image.open(b).convert("RGB")
STRESS = {"blur": ("Blur", "px", [0, 1, 2, 4, 7], lambda im, v: im.filter(ImageFilter.GaussianBlur(v)) if v else im),
          "darkness": ("Darkness", "% light", [100, 70, 45, 25, 10], lambda im, v: im.point(lambda p: int(p * v / 100))),
          "noise": ("Noise", "%", [0, 4, 8, 14, 22], lambda im, v: _noise(im, v / 100) if v else im),
          "compression": ("Compression", "quality", [100, 60, 30, 15, 6], _jpeg)}

def run(a):
    tab = pd.read_csv(PREP / "classification.csv", keep_default_na=False); cal = load_json(RUNS / "calibration.json"); dev = device(); net = load_best("classifier").to(dev)
    digest = hashlib.sha256((RUNS / "classifier" / "best.pt").read_bytes()).hexdigest()[:16]
    tested = load_json(RESULTS / "test.json") if (RESULTS / "test.json").exists() else None
    if tested and tested["model_sha256"] != digest: print("  The saved test result belongs to a different model, so it is left out."); tested = None
    if OUT.exists(): shutil.rmtree(OUT)
    OUT.mkdir(parents=True); full = lambda r: Image.open(PREP / r.path).convert("RGB"); score = lambda L: sigmoid(cal["scale"] * malignant_logit(L) + cal["shift"])
    pick = lambda d, n: d.sample(min(n, len(d)), random_state=0)

    print("  models"); files = {}
    for n in ("classifier", "outline"):
        small_onnx(RUNS / "onnx" / f"{n}.onnx", OUT / f"{n}.onnx"); b = (OUT / f"{n}.onnx").read_bytes(); files[n] = {"file": f"{n}.onnx", "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}

    print("  similar cases"); tr = tab[tab.split == "train"].drop_duplicates("group"); per = min(a.limit or 220, 220)
    ref = pd.concat([pick(tr[tr.dx == c], per) for c in CLASSES]).reset_index(drop=True); _, E, _ = explain(net, (centre_square(full(r)) for r in ref.itertuples()), dev)
    scale = 127 / np.abs(E).max(); (OUT / "reference.bin").write_bytes(np.round(E * scale).astype(np.int8).tobytes()); R = np.round(E * scale).astype(np.float32) / scale
    for r in ref.itertuples(): _jpg(full(r), OUT / "cases" / f"{r.image_id}.jpg", 224)

    print("  development images"); d = tab[tab.split.isin(["val", "cal"])]; d = pick(d, a.limit) if a.limit else d; d = d.reset_index(drop=True)
    sq = [centre_square(full(r)) for r in d.itertuples()]; L, Ed, Cd = explain(net, sq, dev); d["p"] = score(L); q = np.array([quality(s) for s in sq]); d["bright"], d["focus"], d["near"] = q[:, 0], q[:, 1], (Ed @ R.T).max(1)
    fit = d[d.split == "cal"]; lim = {"brightness_min": float(fit.bright.quantile(.005)), "brightness_max": float(fit.bright.quantile(.995)), "focus_min": float(fit.focus.quantile(.005)), "grain_max": float(fit.focus.quantile(.995)), "similarity_min": float(fit.near.quantile(.005)), "area_min": .003, "area_max": .98}
    ok = lambda b, f, s: (b >= lim["brightness_min"]) & (b <= lim["brightness_max"]) & (f >= lim["focus_min"]) & (f <= lim["grain_max"]) & (s >= lim["similarity_min"])
    val = d[d.split == "val"]; held = _rate(int((~ok(val.bright, val.focus, val.near)).sum()), len(val)); val = None

    src, ev, ims, cams = "development", d, sq, Cd
    if tested:
        s = pd.read_csv(RUNS / "test_scores.csv", keep_default_na=False); ev = tab[tab.split == "test"].merge(s[["image_id"]], on="image_id").reset_index(drop=True)
        ims = [centre_square(full(r)) for r in ev.itertuples()]; Lt, Et, cams = explain(net, ims, dev); ev["p"] = score(Lt); qt = np.array([quality(s) for s in ims]); ev["bright"], ev["focus"], ev["near"] = qt[:, 0], qt[:, 1], (Et @ R.T).max(1); src = "test"
    lo, hi = cal["low"], cal["high"]; zone = lambda p: "review" if p >= hi else "uncertain" if p >= lo else "clear"

    print("  failure gallery"); fails = []
    for i in ev[(ev.malignant == 1) & (ev.p < lo)].sort_values("p").index[:12]:
        r = ev.loc[i]; _jpg(ims[i], OUT / "failures" / f"{r.image_id}.jpg", 288); _jpg(_overlay(ims[i], cams[i][CLASSES.index(r.dx)]), OUT / "failures" / f"{r.image_id}_map.jpg", 288); fails.append({"id": r.image_id, "dx": r.dx, "p": float(r.p)})
    samples, lines = [], load_best("outline").to(dev)
    def spread(im, p):
        s = centre_square(im); v = [p, *score(explain(net, [s.transpose(Image.FLIP_LEFT_RIGHT), s.transpose(Image.FLIP_TOP_BOTTOM), s.transpose(Image.ROTATE_180)], dev)[0])]
        return {"p": p, "low": float(min(v)), "high": float(max(v))}
    fine = ok(ev.bright, ev.focus, ev.near)                  # a sample case must pass the app's own quality check
    def sample(label, m, order):
        x = ev[m & fine & ~ev.image_id.isin([s["id"] for s in samples])].sort_values("p", ascending=order)
        if len(x): r = x.iloc[len(x) // 4 if not order else 0] if label != "Harmless mole" else x.iloc[len(x) // 2]; shutil.copyfile(PREP / r.path, _mk(OUT / "samples" / f"{r.image_id}.jpg")); samples.append({"id": r.image_id, "dx": r.dx, "label": label, "risk": spread(full(r), float(r.p)), "zone": zone(r.p), "width": STORE_W, "height": STORE_H, "outline": _outline(full(r), lines, dev)})
    mel = ev.dx == "MEL"; sample("Melanoma the model catches", mel & (ev.p >= hi), False); sample("Melanoma it misses", mel & (ev.p < lo), True); sample("Basal cell carcinoma", ev.dx == "BCC", False); sample("Harmless mole", (ev.dx == "NV") & (ev.p < lo), True)

    print("  stress tests"); v = d[d.split == "val"]; mal = v[v.malignant == 1]; ben = pick(v[v.malignant == 0], max(len(mal), 1)); sub = pd.concat([mal, ben]); y = sub.malignant.to_numpy() == 1; store = [full(r) for r in sub.itertuples()]
    caught = [k for k in range(len(sub)) if sub.p.iloc[k] >= hi and y[k]] or [0]; show = caught[len(caught) // 2]; stress = []
    for key, (name, unit, levels, fn) in STRESS.items():
        rows = []
        for n, lv in enumerate(levels):
            z = [centre_square(fn(im, lv)) for im in store]; Lz, Ez, _ = explain(net, z, dev); p = score(Lz); qz = np.array([quality(s) for s in z]); good = ok(qz[:, 0], qz[:, 1], (Ez @ R.T).max(1)); _jpg(z[show], OUT / "stress" / f"{key}_{n}.jpg", 220)
            rows.append({"level": lv, "example": float(p[show]) if good[show] else None, "caught": int((good & (p >= lo) & y).sum()), "withheld": int((~good & y).sum()), "dismissed": int((good & (p < lo) & y).sum()), "cancers": int(y.sum())})
        stress.append({"key": key, "name": name, "unit": unit, "rows": rows})

    groups, meta = [], DATA / "ham10000_raw" / "HAM10000_metadata.csv"
    if meta.exists():
        m = d.merge(pd.read_csv(meta)[["image_id", "age", "sex", "localization"]], on="image_id", how="left"); age = pd.to_numeric(m.age, errors="coerce")
        site = {"face": "Head and neck", "scalp": "Head and neck", "neck": "Head and neck", "ear": "Head and neck", "back": "Trunk", "chest": "Trunk", "abdomen": "Trunk", "trunk": "Trunk", "lower extremity": "Limbs", "upper extremity": "Limbs", "hand": "Hands and feet", "foot": "Hands and feet", "acral": "Hands and feet"}
        for title, s in (("Age", pd.cut(age, [-1, 39, 59, 200], labels=["Under 40", "40 to 59", "60 and over"])), ("Sex", m.sex.map({"male": "Male", "female": "Female"})), ("Body site", m.localization.map(site))):
            rows = [{"name": str(g), "caught": _rate(int((x.p >= lo).sum()), len(x)), "cleared": _rate(int((b.p < lo).sum()), len(b))} for g, k in m.groupby(s, observed=True) for x, b in [(k[k.malignant == 1], k[k.malignant == 0])] if len(x) >= 5]
            if rows: groups.append({"title": title, "rows": rows})

    save_json({"created": time.strftime("%Y-%m-%d"), "model": {"arch": net.arch, "sha256": digest, "input": SIZE, "outline_input": SEG_SIZE, "embedding": E.shape[1]}, "classes": [{"code": c, "name": NAMES[c], "malignant": c in MALIGNANT} for c in CLASSES],
               "calibration": {k: cal[k] for k in ("scale", "shift", "low", "high")}, "quality": lim, "withheld": held, "files": files, "reference": {"scale": float(scale), "cases": [{"id": r.image_id, "dx": r.dx} for r in ref.itertuples()]},
               "evaluation": {"source": src, "malignant": sorted(ev.p[ev.malignant == 1].round(4).tolist()), "benign": sorted(ev.p[ev.malignant == 0].round(4).tolist())}, "failures": {"total": int(((ev.malignant == 1) & (ev.p < lo)).sum()), "of": int(ev.malignant.sum()), "cases": fails},
               "samples": samples, "stress": stress, "groups": groups, "test": tested, "splits": load_json(PREP / "report.json")}, OUT / "manifest.json")
    if not a.limit: save_json({"withheld": held, "stress": stress, "groups": groups}, RESULTS / "development.json")
    print(f"  {OUT}: {sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.0f} MB. {'Final test results included.' if tested else 'Final test not run yet: the app will say so.'}")

def _outline(im, net, dev):
    """Largest lesion outline as points in 0-1 image coordinates."""
    from contourpy import contour_generator
    with torch.no_grad(): z = net(to_tensor(im.resize((SEG_SIZE,) * 2, Image.LANCZOS))[None].to(dev)).float().cpu().numpy()[0, 0]
    lines = contour_generator(z=np.pad(np.clip(z, -6, 6), 1, constant_values=-.05)).lines(0)
    if not lines: return []
    area = lambda c: abs(np.dot(c[:-1, 0], c[1:, 1]) - np.dot(c[1:, 0], c[:-1, 1])); c = max(lines, key=area)[::3]
    return np.clip((c - .5) / SEG_SIZE, 0, 1).round(4).tolist()

def _mk(p): p.parent.mkdir(parents=True, exist_ok=True); return p
