"""The triage pipeline end to end on small fake files: download with dropped connections, splits, training, resume, export, final test."""
import csv, http.server, io, json, os, subprocess, sys, threading, zipfile
from pathlib import Path
import numpy as np, pandas as pd, pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
C = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]

def jpg(rng, c):
    a = rng.integers(60, 200, (6, 8, 3)).astype(np.uint8); im = Image.fromarray(a).resize((600, 450), Image.BICUBIC); d = np.asarray(im).copy()
    d[150:300, 200:400] = (30 * c + 20, 200 - 25 * c, 90); b = io.BytesIO(); Image.fromarray(d).save(b, "JPEG"); return b.getvalue()

def gt(rows):
    s = io.StringIO(); w = csv.writer(s); w.writerow(["image", *C]); [w.writerow([i, *[float(k == c) for k in range(7)]]) for i, c in rows]; return s.getvalue()

@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Fake ISIC files served over HTTP. The server cuts the first request for each big file halfway."""
    d = tmp_path_factory.mktemp("triage"); www = d / "www"; www.mkdir(); rng = np.random.default_rng(0)
    train = [(f"ISIC_{i:07d}", (i // 2) % 7) for i in range(280)]; test = [(f"ISIC_9{i:06d}", i % 7) for i in range(42)]; blobs = {i: jpg(rng, c) for i, c in train + test}
    blobs[train[4][0]] = blobs[test[3][0]]                                  # planted: a training image equal to a test image
    blobs[train[21][0]] = blobs[train[60][0]]                               # planted: one photo under two lesion IDs
    def z(name, items):
        with zipfile.ZipFile(www / name, "w") as f: [f.writestr(k, v) for k, v in items]
    z("ISIC2018_Task3_Training_Input.zip", [(f"ISIC2018_Task3_Training_Input/{i}.jpg", blobs[i]) for i, _ in train] + [("ISIC2018_Task3_Training_Input/LICENSE.txt", "x")])
    z("ISIC2018_Task3_Test_Input.zip", [(f"ISIC2018_Task3_Test_Input/{i}.jpg", blobs[i]) for i, _ in test])
    z("ISIC2018_Task3_Training_GroundTruth.zip", [("a/ISIC2018_Task3_Training_GroundTruth.csv", gt(train))]); z("ISIC2018_Task3_Test_GroundTruth.zip", [("a/ISIC2018_Task3_Test_GroundTruth.csv", gt(test))])
    (www / "ISIC2018_Task3_Training_LesionGroupings.csv").write_text("image,lesion_id,diagnosis_confirm_type\n" + "".join(f"{i},HAM_{k // 2:07d},histopathology\n" for k, (i, _) in enumerate(train)))
    masks = []
    for k in range(60):
        m = np.zeros((450, 600), np.uint8); m[150:300, 200:400] = 255; b = io.BytesIO(); Image.fromarray(m).save(b, "PNG"); masks.append((f"gt/ISIC_5{k:06d}_segmentation.png", b.getvalue())); (www / f"ISIC_5{k:06d}_thumbnail.jpg").write_bytes(jpg(rng, k % 7))
    z("ISIC2018_Task1_Training_GroundTruth.zip", masks); cut = set()
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_HEAD(self): self.send_response(200); self.send_header("Content-Length", str((www / self.path.strip("/")).stat().st_size)); self.end_headers()
        def do_GET(self):
            b = (www / self.path.strip("/")).read_bytes(); n = len(b); r = self.headers.get("Range"); s = int(r[6:-1]) if r else 0
            self.send_response(206 if r else 200); self.send_header("Content-Length", str(n - s)); self.end_headers(); body = b[s:]
            if "Input" in self.path and self.path not in cut: cut.add(self.path); body = body[:len(body) // 2]; self.close_connection = True
            self.wfile.write(body)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield d, f"http://127.0.0.1:{srv.server_port}/"; srv.shutdown()

def run(d, url, *args, ok=True):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "MEDIMG_DATA": str(d / "data"), "MEDIMG_RUNS": str(d / "runs"), "MEDIMG_RESULTS": str(d / "results"), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1", "PYTHONIOENCODING": "utf-8"}
    code = f"import sys; from medimg.triage import download as D, __main__ as M; D.BASE = {url!r}; D.THUMB = {url!r} + '{{}}_thumbnail.jpg'; M.main(sys.argv[1:])"
    r = subprocess.run([sys.executable, "-c", code, *args], env=env, capture_output=True, text=True, encoding="utf-8", cwd=d)
    assert (r.returncode == 0) == ok, r.stdout[-2000:] + r.stderr[-3000:]; return r.stdout + r.stderr

FAST = ["--allow-cpu", "--no-pretrained", "--limit", "24", "--workers", "0", "--batch", "8", "--arch", "resnet18", "--outline-epochs", "1"]

def test_pipeline(world):
    d, url = world; run(d, url, "download"); assert not list((d / "data/raw").glob("*.part")); assert "have" in run(d, url, "download")
    run(d, url, "prepare"); t = pd.read_csv(d / "data/prepared/classification.csv")
    assert set(t.split) == {"train", "val", "cal", "test"} and (t.split == "test").sum() == 42
    k = t[t.split != "test"]; assert k.groupby("lesion_id").split.nunique().max() == 1 and k.groupby("group").split.nunique().max() == 1
    assert not {"ISIC_0000004", "ISIC_0000005"} & set(k.image_id)                                  # matches a test image: whole lesion gone
    s = dict(zip(k.image_id, k.split)); assert s["ISIC_0000021"] == s["ISIC_0000060"] == s["ISIC_0000020"] == s["ISIC_0000061"]
    assert set(t[t.malignant == 1].dx) == {"MEL", "BCC", "AKIEC"}
    out = run(d, url, "train", "--epochs", "1", *FAST); assert "epoch  1/1" in out
    assert "other settings" in run(d, url, "train", "--epochs", "2", *FAST, ok=False)
    out = run(d, url, "all", "--epochs", "1", *FAST); assert "Continuing after epoch 1" in out and "Finished" in out
    info = json.loads((d / "runs/triage/onnx/info.json").read_text()); assert info["classifier"]["max_difference"] < 1e-2 and info["outline"]["mb"] < 20
    run(d, url, "web", *FAST); app = d / "web/static/app"; m = json.loads((app / "manifest.json").read_text())
    assert m["test"] is None and m["evaluation"]["source"] == "development" and all((app / f["file"]).stat().st_size == f["bytes"] for f in m["files"].values())
    assert (app / "reference.bin").stat().st_size == len(m["reference"]["cases"]) * m["model"]["embedding"] and sum(f["bytes"] for f in m["files"].values()) < 30e6
    assert all(r["caught"] + r["withheld"] + r["dismissed"] == r["cancers"] for s in m["stress"] for r in s["rows"])
    run(d, url, "test", *FAST); r = json.loads((d / "results/triage/test.json").read_text())
    assert r["images"] == 24 and sum(v["images"] for v in r["by_diagnosis"].values()) == 24
    assert all(v["review_first"] + v["uncertain"] + v["not_flagged"] == v["images"] for v in r["by_diagnosis"].values())
    run(d, url, "web", *FAST); assert json.loads((app / "manifest.json").read_text())["test"]["images"] == 24
    assert "already been used" in run(d, url, "test", *FAST, ok=False); run(d, url, "test", "--again", *FAST)
    assert len(json.loads((d / "results/triage/test_log.json").read_text())) == 2

def test_calibration_and_zones():
    from medimg.triage.finish import fit_platt, zones
    from medimg.triage.common import sigmoid
    r = np.random.default_rng(1); z = r.normal(0, 2, 40000); y = (r.random(40000) < sigmoid(.5 * z - 1)).astype(int); s, b = fit_platt(z, y)
    assert abs(s - .5) < .03 and abs(b + 1) < .05
    p = sigmoid(s * z + b); low, high = zones(y, p); assert (p[y == 1] >= low).mean() >= .95 and (p[y == 0] < high).mean() >= .90 and low <= high

def test_heatmap_is_exact_and_consistent():
    import torch
    from medimg.triage.models import LesionNet, OutlineNet
    m = LesionNet("resnet18", False).eval(); x = torch.randn(2, 3, 288, 288)      # an untrained EfficientNet outputs almost zero
    with torch.no_grad(): lo, e, cam = m.explain(x); plain = m(x)
    assert torch.allclose(lo, plain, atol=1e-5) and torch.allclose(cam.mean((2, 3)) + m.fc.bias, lo, atol=1e-4) and torch.allclose(e.norm(dim=1), torch.ones(2), atol=1e-5)
    n = OutlineNet(False).eval(); assert n(torch.randn(1, 3, 256, 256)).shape == (1, 1, 256, 256) and sum(p.numel() for p in n.parameters()) < 5e6
