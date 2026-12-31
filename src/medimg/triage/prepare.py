"""Resize images, find near-duplicates and make splits.

train / val / cal : official training images (HAM10000), grouped by lesion and near-duplicates
test              : the official ISIC 2018 Task 3 test images; training images that nearly match one are dropped
"""
import csv, io, threading, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from .common import CLASSES, MALIGNANT, PREP, RAW, SEG_SIZE, STORE_H, STORE_W, save_json

HAMMING, MAD = 12, 0.02

def read_csv_in_zip(path):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
        return pd.read_csv(io.BytesIO(z.read(name)))

def signature(im):
    """32 x 32 grey thumbnail and its 256-bit average hash."""
    t = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), np.float32) / 255
    a = t.reshape(16, 2, 16, 2).mean((1, 3)); return t, (a > a.mean()).ravel()

def extract(zip_path, out):
    """Resize every image in the zip (never unpacks the originals). Returns {image_id: signature}."""
    out.mkdir(parents=True, exist_ok=True); local = threading.local()
    with zipfile.ZipFile(zip_path) as z: names = sorted(n for n in z.namelist() if n.lower().endswith(".jpg") and "__MACOSX" not in n)
    def one(n):
        iid, p = Path(n).stem, out / f"{Path(n).stem}.jpg"
        if not p.exists():
            if not hasattr(local, "z"): local.z = zipfile.ZipFile(zip_path)
            im = Image.open(io.BytesIO(local.z.read(n))).convert("RGB").resize((STORE_W, STORE_H), Image.LANCZOS)
            tmp = p.with_suffix(".tmp"); im.save(tmp, "JPEG", quality=95, subsampling=0); tmp.replace(p)
        return iid, signature(Image.open(p))
    sig = {}
    with ThreadPoolExecutor() as ex:
        for i, (iid, s) in enumerate(ex.map(one, names), 1):
            sig[iid] = s
            if i % 200 == 0 or i == len(names): print(f"\r  {zip_path.name}: {i:,} / {len(names):,}", end="", flush=True)
    print(); return sig

def near_pairs(ids_a, sig_a, ids_b=None, sig_b=None):
    """Pairs within the hash and pixel limits, inside one set or between two."""
    same = ids_b is None
    if same: ids_b, sig_b = ids_a, sig_a
    B = np.packbits(np.stack([sig_b[i][1] for i in ids_b]), 1); bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint16)
    out = []
    for k, i in enumerate(ids_a):
        s = k + 1 if same else 0
        if s >= len(ids_b): break
        d = bits[B[s:] ^ np.packbits(sig_a[i][1])].sum(1)
        out += [(i, ids_b[s + j]) for j in np.where(d <= HAMMING)[0] if np.abs(sig_a[i][0] - sig_b[ids_b[s + j]][0]).mean() < MAD]
    return out

def group_ids(ids, links):
    parent = {i: i for i in ids}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for a, b in links: parent[find(a)] = find(b)
    return [find(i) for i in ids]

def split_groups(df, seed=42):
    """80 / 10 / 10 split by group, balanced on the 7 diagnoses."""
    from sklearn.model_selection import StratifiedGroupKFold
    fold = np.empty(len(df), int)
    for k, (_, idx) in enumerate(StratifiedGroupKFold(10, shuffle=True, random_state=seed).split(df, df.dx, df.group)): fold[idx] = k
    return np.where(fold == 0, "cal", np.where(fold == 1, "val", "train"))

def run():
    print("Preparing classification images")
    tr_sig = extract(RAW / "ISIC2018_Task3_Training_Input.zip", PREP / "train_images")
    te_sig = extract(RAW / "ISIC2018_Task3_Test_Input.zip", PREP / "test_images")
    def labels(name, sig):
        d = read_csv_in_zip(RAW / name); d = d[d.image.isin(sig)].reset_index(drop=True)
        assert (d[CLASSES].sum(1) == 1).all(), f"{name}: every image needs exactly one diagnosis"
        return pd.DataFrame({"image_id": d.image, "dx": d[CLASSES].to_numpy().argmax(1)}).assign(dx=lambda x: x.dx.map(lambda i: CLASSES[i]))
    tr, te = labels("ISIC2018_Task3_Training_GroundTruth.zip", tr_sig), labels("ISIC2018_Task3_Test_GroundTruth.zip", te_sig)
    lesion = pd.read_csv(RAW / "ISIC2018_Task3_Training_LesionGroupings.csv").set_index("image").lesion_id
    tr["lesion_id"] = tr.image_id.map(lesion); assert tr.lesion_id.notna().all(), "lesion ID missing for some images"
    print("Looking for near-duplicates")
    leak = {a for a, _ in near_pairs(tr.image_id.tolist(), tr_sig, te.image_id.tolist(), te_sig)}
    lesions_dropped = set(tr[tr.image_id.isin(leak)].lesion_id); n0 = len(tr)
    tr = tr[~tr.lesion_id.isin(lesions_dropped)].reset_index(drop=True)      # drop the whole lesion, not just the matching photo
    dup = near_pairs(tr.image_id.tolist(), tr_sig); first = tr.groupby("lesion_id").image_id.first()
    tr["group"] = group_ids(tr.image_id.tolist(), dup + list(zip(tr.image_id, tr.lesion_id.map(first))))
    tr["split"] = split_groups(tr)
    assert tr.groupby("group").split.nunique().max() == 1 and tr.groupby("lesion_id").split.nunique().max() == 1, "LEAK between splits"
    te["lesion_id"] = te["group"] = ""; te["split"] = "test"
    df = pd.concat([tr, te], ignore_index=True); df["malignant"] = df.dx.isin(MALIGNANT).astype(int)
    df["path"] = np.where(df.split == "test", "test_images/", "train_images/") + df.image_id + ".jpg"
    df.to_csv(PREP / "classification.csv", index=False)
    rep = {"splits": {k: {"images": len(v), "lesions": int(v.lesion_id.nunique()) if k != "test" else None, "malignant": int(v.malignant.sum()), "by_diagnosis": {c: int((v.dx == c).sum()) for c in CLASSES}}
                      for k, v in df.groupby("split")}, "near_duplicate_links": len(dup), "train_images_dropped_for_matching_test": n0 - len(tr), "seed": 42}
    print("Preparing outline images"); rep["outline"] = prepare_masks()
    save_json(rep, PREP / "report.json")
    for k, v in rep["splits"].items(): print(f"  {k:5} {v['images']:6,} images, {v['malignant']:5,} malignant")
    print(f"  {rep['train_images_dropped_for_matching_test']} training images dropped because they nearly match a test image")

def prepare_masks():
    src, out = RAW / "task1_images", PREP / "outline"; out.mkdir(parents=True, exist_ok=True); rows, sig = [], {}
    with zipfile.ZipFile(RAW / "ISIC2018_Task1_Training_GroundTruth.zip") as z:
        for n in sorted(z.namelist()):
            if not n.endswith("_segmentation.png") or "__MACOSX" in n: continue
            iid = Path(n).name.replace("_segmentation.png", ""); p = src / f"{iid}.jpg"
            if not p.exists(): continue
            a, b = out / f"{iid}.jpg", out / f"{iid}_mask.png"
            if not (a.exists() and b.exists()):
                Image.open(p).convert("RGB").resize((SEG_SIZE, SEG_SIZE), Image.LANCZOS).save(a, "JPEG", quality=95, subsampling=0)
                Image.open(io.BytesIO(z.read(n))).convert("L").resize((SEG_SIZE, SEG_SIZE), Image.BILINEAR).point(lambda v: 255 * (v > 127)).save(b)
            rows.append(iid); sig[iid] = signature(Image.open(a))
            if len(rows) % 200 == 0: print(f"\r  {len(rows):,}", end="", flush=True)
    g = np.array(group_ids(rows, near_pairs(rows, sig))); u = np.unique(g); np.random.default_rng(42).shuffle(u)
    n = len(u); where = {x: "test" if k < n * .15 else "val" if k < n * .25 else "train" for k, x in enumerate(u)}
    d = pd.DataFrame({"image_id": rows, "split": [where[x] for x in g]}); d.to_csv(PREP / "outline.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"\r  {len(rows):,} ready"); return {k: int(v) for k, v in d.split.value_counts().items()}
