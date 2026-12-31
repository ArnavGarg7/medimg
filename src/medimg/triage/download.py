"""Download the official ISIC 2018 files. Safe to stop and rerun: it continues where it left off."""
import shutil, time, urllib.error, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .common import DATA, RAW

BASE = "https://isic-archive.s3.amazonaws.com/challenges/2018/"
FILES = ["ISIC2018_Task3_Training_GroundTruth.zip", "ISIC2018_Task3_Training_LesionGroupings.csv", "ISIC2018_Task3_Test_GroundTruth.zip",
         "ISIC2018_Task1_Training_GroundTruth.zip", "ISIC2018_Task3_Test_Input.zip", "ISIC2018_Task3_Training_Input.zip"]
THUMB = "https://isic-archive.s3.us-east-1.amazonaws.com/thumbnails/{}_thumbnail.jpg"
OLD = DATA / "ham10000_raw"                  # files from the first version are reused when present

def _open(url, headers=None, method="GET"):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "medimg", **(headers or {})}, method=method), timeout=60)

def fetch(url, dest, tries=8):
    """Resumable download. A finished file has its final name; an unfinished one ends in .part."""
    dest = Path(dest)
    if dest.exists(): print(f"  have {dest.name}"); return dest
    dest.parent.mkdir(parents=True, exist_ok=True); part = dest.with_name(dest.name + ".part")
    with _open(url, method="HEAD") as r: total = int(r.headers["Content-Length"])
    free = shutil.disk_usage(dest.parent).free
    if free < total * 1.2: raise SystemExit(f"Not enough disk space for {dest.name}: needs {total / 1e9:.1f} GB, {free / 1e9:.1f} GB free")
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have > total: part.unlink(); have = 0
        if have == total: break
        try:
            with _open(url, {"Range": f"bytes={have}-"} if have else None) as r:
                if have and r.status != 206: have = 0        # server ignored the range: start again
                t0, start, last = time.time(), have, 0
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk); have += len(chunk)
                        if time.time() - last > 1:
                            last = time.time(); rate = (have - start) / max(last - t0, 1e-3)
                            print(f"\r  {dest.name}: {have / 1e6:,.0f} / {total / 1e6:,.0f} MB  {rate / 1e6:.1f} MB/s  about {(total - have) / max(rate, 1) / 60:.0f} min left   ", end="", flush=True)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            wait = min(60, 2 ** attempt); print(f"\n  connection dropped ({e}); retrying in {wait}s"); time.sleep(wait)
    if not part.exists() or part.stat().st_size != total: raise SystemExit(f"\nCould not finish {dest.name}. Run the same command again to continue.")
    if dest.suffix == ".zip" and not zipfile.is_zipfile(part):
        part.unlink(); raise SystemExit(f"\n{dest.name} arrived damaged and was removed. Run the same command again.")
    part.replace(dest); print(f"\r  done {dest.name} ({total / 1e6:,.0f} MB)" + " " * 50); return dest

def _thumb(iid, out):
    p = out / f"{iid}.jpg"
    if p.exists(): return True
    old = OLD / "images" / f"{iid}.jpg"
    if old.exists() and old.stat().st_size > 1000: shutil.copyfile(old, p); return True
    for i in range(4):
        try:
            with _open(THUMB.format(iid)) as r: data = r.read()
            tmp = p.with_suffix(".tmp"); tmp.write_bytes(data); tmp.replace(p); return True
        except Exception: time.sleep(1 + i)
    return False

def run():
    print("Downloading ISIC 2018 data (about 3 GB, CC BY-NC 4.0 / CC0)")
    for name in FILES:
        old = OLD / name
        if old.exists() and not (RAW / name).exists() and zipfile.is_zipfile(old):
            RAW.mkdir(parents=True, exist_ok=True); shutil.copyfile(old, RAW / name)
        fetch(BASE + name, RAW / name)
    out = RAW / "task1_images"; out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(RAW / "ISIC2018_Task1_Training_GroundTruth.zip") as z:
        ids = sorted(Path(n).name.replace("_segmentation.png", "") for n in z.namelist() if n.endswith("_segmentation.png"))
    print(f"Small images for the outline model ({len(ids):,})")
    with ThreadPoolExecutor(16) as ex:
        ok = 0
        for i, r in enumerate(ex.map(lambda x: _thumb(x, out), ids), 1):
            ok += r
            if i % 100 == 0 or i == len(ids): print(f"\r  {i:,} / {len(ids):,}", end="", flush=True)
    print(f"\n  {ok:,} ready" + (f", {len(ids) - ok} unavailable (they are skipped)" if ok < len(ids) else ""))
    if ok < 0.9 * len(ids): raise SystemExit("Too many images are missing. Run the same command again.")
