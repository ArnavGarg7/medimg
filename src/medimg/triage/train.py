"""Training loops made for a 4 GB laptop GPU: mixed precision, automatic batch size, resume after a stop."""
import copy, time
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from ..metrics import auroc
from .common import CLASSES, RUNS, SEG_SIZE, SIZE, malignant_logit, save_json, seed_all
from .data import Lesions, Outlines
from .models import LesionNet, OutlineNet

def device(): return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def loader(ds, bs, train, workers):
    return DataLoader(ds, bs, shuffle=train, drop_last=train and len(ds) > bs, num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)

def fit_batch(model, loss_fn, size, want, dev, target):
    """Largest batch, up to `want`, that fits in GPU memory. Smaller batches are accumulated to `want`."""
    if dev.type != "cuda": return want
    state, bs = copy.deepcopy(model.state_dict()), want
    while bs >= 4:
        try:
            x = torch.randn(bs, 3, size, size, device=dev)
            for _ in range(2):
                with torch.autocast("cuda"): loss = loss_fn(model(x), target(bs, dev))
                loss.backward(); model.zero_grad(set_to_none=True)
            if torch.cuda.max_memory_reserved() < .92 * torch.cuda.get_device_properties(0).total_memory: break
        except torch.cuda.OutOfMemoryError: pass
        x = loss = None; model.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); bs //= 2
    if bs < 4: raise SystemExit("Not enough free GPU memory. Close other apps that use the GPU and try again.")
    x = loss = None; torch.cuda.empty_cache(); model.load_state_dict(state); return bs

class Average:
    """Moving average of the weights: usually a little better and steadier than the last step."""
    def __init__(self, model, decay=.998): self.m, self.d, self.n = copy.deepcopy(model).eval(), decay, 0
    @torch.no_grad()
    def update(self, model):
        self.n += 1; d = min(self.d, (1 + self.n) / (10 + self.n))
        for a, b in zip(self.m.state_dict().values(), model.state_dict().values()):
            a.lerp_(b, 1 - d) if a.is_floating_point() else a.copy_(b)

def fit(name, model, train_ds, loss_fn, score_fn, target, size, cfg):
    dev, out = device(), RUNS / name; out.mkdir(parents=True, exist_ok=True); model.to(dev)
    if dev.type == "cuda": print(f"GPU: {torch.cuda.get_device_name(0)}")
    elif not cfg["allow_cpu"]: raise SystemExit("PyTorch can't see your GPU. Run: python -m medimg.triage check")
    micro = fit_batch(model, loss_fn, size, cfg["batch"], dev, target); accum = max(1, cfg["batch"] // micro)
    dl = loader(train_ds, micro, True, cfg["workers"]); steps = max(1, len(dl) // accum); total = steps * cfg["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=.02); warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, .5 * (1 + np.cos(np.pi * min(1, s / total))) + 1e-3))
    scaler, avg = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda"), Average(model); start, best, hist = 0, -1., []
    last = out / "last.pt"
    if last.exists():
        c = torch.load(last, map_location=dev, weights_only=False)
        if c["cfg"] != cfg: raise SystemExit(f"{last} was made with other settings. Rerun with the same ones, or move the folder {out} away to start fresh.")
        model.load_state_dict(c["model"]); avg.m.load_state_dict(c["avg"]); avg.n = c["n"]; opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        start, best, hist = c["epoch"], c["best"], c["hist"]; print(f"Continuing after epoch {start}")
    print(f"{name}: {len(train_ds):,} images, batch {micro} x {accum}, {cfg['epochs']} epochs")
    for ep in range(start, cfg["epochs"]):
        t0, tot, seen = time.time(), 0., 0; model.train(); opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl):
            if i >= steps * accum: break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"): loss = loss_fn(model(x), y)
            scaler.scale(loss / accum).backward(); tot += loss.item() * len(x); seen += len(x)
            if (i + 1) % accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); avg.update(model)
            if i % 20 == 0: print(f"\r  epoch {ep + 1}: {i * 100 // len(dl)}%", end="", flush=True)
        if not np.isfinite(tot): raise SystemExit("Training became unstable (loss is not a number). Try a lower --lr.")
        s = score_fn(avg.m, dev); mins = (time.time() - t0) / 60; hist.append({"epoch": ep + 1, "train_loss": tot / seen, **s})
        better = s["score"] > best
        if better: best = s["score"]; torch.save({"state": avg.m.state_dict(), "arch": getattr(model, "arch", "outline"), "epoch": ep + 1, "score": best}, out / "best.pt")
        tmp = out / "last.tmp"; torch.save(dict(model=model.state_dict(), avg=avg.m.state_dict(), n=avg.n, opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=ep + 1, best=best, hist=hist, cfg=cfg), tmp); tmp.replace(last)
        print(f"\r  epoch {ep + 1:2}/{cfg['epochs']}  loss {tot / seen:.3f}  " + "  ".join(f"{k} {v:.4f}" for k, v in s.items() if k != "score") + f"  {mins:.1f} min, about {mins * (cfg['epochs'] - ep - 1):.0f} min left{'  *best' if better else ''}")
        save_json({"config": cfg, "history": hist, "best": best}, out / "history.json")
    print(f"{name}: best validation score {best:.4f}"); return best

@torch.no_grad()
def predict(model, ds, dev, bs=32, workers=0):
    model.eval(); out, ys = [], []
    for x, y in loader(ds, bs, False, workers):
        with torch.autocast(dev.type, enabled=dev.type == "cuda"): out.append(model(x.to(dev)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()

def is_malignant(y):
    from .common import MAL_IDX
    return np.isin(y, MAL_IDX).astype(int)

def train_classifier(a):
    seed_all(a.seed); tr, va, rough = Lesions("train", True, a.limit), Lesions("val", limit=a.limit), Lesions("val", limit=a.limit, rough=True)
    n = np.bincount(tr.y, minlength=len(CLASSES)).clip(1); w = (n.sum() / n) ** .5; w = torch.tensor(w / (w * n).sum() * n.sum(), dtype=torch.float32, device=device())
    loss = lambda o, y: F.cross_entropy(o, y, weight=w, label_smoothing=.1)
    def score(m, dev):
        o, y = predict(m, va, dev, workers=min(2, a.workers)); acc = [(o.argmax(1)[y == c] == c).mean() for c in np.unique(y)]
        s = auroc(is_malignant(y), malignant_logit(o)); o, y = predict(m, rough, dev, workers=min(2, a.workers)); r = auroc(is_malignant(y), malignant_logit(o))
        return {"val_auroc": s, "rough_auroc": r, "val_balanced_acc": float(np.mean(acc)), "score": float(np.nan_to_num((s + r) / 2))}     # good on clean and on poor photos
    cfg = dict(recipe=2, arch=a.arch, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed, size=SIZE, workers=a.workers, limit=a.limit, allow_cpu=a.allow_cpu)
    return fit("classifier", LesionNet(a.arch, a.pretrained), tr, loss, score, lambda b, d: torch.randint(0, 7, (b,), device=d), SIZE, cfg)

def overlap(o, y):
    p, g = o > 0, y > .5; i = (p & g).sum((1, 2, 3)); return (2 * i + 1e-7) / (p.sum((1, 2, 3)) + g.sum((1, 2, 3)) + 1e-7), (i + 1e-7) / ((p | g).sum((1, 2, 3)) + 1e-7)

def train_outline(a):
    seed_all(a.seed); tr, va = Outlines("train", True, a.limit), Outlines("val", limit=a.limit)
    def loss(o, y):
        o = o.float(); p = torch.sigmoid(o); i = (p * y).sum((1, 2, 3))
        return F.binary_cross_entropy_with_logits(o, y) + (1 - (2 * i + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()
    def score(m, dev):
        d, j = overlap(*predict(m, va, dev, workers=min(2, a.workers))); return {"val_dice": float(d.mean()), "val_iou": float(j.mean()), "score": float(d.mean())}
    cfg = dict(epochs=a.outline_epochs, batch=16, lr=1e-3, seed=a.seed, size=SEG_SIZE, workers=a.workers, limit=a.limit, allow_cpu=a.allow_cpu)
    return fit("outline", OutlineNet(a.pretrained), tr, loss, score, lambda b, d: torch.rand(b, 1, SEG_SIZE, SEG_SIZE, device=d).round(), SEG_SIZE, cfg)

def load_best(name):
    p = RUNS / name / "best.pt"
    if not p.exists(): raise SystemExit(f"No trained {name} model at {p}. Train it first.")
    c = torch.load(p, map_location="cpu", weights_only=True); m = OutlineNet(False) if name == "outline" else LesionNet(c["arch"], False)
    m.load_state_dict(c["state"]); return m.eval()
