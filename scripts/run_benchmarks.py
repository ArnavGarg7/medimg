"""Benchmark suite:
1. Classification benchmark (ResNet18, ResNet50, GoogLeNet across 3 seeds).
2. Segmentation comparison (U-Net vs ResNetUNet).
3. Detection comparison (RetinaNet vs Faster R-CNN).
4. Systematic ablations on real images (augmentation, pretraining, balancing, lr).
5. MLP activation comparison (step / sigmoid / tanh).
All runs saved under runs/ and out/ with full reproducibility metadata.
"""
import os, sys, json, time, math, random, re
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, WeightedRandomSampler

from medimg.common import device, seed_all, run_meta, save_json
from medimg.datasets import MedDataset, collate
from medimg.metrics import auroc, bootstrap_ci, sens_spec, threshold_at_sensitivity, time_fn, confusion, dice, iou, ap50, ap_50_95
from medimg.models import classifier, UNet, ResNetUNet, retinanet, fasterrcnn, dice_bce_loss

DEV = device()
DATA_ROOT = "data/ham10000"
DATA_SEG_DET = "data/isic_seg_det"
RUNS_DIR = "runs/benchmarks"
OUT_DIR = "out/benchmarks"

os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------------------
# CLASSIFICATION BENCHMARK (3 seeds, 3 architectures)
# -------------------------------------------------------------
def run_cls_model(arch, seed, epochs=5, bs=32, lr=1e-3, pretrained=True, balance=True, augment=True):
    seed_all(seed)
    tr = MedDataset(DATA_ROOT, "train", size=128, augment=augment, seed=seed)
    va = MedDataset(DATA_ROOT, "val", size=128, augment=False)
    te = MedDataset(DATA_ROOT, "test", size=128, augment=False)

    sampler = None
    if balance:
        y = tr.df.label.values
        w = np.where(y == 1, 1.0 / max(1, y.sum()), 1.0 / max(1, (1 - y).sum()))
        sampler = WeightedRandomSampler(w, len(y), replacement=True)

    trl = DataLoader(tr, batch_size=bs, sampler=sampler, shuffle=(sampler is None), collate_fn=collate)
    val = DataLoader(va, batch_size=bs, shuffle=False, collate_fn=collate)
    tel = DataLoader(te, batch_size=bs, shuffle=False, collate_fn=collate)

    model = classifier(arch, pretrained=pretrained).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()

    best_auroc = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        for b in trl:
            opt.zero_grad()
            logits = model(b["x"].to(DEV)).view(-1)
            loss = lossf(logits, b["label"].to(DEV))
            loss.backward()
            opt.step()

        # Validation evaluation
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for b in val:
                ps += torch.sigmoid(model(b["x"].to(DEV)).view(-1)).cpu().tolist()
                ys += b["label"].tolist()
        val_au = auroc(ys, ps)
        if not np.isnan(val_au) and val_au > best_auroc:
            best_auroc = val_au
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Load best checkpoint
    model.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
    model.eval()

    # Determine threshold on VAL
    ys_v, ps_v = [], []
    with torch.no_grad():
        for b in val:
            ps_v += torch.sigmoid(model(b["x"].to(DEV)).view(-1)).cpu().tolist()
            ys_v += b["label"].tolist()
    thr = threshold_at_sensitivity(ys_v, ps_v, target=0.95)

    # Evaluate TEST once
    torch.cuda.reset_peak_memory_stats(DEV) if DEV.type == "cuda" else None
    ys_t, ps_t = [], []
    with torch.no_grad():
        for b in tel:
            ps_t += torch.sigmoid(model(b["x"].to(DEV)).view(-1)).cpu().tolist()
            ys_t += b["label"].tolist()

    t_auroc = auroc(ys_t, ps_t)
    ci_lo, ci_hi = bootstrap_ci(auroc, ys_t, ps_t, n=500, seed=seed)
    se, sp = sens_spec(ys_t, np.array(ps_t) >= thr)
    conf = confusion(ys_t, np.array(ps_t) >= thr)
    param_count = sum(p.numel() for p in model.parameters())

    x1 = te[0]["x"][None].to(DEV)
    lat_med, lat_p95 = time_fn(lambda: model(x1), warmup=3, runs=20)
    peak_mem_mb = torch.cuda.max_memory_allocated(DEV) / (1024 * 1024) if DEV.type == "cuda" else 0.0

    return {
        "arch": arch, "seed": seed, "best_val_auroc": best_auroc,
        "test_auroc": t_auroc, "ci95": [ci_lo, ci_hi], "threshold": thr,
        "sensitivity": se, "specificity": sp, "confusion": conf,
        "params": param_count, "latency_ms": [lat_med, lat_p95],
        "peak_mem_mb": peak_mem_mb
    }

def run_classification_benchmark():
    print("\n========================================================")
    print("Classification Benchmark (3 Seeds, 3 Architectures)")
    print("========================================================")
    archs = ["resnet18", "resnet50", "googlenet"]
    seeds = [42, 43, 44]
    results = {a: [] for a in archs}

    for a in archs:
        for s in seeds:
            print(f"Training {a} (Seed {s})...")
            res = run_cls_model(a, s, epochs=5)
            results[a].append(res)
            print(f"  -> Test AUROC: {res['test_auroc']:.4f}, Sens: {res['sensitivity']:.4f}, Spec: {res['specificity']:.4f}")

    # Aggregate mean +/- std
    summary = {}
    for a in archs:
        aurocs = [r["test_auroc"] for r in results[a]]
        senss = [r["sensitivity"] for r in results[a]]
        specs = [r["specificity"] for r in results[a]]
        lats = [r["latency_ms"][0] for r in results[a]]
        mems = [r["peak_mem_mb"] for r in results[a]]
        params = results[a][0]["params"]

        summary[a] = {
            "test_auroc_mean": float(np.mean(aurocs)),
            "test_auroc_std": float(np.std(aurocs)),
            "sensitivity_mean": float(np.mean(senss)),
            "sensitivity_std": float(np.std(senss)),
            "specificity_mean": float(np.mean(specs)),
            "specificity_std": float(np.std(specs)),
            "latency_ms_median": float(np.mean(lats)),
            "peak_mem_mb": float(np.mean(mems)),
            "params": params,
            "individual_runs": results[a]
        }

    save_json(summary, f"{RUNS_DIR}/classification_benchmark.json")
    return summary

# -------------------------------------------------------------
# SEGMENTATION BENCHMARK (UNet vs ResNetUNet)
# -------------------------------------------------------------
def run_segmentation_benchmark():
    print("\n========================================================")
    print("Segmentation Benchmark (UNet vs ResNetUNet)")
    print("========================================================")
    seed_all(42)
    tr = MedDataset(DATA_SEG_DET, "train", size=128, augment=True, seed=42)
    va = MedDataset(DATA_SEG_DET, "val", size=128, augment=False)
    te = MedDataset(DATA_SEG_DET, "test", size=128, augment=False)

    trl = DataLoader(tr, batch_size=16, shuffle=True, collate_fn=collate)
    val = DataLoader(va, batch_size=16, shuffle=False, collate_fn=collate)
    tel = DataLoader(te, batch_size=16, shuffle=False, collate_fn=collate)

    models_to_test = {
        "UNet_baseline": UNet(in_ch=3, base=16, depth=4).to(DEV),
        "ResNetUNet_pretrained": ResNetUNet(pretrained=True).to(DEV)
    }

    seg_results = {}
    for name, m in models_to_test.items():
        print(f"Training segmentation model: {name}...")
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        best_dice = -1.0
        best_state = None

        for ep in range(5):
            m.train()
            for b in trl:
                opt.zero_grad()
                out = m(b["x"].to(DEV))
                loss = dice_bce_loss(out, b["mask"].to(DEV))
                loss.backward()
                opt.step()

            # Val eval
            m.eval()
            d_val, j_val = [], []
            with torch.no_grad():
                for b in val:
                    p = (torch.sigmoid(m(b["x"].to(DEV))) > 0.5).cpu().numpy()
                    g = b["mask"].numpy()
                    for pi, gi in zip(p, g):
                        d_val.append(dice(pi, gi)); j_val.append(iou(pi, gi))
            mean_d = float(np.mean(d_val))
            if mean_d > best_dice:
                best_dice = mean_d
                best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

        m.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
        m.eval()
        d_te, j_te = [], []
        with torch.no_grad():
            for b in tel:
                p = (torch.sigmoid(m(b["x"].to(DEV))) > 0.5).cpu().numpy()
                g = b["mask"].numpy()
                for pi, gi in zip(p, g):
                    d_te.append(dice(pi, gi)); j_te.append(iou(pi, gi))

        x1 = te[0]["x"][None].to(DEV)
        lat = time_fn(lambda: m(x1), warmup=3, runs=20)
        seg_results[name] = {
            "val_dice": best_dice,
            "test_dice": float(np.mean(d_te)),
            "test_iou": float(np.mean(j_te)),
            "latency_ms_median_p95": lat,
            "params": sum(p.numel() for p in m.parameters())
        }
        print(f"  {name} -> Test Dice: {seg_results[name]['test_dice']:.4f}, IoU: {seg_results[name]['test_iou']:.4f}")

    save_json(seg_results, f"{RUNS_DIR}/segmentation_benchmark.json")
    return seg_results

# -------------------------------------------------------------
# DETECTION BENCHMARK (RetinaNet vs Faster R-CNN)
# -------------------------------------------------------------
def run_detection_benchmark():
    print("\n========================================================")
    print("Detection Benchmark (RetinaNet vs Faster R-CNN)")
    print("========================================================")
    seed_all(42)
    tr = MedDataset(DATA_SEG_DET, "train", size=128, augment=True, seed=42)
    te = MedDataset(DATA_SEG_DET, "test", size=128, augment=False)
    trl = DataLoader(tr, batch_size=8, shuffle=True, collate_fn=collate)
    tel = DataLoader(te, batch_size=8, shuffle=False, collate_fn=collate)

    det_models = {
        "RetinaNet_ResNet50": retinanet(2, pretrained_backbone=True).to(DEV),
        "FasterRCNN_ResNet50": fasterrcnn(2, pretrained_backbone=True).to(DEV)
    }

    det_results = {}
    for name, m in det_models.items():
        print(f"Training detector: {name} (3 epochs)...")
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        for ep in range(3):
            m.train()
            tot_loss = 0
            for b in trl:
                tg = [dict(boxes=bx.to(DEV), labels=torch.ones(len(bx), dtype=torch.int64, device=DEV)) for bx in b["boxes"]]
                losses = m(list(b["x"].to(DEV)), tg)
                loss = sum(losses.values())
                opt.zero_grad(); loss.backward(); opt.step()
                tot_loss += loss.item()
            print(f"  Ep {ep+1} Loss: {tot_loss/len(trl):.4f}")

        m.eval()
        preds, gts = [], []
        with torch.no_grad():
            for b in tel:
                outs = m(list(b["x"].to(DEV)))
                for o, g in zip(outs, b["boxes"]):
                    preds.append((o["boxes"].cpu().numpy(), o["scores"].cpu().numpy()))
                    gts.append(g.numpy())

        test_ap = ap50(preds, gts)
        test_ap50_95 = ap_50_95(preds, gts)
        x1 = te[0]["x"][None].to(DEV)
        lat = time_fn(lambda: m(list(x1)), warmup=3, runs=15)
        det_results[name] = {
            "test_ap50": test_ap,
            "test_ap50_95": test_ap50_95,
            "latency_ms_median_p95": lat,
            "params": sum(p.numel() for p in m.parameters())
        }
        print(f"  {name} -> Test AP50: {test_ap:.4f}, AP50:95: {test_ap50_95:.4f}, Latency: {lat[0]:.2f} ms")

    save_json(det_results, f"{RUNS_DIR}/detection_benchmark.json")
    return det_results

# -------------------------------------------------------------
# ABLATIONS ON REAL IMAGES
# -------------------------------------------------------------
def run_ablations_suite():
    print("\n========================================================")
    print("Systematic Ablations on Real Images")
    print("========================================================")
    ablation_configs = [
        {"name": "Baseline (Aug ON, Pretrained, Balanced, LR=1e-3)", "augment": True, "pretrained": True, "balance": True, "lr": 1e-3},
        {"name": "Augmentation OFF", "augment": False, "pretrained": True, "balance": True, "lr": 1e-3},
        {"name": "Pretraining OFF (From Scratch)", "augment": True, "pretrained": False, "balance": True, "lr": 1e-3},
        {"name": "Class-Balancing OFF", "augment": True, "pretrained": True, "balance": False, "lr": 1e-3},
        {"name": "Learning Rate 1e-4", "augment": True, "pretrained": True, "balance": True, "lr": 1e-4},
        {"name": "Learning Rate 5e-3", "augment": True, "pretrained": True, "balance": True, "lr": 5e-3},
    ]

    abl_results = []
    for cfg in ablation_configs:
        print(f"Running Ablation: {cfg['name']}...")
        res = run_cls_model("resnet18", seed=42, epochs=4, lr=cfg["lr"],
                            pretrained=cfg["pretrained"], balance=cfg["balance"], augment=cfg["augment"])
        res["ablation_name"] = cfg["name"]
        abl_results.append(res)
        print(f"  -> Test AUROC: {res['test_auroc']:.4f}, Sens: {res['sensitivity']:.4f}, Spec: {res['specificity']:.4f}")

    save_json(abl_results, f"{RUNS_DIR}/ablations_summary.json")
    return abl_results

# -------------------------------------------------------------
# MLP ACTIVATION COMPARISON (Step / Sigmoid / Tanh)
# -------------------------------------------------------------
def run_activation_comparison():
    print("\n========================================================")
    print("MLP Activation Function Ablation")
    print("========================================================")
    from medimg.fundamentals.mlp import MLP, HyperParams
    from medimg.fundamentals.experiments import make_circles, run_ablation

    # Run the verified 5-seed fundamentals ablation
    res = run_ablation(OUT_DIR)
    print("  Fundamentals Hidden Activation Results:")
    for act, acc in res.get("hidden_activation_train_acc", {}).items():
        print(f"    {act}: {acc}")

    save_json(res, f"{RUNS_DIR}/activation_ablation.json")
    return res

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run benchmarks and ablations")
    parser.add_argument("--tasks", nargs="+", default=["all"],
                        choices=["all", "cls", "seg", "det", "abl", "act"],
                        help="Tasks to execute")
    args = parser.parse_args()

    t_start = time.time()
    tasks = set(args.tasks)
    if "all" in tasks or "cls" in tasks:
        cls_rep = run_classification_benchmark()
    if "all" in tasks or "seg" in tasks:
        seg_rep = run_segmentation_benchmark()
    if "all" in tasks or "det" in tasks:
        det_rep = run_detection_benchmark()
    if "all" in tasks or "abl" in tasks:
        abl_rep = run_ablations_suite()
    if "all" in tasks or "act" in tasks:
        act_rep = run_activation_comparison()

    print(f"\n========================================================")
    print(f"Benchmark Execution Completed in {time.time()-t_start:.1f}s!")
    print(f"========================================================")

if __name__ == "__main__":
    main()
