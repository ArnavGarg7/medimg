"""python -m medimg.triage <step>

check      is the GPU ready?
all        download, prepare, train both models, calibrate, export (safe to stop and rerun)
test       the final test, once, when you are happy with the model
web        package the models and results for the web app (web/static/app)
"""
import argparse, sys, time

STEPS = ["download", "prepare", "train", "outline", "calibrate", "export"]

def check():
    import shutil, torch
    print(f"Python {sys.version.split()[0]}, PyTorch {torch.__version__}")
    if not torch.cuda.is_available():
        print("GPU: NOT available to PyTorch. Install the GPU build:\n  pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126"); return False
    p = torch.cuda.get_device_properties(0); print(f"GPU: {p.name}, {p.total_memory / 1e9:.1f} GB, ready"); print(f"Free disk: {shutil.disk_usage('.').free / 1e9:.0f} GB"); return True

def main(argv=None):
    ap = argparse.ArgumentParser(prog="medimg.triage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["check", "all", "test", "web", *STEPS]); ap.add_argument("--arch", default="efficientnet_b0", choices=["efficientnet_b0", "resnet18"])
    ap.add_argument("--epochs", type=int, default=16); ap.add_argument("--outline-epochs", type=int, default=30); ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--again", action="store_true", help="repeat the final test (recorded)")
    ap.add_argument("--limit", type=int, help=argparse.SUPPRESS); ap.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS); ap.add_argument("--no-pretrained", dest="pretrained", action="store_false", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.step == "check": sys.exit(0 if check() else 1)
    if a.step in ("all", "train", "outline") and not a.allow_cpu and not check(): sys.exit(1)
    from . import download, finish, prepare, train, web
    from .common import PREP, RUNS
    do = {"download": download.run, "prepare": prepare.run, "train": lambda: train.train_classifier(a), "outline": lambda: train.train_outline(a), "calibrate": lambda: finish.calibrate(a), "export": lambda: finish.export(a), "test": lambda: finish.test(a), "web": lambda: web.run(a)}
    for k, s in enumerate(STEPS if a.step == "all" else [a.step], 1):
        if a.step == "all":
            print(f"\n[{k}/{len(STEPS)}] {s}  ({time.strftime('%H:%M')})")
            if s == "prepare" and (PREP / "report.json").exists(): print("  already done"); continue
        do[s]()
    if a.step == "all": print(f"\nFinished. Models are in {RUNS / 'onnx'}. The test images are still unused.")

if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: print("\nStopped. Run the same command again to continue.")
