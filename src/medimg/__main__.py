"""python -m medimg fundamentals <demo>    The model itself is under python -m medimg.triage"""
import argparse, json

def main(argv=None):
    ap = argparse.ArgumentParser(prog="medimg", description=__doc__); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fundamentals", help="neural network basics written from scratch in NumPy")
    f.add_argument("demo", choices=["tensor", "svd", "neurons", "optimizers", "ablation", "learning", "all"]); f.add_argument("--out", default="out"); a = ap.parse_args(argv)
    from .fundamentals import experiments as E
    fn = {"tensor": E.demo_tensor, "svd": E.demo_svd, "neurons": E.demo_neurons, "optimizers": E.run_optimizers, "ablation": E.run_ablation, "learning": E.demo_learning, "all": E.run_all}[a.demo]
    if a.demo in ("all", "neurons"): E.demo_activations(a.out)
    print(json.dumps(fn(a.out), indent=2, default=str))

if __name__ == "__main__": main()
