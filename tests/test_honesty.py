"""The project must not claim anything its saved results don't show."""
import json, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
load = lambda n: json.loads((ROOT / f"results/triage/{n}.json").read_text(encoding="utf-8"))

def test_published_numbers_match_saved_results():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/render_results.py"), "--check"], capture_output=True, text=True); assert r.returncode == 0, r.stderr

def test_saved_counts_agree():
    t = load("test"); d = t["by_diagnosis"].values(); mal, ben = [v for v in d if v["malignant"]], [v for v in d if not v["malignant"]]
    assert sum(v["images"] for v in mal) == t["malignant"] and sum(v["images"] for v in d) == t["images"]
    assert sum(v["review_first"] + v["uncertain"] for v in mal) == t["caught_or_uncertain_sensitivity"]["k"]
    assert sum(v["not_flagged"] for v in ben) == t["benign_not_flagged"]["k"]

def test_readme_failure_list_is_true():
    text, t, d = (ROOT / "README.md").read_text(encoding="utf-8"), load("test"), load("development"); r = t["caught_or_uncertain_sensitivity"]
    young = next(x for g in d["groups"] for x in g["rows"] if x["name"] == "Under 40")["caught"]; head = next(x for g in d["groups"] for x in g["rows"] if x["name"] == "Head and neck")["cleared"]
    grain = next(s for s in d["stress"] if s["key"] == "noise")["rows"][1]; false = t["benign_not_flagged"]
    for want in (f"{r['n'] - r['k']} of {r['n']} cancers", f"{false['n'] - false['k']} of {false['n']:,} benign", f"{young['n'] - young['k']} of {young['n']} cancers", f"{100 * head['rate']:.0f}% of benign", f"{grain['withheld']} of {grain['cancers']}", f"{t['by_diagnosis']['MEL']['not_flagged']} of the {r['n'] - r['k']}"):
        assert want in re.sub(r"\s+", " ", text), want
