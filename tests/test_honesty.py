"""Guards against the project claiming or predicting something it cannot back up."""
import subprocess, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]

def test_published_numbers_match_saved_results():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_results.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

def test_refuses_to_predict_without_weights(tmp_path, monkeypatch):
    from medimg import infer, models
    monkeypatch.setattr(models, "CKPT_DIR", str(tmp_path))
    with pytest.raises(models.MissingWeightsError):
        infer.load_models("cpu")

def test_diagnosis_counts_agree_with_confusion_matrix():
    import json
    d = json.loads((ROOT / "results/by_diagnosis.json").read_text())["diagnoses"]
    m = json.loads((ROOT / "results/evaluation.json").read_text())["classification"]["confusion_matrix"]
    assert d["mel"]["flagged"] == m["tp"] and d["mel"]["n"] == m["tp"] + m["fn"]
    assert sum(v["flagged"] for k, v in d.items() if k != "mel") == m["fp"]
    assert sum(v["n"] for v in d.values()) == sum(m.values())
