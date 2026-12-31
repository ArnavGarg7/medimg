"""Paths, class definitions and small helpers shared by every stage."""
import json, os, random
from pathlib import Path
import numpy as np

DATA = Path(os.environ.get("MEDIMG_DATA", "data"))
RAW, PREP = DATA / "raw", DATA / "prepared"
RUNS = Path(os.environ.get("MEDIMG_RUNS", "runs")) / "triage"
RESULTS = Path(os.environ.get("MEDIMG_RESULTS", "results")) / "triage"

# Order follows the ISIC 2018 Task 3 ground-truth columns.
CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
NAMES = {"MEL": "Melanoma", "NV": "Melanocytic nevus", "BCC": "Basal cell carcinoma",
         "AKIEC": "Actinic keratosis / Bowen's disease", "BKL": "Benign keratosis", "DF": "Dermatofibroma", "VASC": "Vascular lesion"}
MALIGNANT = ["MEL", "BCC", "AKIEC"]          # AKIEC is pre-cancerous or in situ: it needs treatment, so it counts
MAL_IDX = [CLASSES.index(c) for c in MALIGNANT]
BEN_IDX = [i for i in range(len(CLASSES)) if i not in MAL_IDX]

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
STORE_W, STORE_H = 448, 336                  # stored size; originals are 600 x 450, so the shape is kept
SIZE = 288                                   # classifier input
SEG_SIZE = 256

def seed_all(s):
    import torch
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def malignant_logit(logits):
    """log P(malignant) - log P(benign) from the 7 class logits (NumPy)."""
    def lse(a):
        m = a.max(1, keepdims=True); return (m + np.log(np.exp(a - m).sum(1, keepdims=True)))[:, 0]
    logits = np.asarray(logits, np.float64)
    return lse(logits[:, MAL_IDX]) - lse(logits[:, BEN_IDX])

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))
