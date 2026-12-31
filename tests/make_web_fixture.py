"""Writes web/tests/parity.json: what Python produces for one image, so the web tests can check that the browser code matches."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from medimg.triage.data import to_tensor
from medimg.triage.finish import malignant_logit
from medimg.triage.web import quality

root = Path(__file__).resolve().parents[1]; im = Image.open(root / "tests" / "data" / "lesion.png").convert("RGB").resize((151, 113), Image.BICUBIC)
sq = im.crop((19, 0, 132, 113)); up = sq.resize((160, 160), Image.LANCZOS); down = up.resize((72, 72), Image.BILINEAR); b, f = quality(down); L = [[2.1, .3, -1, .5, 0, -2, -3], [-4, 6, -3, -2, 1, 0, 0]]
flat = lambda a: np.asarray(a).ravel().tolist()
(root / "web" / "tests" / "parity.json").write_text(json.dumps({"image": flat(im), "square": flat(sq), "lanczos": flat(up), "bilinear": flat(down), "squash": flat(im.resize((64, 64), Image.LANCZOS)), "brightness": b, "focus": f,
    "tensor": np.round(to_tensor(down).numpy().ravel()[::97], 6).tolist(), "logits": L, "malignant_logit": malignant_logit(L).tolist()}, separators=(",", ":")))
