"""Datasets and augmentation. Evaluation uses the centre square, resized: the web app must do exactly the same."""
import io
import numpy as np, pandas as pd, torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from .common import CLASSES, MEAN, PREP, SEG_SIZE, SIZE, STD

M, S = np.array(MEAN, np.float32), np.array(STD, np.float32)

def to_tensor(im):
    return torch.from_numpy(((np.asarray(im, np.float32) / 255 - M) / S).transpose(2, 0, 1).copy())

def centre_square(im, size=SIZE):
    w, h = im.size; s = min(w, h); x, y = (w - s) // 2, (h - s) // 2
    return im.crop((x, y, x + s, y + s)).resize((size, size), Image.BILINEAR)

def _photo(im, r):
    """Lighting, colour, focus and compression changes: the weaknesses the first version showed."""
    if r.random() < .8: im = ImageEnhance.Brightness(im).enhance(float(np.exp(r.uniform(np.log(.45), np.log(1.4)))))
    if r.random() < .5: im = ImageEnhance.Contrast(im).enhance(r.uniform(.7, 1.3))
    if r.random() < .5: im = ImageEnhance.Color(im).enhance(r.uniform(.7, 1.3))
    if r.random() < .25: im = im.filter(ImageFilter.GaussianBlur(r.uniform(.3, 2.5)))
    if r.random() < .35:                     # sensor grain, sometimes softened the way phones do
        a = np.asarray(im, np.float32); im = Image.fromarray(np.clip(a + r.normal(0, r.uniform(3, 26), a.shape), 0, 255).astype(np.uint8))
        if r.random() < .3: im = im.filter(ImageFilter.GaussianBlur(r.uniform(.3, .8)))
    if r.random() < .3:
        b = io.BytesIO(); im.save(b, "JPEG", quality=int(r.integers(8, 80))); im = Image.open(b).convert("RGB")
    return im

def _rng():
    return np.random.default_rng(int(torch.randint(0, 2 ** 31, (1,))))       # follows PyTorch's per-worker seed

class Lesions(Dataset):
    def __init__(self, split, train=False, limit=None, rough=False):
        """rough: the same images with fixed, repeatable damage, to check the model on poor photos."""
        self.rough = rough; d = pd.read_csv(PREP / "classification.csv", keep_default_na=False); d = d[d.split == split].reset_index(drop=True)
        self.df, self.train = (d.sample(min(limit, len(d)), random_state=0).reset_index(drop=True) if limit else d), train
        self.y = self.df.dx.map(CLASSES.index).to_numpy()
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        im = Image.open(PREP / self.df.path[i]).convert("RGB")
        if not self.train:
            im = centre_square(im); return to_tensor(_photo(im, np.random.default_rng(i)) if self.rough else im), int(self.y[i])
        r = _rng(); w, h = im.size
        im = im.rotate(r.uniform(-180, 180), Image.BILINEAR, fillcolor=tuple(int(v) for v in np.asarray(im.resize((1, 1), Image.BOX))[0, 0]))
        side = min(w, h) * r.uniform(.65, 1.0); sw, sh = side * r.uniform(.9, 1.0), side * r.uniform(.9, 1.0)
        x, y = w / 2 - sw / 2 + r.uniform(-.12, .12) * w, h / 2 - sh / 2 + r.uniform(-.1, .1) * h
        x, y = np.clip(x, 0, w - sw), np.clip(y, 0, h - sh)
        im = im.resize((SIZE, SIZE), Image.BILINEAR, box=(x, y, x + sw, y + sh))
        if r.random() < .5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
        return to_tensor(_photo(im, r)), int(self.y[i])

class Outlines(Dataset):
    def __init__(self, split, train=False, limit=None):
        d = pd.read_csv(PREP / "outline.csv"); self.ids = d[d.split == split].image_id.tolist()[:limit]; self.train = train
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        p = PREP / "outline"; im = Image.open(p / f"{self.ids[i]}.jpg").convert("RGB"); m = Image.open(p / f"{self.ids[i]}_mask.png").convert("L")
        if self.train:
            r = _rng(); s = SEG_SIZE * r.uniform(.75, 1); x, y = r.uniform(0, SEG_SIZE - s, 2); box = (x, y, x + s, y + s)
            im, m = im.resize((SEG_SIZE,) * 2, Image.BILINEAR, box=box), m.resize((SEG_SIZE,) * 2, Image.BILINEAR, box=box)
            for op in (Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.TRANSPOSE):
                if r.random() < .5: im, m = im.transpose(op), m.transpose(op)
            im = _photo(im, r)
        return to_tensor(im), torch.from_numpy((np.asarray(m) > 127).astype(np.float32))[None]
