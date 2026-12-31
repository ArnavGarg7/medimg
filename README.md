# Medimg

**A skin lesion model that knows when not to trust itself.** It ranks dermoscopy images by risk, runs entirely in the browser, refuses images it can't judge, and shows its own mistakes.

**[Try it live](https://medimg.duckdns.org)**: no sign-up, sample cases included.

![The Analyse page: a melanoma outlined, with its risk, image quality checks and similar cases](docs/images/analyse.png)

> **Not a medical device.** It does not diagnose, and "Not flagged" does not mean harmless.

## Results

<!-- results:start -->
Final test on 1,512 official ISIC 2018 images (307 malignant), used once:

| Measure | Result | 95% range |
| --- | --- | --- |
| Malignant vs benign, AUROC | **0.922** | 0.903 to 0.940 |
| Cancers flagged or marked uncertain | **94.5%** (290 of 307) | 91.3% to 96.5% |
| Cancers marked Review first | **80.8%** (248 of 307) | 76.0% to 84.8% |
| Benign lesions not flagged | **68.5%** (826 of 1,205) | 65.9% to 71.1% |
| Calibration error | **0.021** |  |
| Lesion outline, Dice | **0.898** | 389 separate held-out images |
<!-- results:end -->

Every number is written from [saved results](results/triage) by a script, and the tests fail if they stop matching. Full tables: [docs/RESULTS.md](docs/RESULTS.md).

## Where it fails

- **It misses cancers.** 17 of 307 cancers in the final test were not flagged. 13 of the 17 were melanomas.
- **It raises false alarms.** 379 of 1,205 benign lesions were flagged or marked uncertain.
- **It does worse for younger people.** It missed 7 of 20 cancers in people under 40, though that is a small group.
- **It over-flags the face, scalp and neck.** Only 47% of benign lesions there were left alone.
- **It gives up on grainy photos.** With 4% grain, 103 of 195 cancers got "Can't assess". That is safer than a wrong answer, but not useful.
- **Skin tone is unknown.** The images come mostly from fair-skinned patients, and skin tone is not recorded.

## How it works

1. **Quality check.** Focus, grain, brightness, a visible lesion, and whether the image resembles dermoscopy. If any fails, the answer is "Can't assess" and no score is shown.
2. **Outline.** A small U-Net with a MobileNetV3 encoder finds the lesion's edge.
3. **Score.** An EfficientNet-B0 predicts seven diagnoses. The three malignant ones are combined into one calibrated risk.
4. **Decision.** Review first, Uncertain, Not flagged, or Can't assess, with a heatmap and the most similar known cases.

Both models total 14 MB and run in a web worker with ONNX Runtime Web. A content security policy stops the page from contacting any other site, so an image can't be sent elsewhere.

### Choices that mattered

- **No leaks.** Photos of the same lesion, and near-duplicates, stay in one split. Training images that nearly match a test image were removed.
- **One final test.** The official test images were scored once, after every decision was made. The code logs each use.
- **Fixed before the test, not after.** The first model scored a little higher on clean validation images (AUROC 0.935 against 0.928) but wrongly dismissed 93 of 195 cancers when 4% grain was added. The second learned from damaged photos and, with its final cutoffs, dismisses 2, so it was chosen.
- **Same pixels in both places.** The browser resizes images the way Pillow does, to within one brightness level, checked by tests against Python output.

`src/medimg/fundamentals/` also has backpropagation, SVD and classic learning rules written from scratch in NumPy, checked against finite differences, LAPACK and PyTorch.

## Run it

You need Python 3.10+, Node.js 22.17+ and, for training, an NVIDIA GPU. It was trained on a 4 GB laptop card in about an hour.

```bash
git clone https://github.com/ArnavGarg7/medimg.git
cd medimg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"

python -m medimg.triage all    # download 3 GB, prepare, train, calibrate, export; safe to stop and rerun
python -m medimg.triage web    # package the model for the app

cd web
npm install
npm run dev
```

Tests: `pytest` and, in `web/`, `npm test`. To host it, see [deploy/](deploy).

| Folder | What is in it |
|---|---|
| `src/medimg/triage` | Data, training, calibration, export and the final test |
| `web` | The SvelteKit app |
| `results/triage` | Saved results behind every published number |
| `docs` | [Results](docs/RESULTS.md), [model card](docs/MODEL_CARD.md), [dataset card](docs/DATASET_CARD.md) |

## Data credit

Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset*. Scientific Data 5, 180161 (2018), [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161). Codella, N. et al. *Skin Lesion Analysis Toward Melanoma Detection 2018*, [arXiv:1902.03368](https://arxiv.org/abs/1902.03368). Images shown are resized copies.

## License

The code is under the [MIT License](LICENSE). That does not cover the skin images or the trained model: HAM10000 is licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so use those for non-commercial purposes only, with credit.
