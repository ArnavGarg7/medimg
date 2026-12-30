# Medimg

Skin lesion triage from dermoscopy images, with a close look at where the model fails.

Medimg scores an image for melanoma, outlines the lesion and suggests which images to review first. It is a research prototype trained on public data.

> **Not a medical device.** It does not diagnose. A "low priority" result does not mean a lesion is benign.

## Results

<!-- results:start -->
| Task | Model | Held-out test result | Images |
|---|---|---|---|
| Melanoma vs everything else | ResNet-18 | AUROC **0.898** (95% CI 0.869-0.925) | 390 |
|  | threshold 0.518 | Sensitivity **94.6%** (158/167), specificity **68.6%** (153/223) | 390 |
| Lesion outline | U-Net, ResNet-18 encoder | Dice **0.899**, IoU **0.828** | 90 |
| Lesion box | RetinaNet, ResNet-50 FPN | AP50 **0.979**, AP50:95 **0.533** | 90 |
<!-- results:end -->

Every number here is generated from [`results/`](results) by `scripts/render_results.py`, and the tests fail if they drift apart. Full tables: [docs/RESULTS.md](docs/RESULTS.md).

## Where it fails

- **It only knows melanoma.** 11 of 18 basal cell carcinomas in the test set were not flagged.
- **It misses its own target.** The threshold was chosen for 95% sensitivity on validation data; on test data it reached 94.6%, missing 9 of 167 melanomas.
- **Dark images break it.** At 40% brightness, sensitivity falls to 10.8%.
- **Blur hides melanoma.** At a 4-pixel blur, sensitivity falls to 64.7%.
- **It over-flags faces.** Specificity on facial lesions is 35.7% (35 images).
- **It does not check its input.** A blank image still gets a "low priority" answer.
- **Scores are not probabilities.** Expected calibration error is 0.14.

## How it works

| Step | Method |
|---|---|
| Data | 2,600 of 10,015 HAM10000 images: every melanoma plus a random sample of the rest, so melanoma is 43% of the set instead of 11% |
| Split | Grouped by lesion, with near-duplicates kept together, so no lesion appears in two splits. HAM10000 has no patient IDs, so one patient's different lesions could still be split |
| Classifier | ImageNet-pretrained ResNet-18, 128 px input, 5 epochs |
| Outline | U-Net with a ResNet-18 encoder, trained on 420 ISIC 2018 Task 1 images |
| Threshold | Highest value that keeps 95% sensitivity on the validation split |
| Explanation | Grad-CAM on the last convolutional block |

`src/medimg/fundamentals/` also has backpropagation, SVD and classic learning rules written from scratch in NumPy, checked against finite differences, LAPACK and PyTorch.

**Evaluation note:** the test split was scored for every architecture, seed and ablation, so it is not a single-use test set. The next version will use a fresh one.

## Run it

```bash
git clone https://github.com/ArnavGarg7/medimg.git
cd medimg
pip install -e ".[all]"
pytest
```

Trained weights are not published yet. Without them, prediction commands stop with an error instead of guessing. To train your own, download the data described in the [dataset card](docs/DATASET_CARD.md), then:

```bash
python scripts/train_final_checkpoints.py
python -m medimg infer --image samples/melanoma_caught_ISIC_0029839.png --out out/demo
python -m medimg gui
```

| Command | What it does |
|---|---|
| `python -m medimg infer --image X --out DIR` | Score one image and save the overlay and report |
| `python -m medimg evaluate` | Score the held-out test split |
| `python -m medimg robustness` | Blur, noise, brightness, compression, resolution and hair tests |
| `python -m medimg gradcam` | Heatmaps for the worst errors, and subgroup results |
| `python -m medimg fundamentals all` | NumPy from-scratch demos |

## Next

- Train on all 10,015 images at higher resolution, for malignant vs benign
- Calibrated scores and a "can't assess" answer for poor or unusual images
- A new interface that runs the model in the browser, so images never leave the device

## Data credit

Tschandl, P., Rosendahl, C. & Kittler, H. *The HAM10000 dataset*. Scientific Data 5, 180161 (2018), [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161). Codella, N. et al. *Skin Lesion Analysis Toward Melanoma Detection 2018*, [arXiv:1902.03368](https://arxiv.org/abs/1902.03368). HAM10000 is licensed CC BY-NC 4.0, so this project is for non-commercial use.
