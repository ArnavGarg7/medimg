# Model card

Numbers live in [RESULTS.md](RESULTS.md), which is generated from saved evaluation files.

## Models

| Model | Input | Trained on | Parameters |
|---|---|---|---|
| ResNet-18 classifier, one output | 128 x 128 RGB | 1,820 HAM10000 images | 11.2M |
| U-Net with ResNet-18 encoder | 128 x 128 RGB | 420 ISIC 2018 Task 1 images | 13.5M |
| RetinaNet, ResNet-50 FPN | 128 x 128 RGB | The same 420 images | 32.2M |

## Intended use

Research, teaching and demonstration. Not for diagnosis, screening or deciding whether someone needs care.

## Known limits

- The positive class is melanoma only. Basal cell carcinoma and actinic keratosis / Bowen's disease count as negatives and are often not flagged.
- The training and test sets hold far more melanoma (43%) than a clinic would see, so real-world flags would be wrong much more often.
- Images were downloaded as thumbnails and shrunk to 128 px, which loses fine structure.
- Images are squashed to a square, not cropped or padded.
- HAM10000 comes mostly from fair-skinned patients in Austria and Australia, and skin tone is not recorded. Performance on darker skin is unknown.
- There is no check for blank, blurred, dark or non-skin images.
- Scores are raw sigmoid outputs, not calibrated probabilities.
- Detection boxes are derived from the outline masks. Almost every test image has one lesion, so detection adds little beyond segmentation, and tiny specks in a few masks also count as boxes.
- Results come from one dataset, with no external validation.

## Selection

The epoch was chosen by validation AUROC and the threshold on validation data. The test split was scored for all architectures, seeds and ablations, so test results may be slightly optimistic.
