# Model card

Numbers live in [RESULTS.md](RESULTS.md), which is generated from saved results.

| Model | Input | Trained on | Size in the app |
|---|---|---|---|
| Classifier: EfficientNet-B0, seven diagnoses | Centre square, 288 x 288 | 8,009 HAM10000 images | 8.1 MB |
| Outline: U-Net with MobileNetV3 encoder | Whole image, 256 x 256 | 1,947 ISIC 2018 Task 1 images | 6.3 MB |

## Use

Research, teaching and demonstration. Not for diagnosis, screening or deciding whether someone needs care.

## What "malignant" means

Melanoma, basal cell carcinoma, and actinic keratosis / Bowen's disease. The last is pre-cancerous or very early cancer, and counts because it needs treatment.

## Training

- Both start from ImageNet weights. The classifier trains for 16 epochs with class weights, label smoothing and averaged weights.
- Augmentation includes low light, blur, grain and JPEG compression.
- The best epoch is chosen on clean and damaged copies of the validation images together.
- Risk is calibrated, and cutoffs set, on 2,004 development images. Half of those also chose the epoch, so development figures may look slightly too good. The final test does not have this problem.

## Known limits

- The classifier sees only the centre square, so it can miss a lesion at the edge.
- All images come from two clinics' collections and the matching official test set. Results on other cameras and clinics are unknown.
- Skin tone is not recorded, and most patients were fair-skinned.
- It was trained on dermoscopy images. Ordinary phone photos should fail the quality check, but that has not been measured.
- Outlines are tested on 389 held-out images from the same collection as their training images.
- Lesion measurements come from the outline, have no physical scale, and do not affect the risk.
- The heatmap shows where the evidence for a diagnosis came from. It does not explain why.
