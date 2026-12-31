# Dataset card

All data comes from the [ISIC 2018 challenge](https://challenge.isic-archive.com/data/#2018). `python -m medimg.triage download` fetches it.

| Part | Used for | Images |
|---|---|---|
| Task 3 training images (HAM10000) | Training, validation, calibration | 10,015, less 2 that nearly match a test image |
| Task 3 test images | One final test | 1,512 |
| Task 1 training images and masks | Outlines | 2,594, stored at 256 x 256 |

## Classification splits

| Split | Images | Lesions | Malignant |
|---|---|---|---|
| Train | 8,009 | 5,974 | 1,564 |
| Validation | 1,002 | 748 | 195 |
| Calibration | 1,002 | 747 | 195 |
| Final test | 1,512 | Not given | 307 |

- Photos of one lesion stay in one split, using the official lesion IDs.
- Near-duplicates (average hash within 12 of 256 bits, and mean pixel difference below 0.02) also stay together. 46 pairs were found.
- There are no patient IDs, so two different lesions from one patient could fall in different splits.

## Known gaps

- Mostly fair-skinned patients from Austria and Australia. Skin tone is not recorded.
- About half of the HAM10000 diagnoses were confirmed by biopsy. The rest came from follow-up, expert consensus or confocal microscopy.
- Some images contain hair, ink, bubbles or dark corners.

## Licence and credit

HAM10000 is licensed CC BY-NC 4.0: non-commercial use, with credit. See the [README](../README.md#data-credit) for the papers to cite. Don't try to identify any patient.
