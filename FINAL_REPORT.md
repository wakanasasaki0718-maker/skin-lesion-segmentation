# Final check report

Made by `final_check.py` from the project's own result files. Square brackets are 95% confidence intervals from 10,000 bootstrap resamples of the test images.

## 1. Checks

| Status | Check | Detail |
|---|---|---|
| PASS | Required files present | all present |
| PASS | Supporting files present | all present |
| PASS | No image listed twice | 10015 rows, 10015 unique images |
| PASS | No lesion in two splits (no leakage) | 0 lesions shared |
| PASS | Three splits exist | train 7,014, test 1,501, val 1,500 |
| PASS | Class mix the same in every split | largest difference in any class share: 0.12 percentage points |
| PASS | Every image has a mask file | 0 missing |
| PASS | eval_test.csv covers exactly the test split | 1501 rows, test split has 1501 |
| PASS | No test image was used for training | 0 overlap |
| PASS | Test set scored for one final model only | only eval_test.csv |
| PASS | No missing scores | 0 empty values |
| PASS | U-Net better than Otsu (paired, 95% CI above 0) | difference 0.260 [0.245, 0.274], Wilcoxon p = 4.8e-242 |
| PASS | Validation and test agree (no over-tuning to validation) | val 0.949 vs test 0.949 |
| PASS | Model file fingerprint (SHA-256) | 5f69bc4d1b4c263c...  (put the full value in the README) |
| PASS | C++ gives the same Dice as Python | 1500 validation images matched, largest difference 0.0000, C++ mean 0.6762 vs Python 0.6762 |
| PASS | Re-running the model reproduces the saved scores | 100 test images, largest difference 0.00000 |
| PASS | .gitignore exists | found |
| PASS | .gitignore blocks cache, model weights and .npy files | ok |
| PASS | No photos or cached image arrays would be uploaded | 8 .jpg/.npy files inside the project folder, blocked by .gitignore |

## 2. Test-set results (n = 1,501, scored once)

| Measure | Otsu | U-Net |
|---|---|---|
| Mean Dice | 0.689 [0.674, 0.704] | 0.949 [0.945, 0.952] |
| Median Dice | 0.820 | 0.972 |
| Mean IoU | 0.587 | 0.910 |
| Failures (Dice < 0.5) | 282 (18.8%) | 7 (0.5%) |
| Dice below 0.8 | 657 | 51 |
| Dice below 0.9 | 1284 | 180 |
| Worst image | 0.000 | 0.040 |

U-Net minus Otsu, paired by image: **0.260 [0.245, 0.274]**, Wilcoxon signed-rank p = 4.8e-242. U-Net was better on 98.5% of images and worse on 1.5%.

### By diagnosis (U-Net)

| Diagnosis | n | Mean Dice [95% CI] | Failures | Otsu | Note |
|---|---|---|---|---|---|
| Basal cell carcinoma | 78 | 0.851 [0.818, 0.881] | 2 | 0.442 |  |
| Solar or actinic keratosis | 19 | 0.879 [0.792, 0.933] | 1 | 0.532 | too few images to be sure |
| Squamous cell carcinoma, NOS | 30 | 0.912 [0.881, 0.935] | 0 | 0.481 |  |
| Pigmented benign keratosis | 165 | 0.928 [0.907, 0.944] | 3 | 0.619 |  |
| Dermatofibroma | 16 | 0.934 [0.914, 0.953] | 0 | 0.553 | too few images to be sure |
| unknown | 22 | 0.938 [0.914, 0.958] | 0 | 0.664 | too few images to be sure |
| Melanoma, NOS | 166 | 0.950 [0.940, 0.959] | 1 | 0.653 |  |
| Nevus | 1005 | 0.962 [0.960, 0.965] | 0 | 0.738 |  |

### By lesion size and position (U-Net)

| Group | n | Mean Dice | Failures |
|---|---|---|---|
| Lesion size: smallest 20% | 301 | 0.944 | 1 |
| Lesion size: small | 300 | 0.951 | 2 |
| Lesion size: middle | 300 | 0.952 | 1 |
| Lesion size: large | 300 | 0.952 | 1 |
| Lesion size: largest 20% | 300 | 0.944 | 2 |
| Lesion inside the photo | 1275 | 0.951 | 4 |
| Lesion touches the photo edge | 226 | 0.937 | 3 |

### The failures

Every test image where U-Net scored below 0.5 (at least the 5 worst). Look at these photos yourself before writing about them:

| Image | Diagnosis | U-Net Dice | Otsu Dice | Lesion area |
|---|---|---|---|---|
| ISIC_0031218 | Pigmented benign keratosis | 0.040 | 0.036 | 52.1% |
| ISIC_0026249 | Pigmented benign keratosis | 0.043 | 0.264 | 59.8% |
| ISIC_0026829 | Basal cell carcinoma | 0.208 | 0.000 | 15.3% |
| ISIC_0024511 | Solar or actinic keratosis | 0.209 | 0.000 | 42.4% |
| ISIC_0029455 | Pigmented benign keratosis | 0.267 | 0.000 | 1.2% |
| ISIC_0025195 | Melanoma, NOS | 0.353 | 0.850 | 13.4% |
| ISIC_0032290 | Basal cell carcinoma | 0.362 | 0.467 | 27.5% |

## 3. Training

Best validation Dice 0.949 at epoch 24 of 25. Last epoch: 0.949. Validation Dice had levelled off, so longer training is unlikely to help much.
Total training time: 3.2 h (some epochs were slowed by the Mac sleeping).

## 4. What is proven

- On 1,501 held-out images from lesions never seen in training, U-Net outlines lesions far more accurately than Otsu: mean Dice 0.949 vs 0.689, and the gap is clearly real (confidence interval 0.245 to 0.274, never near 0).
- The split has no leakage: no lesion appears in two splits.
- Validation and test agree (0.949 vs 0.949), so the choices made on validation did not over-fit it.
- Seven accuracy ideas were tested on validation and none beat the baseline, so the final model was not cherry-picked (from accuracy_experiments.csv and terminal output).
- fp16 + 224 px input is 1.92x faster at batch 16 with a Dice change inside the pre-set 0.005 rule (from terminal output).
- The C++ port gives identical Dice to Python and is 7.2x faster; OpenMP adds 6.7x on 10 threads (from terminal output).

## 5. What is NOT proven

- **That it works on other hospitals, cameras or populations.** All images come from one dataset (HAM10000). There is no external test set.
- **That it works equally well on all skin tones.** HAM10000 has no skin-tone labels, so this could not be measured.
- **Exact scores for rare lesion types.** Dermatofibroma, Solar or actinic keratosis, unknown have fewer than 30 test images; their confidence intervals are wide.
- **That the model is stable.** It was trained once with one seed. A second training run could score slightly differently.
- **That Dice matches clinical usefulness.** Dice measures agreement with one expert outline, which may itself be imperfect. A Dice of 0.95 can still miss a thin but important edge.
- **Speed on other hardware.** All timings are from one Apple M5 laptop.

## 6. What is missing

- An external test set (for example ISIC 2018 Task 1 or PH2), checked for overlap with HAM10000 first.
- Repeat training with 3-5 seeds, reported as mean ± spread.
- Results by skin tone (needs a dataset with skin-tone labels, such as Fitzpatrick17k for photos).
- A look at the failure photos by someone with clinical training.
- NVIDIA GPU results (CUDA / TensorRT), and Core ML on a supported Python version.
- A C++ version of the U-Net itself (only the Otsu pipeline was ported to C++).

## 7. Why this is not the right model for skin cancer detection

- **It segments; it does not diagnose.** It draws the outline of a lesion. It says nothing about whether the lesion is melanoma, a mole or a keratosis. A melanoma and a harmless mole can get the same perfect outline.
- **To detect cancer you need a classifier** (for example a CNN that outputs a diagnosis and a probability), judged with sensitivity, specificity and AUC, especially for melanoma, where missing a case is the costly mistake.
- **Segmentation can still help that classifier**: cropping to the lesion, or measuring asymmetry, border and size (the A, B and D of the ABCD rule) from the outline. This project is the first step, not the whole system.
- **It is a research prototype, not a medical device.** It has no clinical validation and must not be used on patients.

## 8. Reproduce

`unet_best.pt` SHA-256: `5f69bc4d1b4c263cef4169a77fd5673269c3246497f214cdd9112d7ccfb9876d`

Seed 42 for the split. Python, PyTorch and OpenCV versions: run `pip freeze > requirements.txt` and commit that file.