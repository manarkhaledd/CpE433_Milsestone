# Few-Shot Recognition of Local Grocery Products for Visually Impaired Shoppers in Kuwait

CpE 433 Computer Vision, Fall 2026, Kuwait University. Term project.

**Team:** Manar Khaled, Heshma Awad, Fatemah Alrashed · **Instructor:** Dr. Ahmed Nasrallah

A phone photo of a grocery product is matched to the exact product (brand and flavor) so that its name can be spoken to a visually impaired shopper. Training photos are taken at home; the frozen test set is taken in a store (Co-op B), so the test measures a real home-to-store shift.

## Repository contents

| Path | Content |
|---|---|
| `DATA_CARD.md` | data card (version 1.1) |
| `test_set_files.txt` | frozen test set: every test file with its SHA-256 (CSV text) |
| `TEST_SET_SHA256.txt` | SHA-256 of `test_set_files.txt`: `eefd032178b83ffc21155055d786be887053a5f6c28f5d576b8029e78c913596` |
| `classes.csv` | product codes, English and Arabic names, look-alike groups |
| `notebooks/01_data_check.ipynb` | counts, blur and duplicate checks, label-conflict check, data card numbers, frozen test list |
| `notebooks/02_baselines.ipynb` | baselines and few-shot methods on the validation set, ablation A1 |
| `results/` | outputs of our runs (tables and plots, no photos) |

The photos are not in the repository. They are in the team's shared Google Drive folder `CpE433_Data`:

```
CpE433_Data/
  classes.csv
  home_s1/P1 ... P15/     train      (6 per product)
  home_s2/P1 ... P15/     validation (3 per product)
  coopB/P1  ... P15/      test, frozen (7 per product)
```

## How to run (Google Colab)

1. In Google Drive, add a shortcut to the shared folder `CpE433_Data` in *My Drive*. Put `classes.csv` from this repository in that folder.
2. Open `notebooks/01_data_check.ipynb` in Colab (`File → Upload notebook`) and choose `Runtime → Run all`. Allow Drive access. It writes `CpE433_Results/` next to the data folder, including `splits.csv`, and checks that the test set still matches `TEST_SET_SHA256.txt` (it prints `TEST SET UNCHANGED`). No GPU needed.
3. Open `notebooks/02_baselines.ipynb`, choose `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`. Results go to `CpE433_Results/02_baselines/` and are zipped.

Settings are at the top of each notebook. The seed is fixed (`SEED = 0`); the k-shot ablation repeats the random choice of support photos with seeds 0 to 4. `EVAL_TEST = False`: the test set is not used before the final evaluation.

## Methods

| Code | Method |
|---|---|
| B0-maj | always the most frequent training product |
| B0-hsv | HSV color histogram (8x8x8), nearest training photo by chi-square distance |
| B1-CLIP-zs | CLIP ViT-B/32 zero-shot, 3 text prompts per product, no training photos |
| FS-CLIP-proto / -1NN | frozen CLIP ViT-B/32 image embeddings; nearest class prototype (mean of 6 support photos) / nearest single photo, cosine similarity |
| FS-DINO-proto / -1NN | same with frozen DINOv2 ViT-S/14 embeddings |

## Milestone results (validation set, 46 images, 15 products)

| Method | Top-1 [95% CI] | Top-5 | Macro-F1 [95% CI] | Look-alike acc. |
|---|---|---|---|---|
| B0-maj | 0.065 [0.000, 0.152] | 0.326 | 0.008 [0.000, 0.018] | 0.000 |
| B0-hsv | 0.326 [0.196, 0.457] | 0.478 | 0.203 [0.124, 0.259] | 0.536 |
| B1-CLIP-zs | 0.565 [0.413, 0.696] | 0.913 | 0.471 [0.355, 0.516] | 0.607 |
| FS-CLIP-proto | 1.000 [1.000, 1.000] | 1.000 | 1.000 [0.867, 1.000] | 1.000 |
| FS-CLIP-1NN | 1.000 [1.000, 1.000] | 1.000 | 1.000 [0.867, 1.000] | 1.000 |
| FS-DINO-proto | 0.935 [0.848, 1.000] | 1.000 | 0.915 [0.774, 0.933] | 0.893 |
| FS-DINO-1NN | 0.978 [0.935, 1.000] | 1.000 | 0.979 [0.820, 1.000] | 0.964 |

Ablation A1 (nearest prototype, top-1 on validation, mean ± std over 5 draws): CLIP 0.944 ± 0.030 (k=1), 0.991 ± 0.011 (k=3), 1.000 (k=6); DINOv2 0.830 ± 0.069 (k=1), 0.870 ± 0.036 (k=3), 0.935 (k=6).

Notes: (1) the validation photos were taken in the same home session as the training photos, so these numbers are optimistic; the store test set will be much harder. (2) B1 was run with the first version of `classes.csv`, where nine products had generic names such as "juice" or "milk"; the current file has full names and B1 will be re-run with it. (3) The 95% intervals are bootstrap percentiles over the 46 validation images (1,000 resamples).

## Data and licences

All images are the team's own photos (see `DATA_CARD.md`). Pretrained models: CLIP ViT-B/32 (OpenAI, MIT licence) and DINOv2 ViT-S/14 (Meta, Apache 2.0), loaded from Hugging Face with the `transformers` library.
