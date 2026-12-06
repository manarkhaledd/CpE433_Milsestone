# Data Card: KW-Grocery-15 v1.1 (December 6, 2026)

CpE 433 Computer Vision, Fall 2026, Kuwait University. Team: Manar Khaled, Heshma Awad, Fatemah Alrashed.

## 1. Summary

241 smartphone photos of 15 packaged grocery products sold in Kuwait, taken by the team. Each photo shows one target product and is labeled with its exact product (brand, flavor or variant). The dataset supports few-shot, single-label product recognition, with a test set taken in a different place (a store) than the training data (home).

## 2. Motivation and task

The project helps visually impaired shoppers identify the exact product they are holding. **Input:** one RGB phone photo of a single product, in hand or on a shelf. **Output:** one of 15 product labels and a confidence score; the system abstains below a threshold. The hardest and most useful case is telling apart look-alike products of the same brand (for example two KDD milks that differ only by flavor).

## 3. Sources and licenses

All 241 images are the team's own photos. No public dataset is used. The photos show retail packaging only; the brands and package designs belong to their owners, and the images are used for coursework only.

## 4. Collection process

| Item | Value |
|---|---|
| Devices (EXIF) | Apple iPhone 17 Pro Max (186 images), Apple iPhone 16 (48), no EXIF (7 JPG files, products P01 and P08, training split) |
| Dates | November 15, 18, 19 and 20, 2026 |
| Home sessions (train, val) | evenings and night of Nov 15, 19 and 20; product placed on a dark table against a light wall, indoor lighting |
| Store sessions (test) | Co-op B, Nov 15 (about 13:10), Nov 18 (about 16:20) and Nov 19 (about 13:25), daytime store lighting; product held in hand in front of the shelf or standing on the shelf among other products |
| Resolution | 4284 x 5712 px (train and test), 3024 x 4032 px (validation), median |
| Format | HEIC (iPhone) and JPG |

Products were chosen to be common in Kuwaiti stores and to include look-alikes: 3 groups with 9 products in total (see section 5). For each product the team took 6 training photos and 3 validation photos at home from different angles, then 7 test photos in the store.

## 5. Composition and statistics

| Code | Product | Look-alike group | Train | Val | Test |
|---|---|---|---|---|---|
| P01 | Nice salted potato chips | | 6 | 3 | 7 |
| P02 | Aquafina bottled water | G3 | 6 | 3 | 7 |
| P03 | Activia berries yogurt | | 6 | 3 | 7 |
| P04 | Almarai orange juice | G1 | 6 | 3 | 7 |
| P05 | Kinder Country chocolate bar | | 6 | 3 | 7 |
| P06 | Arzco mozzarella cheese | | 6 | 3 | 7 |
| P07 | Yan Yan chocolate biscuit sticks | | 6 | 3 | 7 |
| P08 | Almarai grape juice | G1 | 6 | 3 | 6 |
| P09 | KDD banana milk | G2 | 6 | 3 | 7 |
| P10 | KDD chocolate milk | G2 | 6 | 3 | 7 |
| P11 | KDD skimmed milk | G2 | 6 | 4 | 7 |
| P12 | KDD passion fruit juice | | 6 | 3 | 8 |
| P13 | Evian bottled water | G3 | 6 | 3 | 7 |
| P14 | Fiji bottled water | G3 | 6 | 3 | 7 |
| P15 | Volvic bottled water | G3 | 6 | 3 | 7 |
| **Total** | | | **90** | **46** | **105** |

Look-alike groups: **G1** two Almarai juices (same bottle, different flavor), **G2** three KDD milk cartons (same design, different flavor), **G3** four brands of clear bottled water. The classes are almost balanced (6 to 8 test images each), so we report macro-F1 as the primary metric together with top-1 accuracy and per-product results.

Conditions covered: home table with one background, store shelves with many neighboring products, photos in hand and on the shelf, front and side views (on some packages the Arabic side is visible at home and the English side in the store). Not covered: night, outdoor, Android phones, damaged or partly hidden packages.

## 6. Labeling

The label is the product folder (`P01` to `P15`); `classes.csv` maps each code to English and Arabic names, brand, variant and look-alike group. Each photo is saved in its product folder. Labels were checked by notebook `01_data_check.ipynb`, which counts photos per product and split and flags any identical file stored under two products, and by looking at the per-product example grids. This check found one photo saved in two product folders (section 7).

## 7. Preprocessing and cleaning

* HEIC photos are read with `pillow-heif`; EXIF rotation is applied; for the baselines each image is resized to 512 px on the long side, then each model applies its own preprocessing (224 x 224 center crop).
* **Removed:** 1 file. `IMG_2145.HEIC` was saved in both `coopB/P9` and `coopB/P10` (identical bytes); the copy in `P9` was removed.
* **Near-duplicates:** perceptual hash (pHash, Hamming distance <= 4) found no near-duplicate pair of the same product across splits. Consecutive photos of one product inside one split are kept in that split.
* **Blur:** 20 training photos have a Laplacian-variance score below 25% of the median (scores 93 to 146, median of all photos 600). They were kept because they reflect real phone use; they are listed in `results/possibly_blurry.csv` for the failure analysis.
* 0 unreadable files.

## 8. Splits and leakage control

The split unit is the **place and session**, never random images:

| Split | Place | Images | Use |
|---|---|---|---|
| train | home, session 1 | 90 | support photos (prototypes) and training |
| val | home, a few minutes after session 1 | 46 | model selection and threshold |
| test | Co-op B (store) | 105 | final evaluation only, frozen |

Test images come from a different place, background, lighting and hand pose than training images, so it is an out-of-distribution test. No test photo is used for training, prompt design or threshold choice.

**Frozen test set.** `test_set_files.txt` lists every test file with its own SHA-256. Version 1.0 was frozen on November 30, 2026 (106 images, SHA-256 `1b6e7fd9...e645aa`); it contained the duplicated photo described in section 7. Version 1.1, frozen on December 6, 2026 before any model was evaluated on the test set, has **105 images** and SHA-256

`eefd032178b83ffc21155055d786be887053a5f6c28f5d576b8029e78c913596`

**Known weakness of the validation split.** Validation photos were taken in the same home session as the training photos, 0 to 25 minutes later, with the same phone, table and lighting. Validation is therefore much easier than the store test and is close to saturated (100% for CLIP nearest prototype). It is used only for sanity checks and for choosing settings, never to estimate real performance.

## 9. Known gaps and biases

* **Phone and product are confounded.** P13 to P15 (Evian, Fiji, Volvic) were photographed only with the iPhone 16; every other product only with the iPhone 17 Pro Max, in all three splits. A model could separate Aquafina (P02) from the other waters partly by camera characteristics. Android phones are not represented.
* **One home background** (same dark table and wall) for all training photos; a model may rely on background cues that do not exist in the store.
* **Hand and shelf only in the test set:** training photos show the product alone on a table, test photos mostly in a hand in front of a shelf.
* **One store** (Co-op B), daytime only; results may not transfer to other stores, night lighting or outdoor use.
* **Small:** 15 products and 6 support photos each; look-alike results rest on 9 products (63 test images) and have wide confidence intervals.
* Unequal test counts: P08 has 6 and P12 has 8 test photos instead of 7.

## 10. Privacy, consent and ethics

Photos were framed on the product: they show packages, shelves and sometimes a team member's hand. Shoppers and employees were not photographed; if a face is found in the background during the failure analysis, it is blurred before any image is shown. No personal data is stored. The images are not published in the public repository; only file names and hashes are.

## 11. Intended use and limits

Suitable for: research and teaching on few-shot product recognition with a home-to-store distribution shift, and for checking look-alike confusions. Not suitable for: estimating accuracy on products outside these 15, on other stores, on Android phones or at night, or for any safety-critical use (for example allergy decisions) without human confirmation.

## 12. Access and versioning

The images are stored in the team's shared Google Drive folder `CpE433_Data` (`home_s1/`, `home_s2/`, `coopB/`, one folder per product) and are shared with the instructor on request. This card describes **version 1.1 (December 6, 2026)**. File list and hashes: `test_set_files.txt`, `TEST_SET_SHA256.txt`; full manifest: `results/manifest.csv`.
