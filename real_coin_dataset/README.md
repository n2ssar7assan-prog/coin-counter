---
license: cc-by-4.0
pretty_name: Multi-Camera World Coin Dataset
task_categories:
  - image-classification
tags:
  - coins
  - numismatics
  - multi-view
  - fine-grained
size_categories:
  - n<1K
configs:
  - config_name: default
    data_dir: data
---

# Multi-Camera World Coin Dataset

Photos of about 120 physical coins from Bangladesh, India, Pakistan, Saudi Arabia, Malaysia, the USA, Japan, Korea, Hong Kong, Kuwait, Thailand, Switzerland, the Euro area and others. Each coin was photographed on **both sides** with **three different cameras**. The dataset is organised by *physical coin*, so you can train:

1. **Coin identification**: image → `coin_type` (for example `BANGLADESH_5_TAKA`; see `labels.csv` for the class list)
2. **Side classification**: image → `obverse` / `reverse`
3. **Two-view recognition**: obverse image + reverse image → coin identity

Front and back are **not** separate classes. A coin is one `coin_type`, and the side is its own label.

> **Status: labelled.** Every coin was identified from its photos (country, currency, denomination, year where legible, material, shape). 235 of 246 coin records are identified into **58 coin types**; 11 blurred action-cam records are kept as `UNIDENTIFIED` and left out of the split files.

## Contents

| | |
|---|---|
| Images | 954 (plus 1 excluded non-coin photo) |
| Cameras | DJI action cam (469, 7808×4416, 2 frames per shot) · Nubia phone (242, 3120×4160) · Samsung Galaxy S25 Ultra (243, 4000×3000) |
| Coin records | 246 `coin_id`s after merging (262 before). 80 span two or three cameras; the rest are single-camera records (see *Known limitations*) |
| Processed crops | 954 coin-centred 512×512 JPEGs (automatic circle detection) |

## Classes

| coin_type | coins | usable images |
|---|---|---|
| AUSTRALIA_50_CENT | 1 | 9 |
| BANGLADESH_10_POISHA | 4 | 15 |
| BANGLADESH_1_TAKA | 3 | 24 |
| BANGLADESH_25_POISHA | 10 | 28 |
| BANGLADESH_2_TAKA | 2 | 17 |
| BANGLADESH_50_POISHA | 13 | 40 |
| BANGLADESH_5_POISHA | 4 | 10 |
| BANGLADESH_5_TAKA | 1 | 8 |
| EURO_AREA_20_EURO_CENT | 2 | 6 |
| HONG_KONG_1_DOLLAR | 5 | 20 |
| HONG_KONG_5_DOLLAR | 4 | 16 |
| INDIA_10_RUPEE | 1 | 8 |
| INDIA_1_RUPEE | 7 | 32 |
| INDIA_25_PAISE | 1 | 2 |
| INDIA_2_RUPEE | 5 | 24 |
| INDIA_50_PAISE | 1 | 7 |
| INDIA_5_PAISE | 2 | 4 |
| INDIA_5_RUPEE | 1 | 8 |
| ITALY_10_EURO_CENT | 2 | 4 |
| ITALY_1_EURO_CENT | 1 | 4 |
| ITALY_20_EURO_CENT | 4 | 13 |
| ITALY_5_EURO_CENT | 1 | 8 |
| JAPAN_10_YEN | 3 | 12 |
| JAPAN_1_YEN | 6 | 16 |
| KUWAIT_10_FILS | 11 | 30 |
| MALAYSIA_10_SEN | 1 | 8 |
| MALAYSIA_20_SEN | 9 | 38 |
| MALAYSIA_50_SEN | 2 | 16 |
| PAKISTAN_1-2_RUPEE | 1 | 4 |
| PAKISTAN_1-4_RUPEE | 6 | 15 |
| PAKISTAN_10_PAISA | 16 | 42 |
| PAKISTAN_1_RUPEE | 1 | 8 |
| PAKISTAN_2_PAISA | 1 | 6 |
| PAKISTAN_50_PAISA | 2 | 4 |
| PHILIPPINES_25_SENTIMO | 1 | 4 |
| SAUDI_ARABIA_1_RIYAL | 1 | 4 |
| SAUDI_ARABIA_25_HALALA | 13 | 35 |
| SAUDI_ARABIA_2_RIYAL | 6 | 15 |
| SAUDI_ARABIA_50_HALALA | 13 | 46 |
| SAUDI_ARABIA_5_HALALA | 1 | 7 |
| SINGAPORE_10_CENT | 5 | 14 |
| SINGAPORE_1_DOLLAR | 6 | 17 |
| SINGAPORE_20_CENT | 1 | 4 |
| SINGAPORE_5_CENT | 1 | 2 |
| SOUTH_AFRICA_10_CENT | 1 | 7 |
| SOUTH_AFRICA_5_RAND | 1 | 8 |
| SOUTH_KOREA_100_WON | 1 | 8 |
| SOUTH_KOREA_500_WON | 2 | 16 |
| SWITZERLAND_10_RAPPEN | 4 | 14 |
| SWITZERLAND_5_RAPPEN | 3 | 8 |
| THAILAND_1_BAHT | 16 | 41 |
| THAILAND_5_BAHT | 1 | 8 |
| UNITED_ARAB_EMIRATES_1_DIRHAM | 3 | 15 |
| UNITED_KINGDOM_1_POUND | 1 | 8 |
| UNITED_STATES_10_CENT | 1 | 5 |
| UNITED_STATES_1_CENT | 7 | 26 |
| UNITED_STATES_25_CENT | 7 | 32 |
| UNITED_STATES_5_CENT | 5 | 15 |

## Folder structure

```
raw/COIN_0001/obverse/IMG_0001.jpg      original photos, untouched
raw/COIN_0001/reverse/IMG_0003.jpg
processed/images/IMG_0001.jpg           512x512 coin crop of the same image
processed/metadata.csv                  metadata with file_name -> processed/images
metadata.csv                            metadata with file_name -> raw/...
splits/train.csv  validation.csv  test.csv          strict (leak-free) split
splits_stratified/train.csv  validation.csv  test.csv  class-stratified split
labels.csv                              class list: label_id, coin_type, counts
metadata.jsonl                          one nested JSON record per image (label / capture / provenance)
hf_export/                              Hugging Face imagefolder copy (512x512 crops)
review.html  review/thumbs/             labelling tool
coin_labels.csv                         one row per coin, exported from review.html
tools/make_dataset_files.py             rebuilds metadata + splits from coin_labels.csv
tools/export_hf.py                      writes a Hugging Face "imagefolder" copy
_meta/manifest.json                     build record (source file of every image)
dataset-metadata.json                   Kaggle metadata
```

## Metadata columns

| column | meaning |
|---|---|
| `file_name` | path of the image, relative to the CSV (Hugging Face convention) |
| `coin_id` | physical coin (`COIN_0001` …) |
| `image_id` | unique image id (`IMG_0001` …) |
| `side` | `obverse` or `reverse` |
| `country`, `currency`, `denomination`, `year` | coin labels |
| `coin_type` | class label = country + denomination + currency, e.g. `BANGLADESH_5_TAKA` (year is kept separate). `UNIDENTIFIED` = could not be read |
| `material` | e.g. `steel`, `cupronickel`, `nickel-brass`, `bimetallic` |
| `shape` | `round`, `scalloped`, `square`, `polygonal`, `spanish flower` … |
| `label_status` | `labelled`, `partial` (denomination missing), `needs_check`, `unidentified` |
| `camera` | `action-cam`, `nubia` or `samsung-note` |
| `lookalike_group` | coins that look identical (same design) and could not yet be told apart. Splits never break up a group |
| `link_method` | how the photos from different cameras were linked to one coin: `feature_match+visual`, `visual`, `manual_merge` or `single_camera` |
| `side_verified` | `yes` once a person has reviewed the coin |
| `quality` | `ok`, or `no_coin_detected` (action-cam frame that was empty, blurred or covered by a finger) |
| `source_file` | original file name from the camera |
| `split` | `train` / `validation` / `test`, strict: split by look-alike group, so no physical coin can leak (some classes appear in one split only) |
| `split_stratified` | `train` / `validation` / `test` by coin record inside each class: every test class is also in train. Use for classification benchmarks; a coin shot by two cameras and not linked may appear in two splits |

## How it was built

1. Each action-cam shot has two burst frames. Consecutive shots show side A and then side B of the same coin, and the phone photos follow the same pattern. Repeated shots, single-sided shots and a non-coin photo were found and handled by hand.
2. The coin was found in every photo with a Hough circle detector and cropped to 512×512.
3. The three cameras were linked to the same physical coin with SIFT feature matching plus visual comparison of design, date and wear. Links that could not be made with confidence were **left unlinked** rather than guessed.
4. Splits are made **per look-alike group**, so the same physical coin (and its identical-looking twins) never appears in two splits. Frames with `quality != ok` are left out of the split files.

## Known limitations

- Records were merged across cameras only where year/design made the match certain (16 merges). Other physical coins may still appear under more than one `coin_id`; the strict `split` keeps them together through `lookalike_group`.
- Labels were assigned visually from the photos. Years are filled only where legible (Hijri, Buddhist-era and Japanese era dates converted to AD); `notes` in `coin_labels.csv` records the original date text.
- `raw/` folders are named after the original coin_id; always use `file_name` / `coin_id` from the CSV.
- Obverse/reverse was assigned automatically, so `side_verified = no` until reviewed.
- Action-cam images are softer than the phone images, and some second frames show fingers or motion blur (`quality` column).
- Circle detection can be off on square or scalloped coins; the raw photos are always kept.

## Loading

```python
from datasets import load_dataset
ds = load_dataset("irfanhossainsust/multi-camera-world-coin-dataset")        # after tools/export_hf.py + upload
print(ds["train"][0]["coin_type"])
```

```python
import pandas as pd
meta = pd.read_csv("metadata.csv")
train = pd.read_csv("splits/train.csv")
```

## License and citation

Released under CC BY 4.0 (change the `license` field above if you prefer another license).
Photographed and curated by Md Irfan Hossain, 2026.
