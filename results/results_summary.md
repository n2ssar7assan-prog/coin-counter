## Test set results (15 images, 92 coins)

| Method | Exact counts | Exact rate | MAE | Count Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Course method (contour) | 15/15 | 100.0% | 0.00 | 100.0% | 98.7% | 98.7% | 98.7% |
| Blob LoG | 13/15 | 86.7% | 0.53 | 91.3% | 91.4% | 96.0% | 92.9% |
| Hough circles | 15/15 | 100.0% | 0.00 | 100.0% | 100.0% | 100.0% | 100.0% |

### Per-image counts

| Image | True | Course method | Blob (LoG) | Hough |
|---|---|---|---|---|
| `test_01_single_coin.png` | 1 | 1 | 1 | 1 |
| `test_02_two_separated.png` | 2 | 2 | 2 | 2 |
| `test_03_grid_nine.png` | 9 | 9 | 9 | 9 |
| `test_04_row_five.png` | 5 | 5 | 12 + | 5 |
| `test_05_scatter_seven.png` | 7 | 7 | 7 | 7 |
| `test_06_touching_pair.png` | 2 | 2 | 2 | 2 |
| `test_07_touching_row_six.png` | 6 | 6 | 6 | 6 |
| `test_08_overlapping_pair.png` | 2 | 2 | 2 | 2 |
| `test_09_overlapping_chain.png` | 3 | 3 | 3 | 3 |
| `test_10_cluster_twelve.png` | 12 | 12 | 12 | 12 |
| `test_11_grid_fifteen.png` | 15 | 15 | 15 | 15 |
| `test_12_four_large.png` | 4 | 4 | 4 | 4 |
| `test_13_six_dim.png` | 6 | 6 | 6 | 6 |
| `test_14_spotlight_eight.png` | 8 | 8 | 9 + | 8 |
| `test_15_mixed_ten.png` | 10 | 10 | 10 | 10 |

`+` over-count, `-` under-count.

## Stress set (deliberately hard, outside the graded set)

| Method | Exact counts | Exact rate | MAE | Count Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Course method (contour) | 2/4 | 50.0% | 1.50 | 60.0% | 75.0% | 60.0% | 64.3% |
| Blob LoG | 2/4 | 50.0% | 4.00 | -6.7% | 64.2% | 88.8% | 68.8% |
| Hough circles | 4/4 | 100.0% | 0.00 | 100.0% | 100.0% | 100.0% | 100.0% |

### Per-image counts (stress)

| Image | True | Course method | Blob (LoG) | Hough |
|---|---|---|---|---|
| `stress_01_low_contrast.png` | 3 | 0 - | 18 + | 3 |
| `stress_02_frame_edge.png` | 5 | 2 - | 5 | 5 |
| `stress_03_polished.png` | 3 | 3 | 3 | 3 |
| `stress_04_heavy_overlap.png` | 4 | 4 | 5 + | 4 |

`+` over-count, `-` under-count.

## Real photograph (scikit-image `data.coins()`, 24 coins)

| Method | Exact counts | Exact rate | MAE | Count Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Course method (contour) | 0/1 | 0.0% | 1.00 | 95.8% | - | - | - |
| Blob LoG | 1/1 | 100.0% | 0.00 | 100.0% | - | - | - |
| Hough circles | 0/1 | 0.0% | 6.00 | 75.0% | - | - | - |

### Per-image counts (real photo)

| Image | True | Course method | Blob (LoG) | Hough |
|---|---|---|---|---|
| `coins_skimage.png` | 24 | 23 - | 24 | 18 - |

`+` over-count, `-` under-count.

## Ablation: what each stage contributes

| Variant | Exact counts | MAE | Count Accuracy |
|---|---|---|---|
| full pipeline | 15/15 | 0.00 | 100.0% |
| no distance-transform split | 12/15 | 0.33 | 94.6% |
| no illumination flattening | 7/15 | 1.93 | 68.5% |
| no morphology | 8/15 | 1.00 | 83.7% |
| fixed threshold 120 | 12/15 | 0.40 | 93.5% |
| adaptive threshold | 8/15 | 2.67 | 56.5% |
| no shape filters (area only) | 13/15 | 0.20 | 96.7% |

### Evaluation metric

Count Accuracy = (1 - total absolute counting error / total ground-truth coins) percent.
This is a counting-specific metric, not conventional classification accuracy. It can be negative when total counting error exceeds the total number of ground-truth coins.
MAE = mean absolute counting error per image.

