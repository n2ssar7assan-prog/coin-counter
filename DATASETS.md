# Datasets

This project ships four image sets and exactly **one real photograph**. The line
between synthetic and real is the most important thing on this page, so it comes
first:

| | Images | Coins | Where it comes from | Real or synthetic |
|---|---|---|---|---|
| Graded test set | 15 | 92 | Rendered by `generate_test_images.py`, seed `1000 + index` | **Synthetic** |
| Stress set | 4 | 15 | Rendered by `generate_test_images.py`, seed `9000 + index` | **Synthetic** |
| Demo inputs | 4 | 18 | Rendered by `generate_test_images.py`, seed `5000 + index` | **Synthetic** |
| Real photograph | 1 | 24 | `skimage.data.coins()`, shipped with scikit-image | **Real** |

**The 23 rendered images were drawn by a program, not photographed.** Each coin
in them is a shaded disc with a rim, an engraved face and a cast shadow, drawn
on a procedural surface under a synthetic lighting field. They are real PNG
files and they contain clearly recognisable coins, but they are not photographs
of real coins on a real table.

**The single real photograph is the out-of-sample evidence.** It is
`data/real_photo/coins_skimage.png`, the coin photograph that ships with
scikit-image and that the course notebooks themselves use. It has real relief,
real shadows and real texture, and it is the only image in the project that was
not produced by our own renderer. Its measured counts are in README section 4.3,
and they are worse than the synthetic numbers, which is exactly why it is there.

Nothing in this project should be described as "tested on a coin dataset" in the
sense of a published annotated dataset. Two of the four sets are our own
renderings, one is a demo folder of the same renderings, and one is a single
photograph.

---

## 1. Graded test set - `test_images/`

**What it is.** Fifteen rendered PNG photographs, 720x540 pixels, containing
clearly visible coins on five different surfaces (paper, wood, fabric, desk mat,
tiles) under five different lighting conditions (even, left-to-right gradient,
spotlight, dim, harsh side light), with three of them shot at a slight camera
angle so the coins are mildly elliptical.

**Size.** 15 images, **92 coins** in total, 1 to 15 coins per image.

**How it was produced.** `generate_test_images.py` renders it from the
`TEST_SPECS` list with seed `1000 + index`, so image 1 uses seed 1000, image 2
uses 1001, and so on. The generator is deterministic: re-running it reproduces
the same pixels and the same ground truth.

**What it is for.** Measuring the three detection methods under controlled,
varied conditions with an exact answer known in advance. The difficulty axis of
each image is deliberate: single coin, separated coins, many coins, touching
coins, overlapping coins, low contrast, small coins, large coins.

| Image | Coins | What it is designed to test |
|---|---|---|
| `test_01_single_coin.png` | 1 | One coin, even lighting, plain paper: the simplest case |
| `test_02_two_separated.png` | 2 | Two separated coins on a left-to-right lighting gradient |
| `test_03_grid_nine.png` | 9 | Nine coins in a 3x3 grid on a dark desk mat |
| `test_04_row_five.png` | 5 | Five coins in a row on wood, uneven lighting, slight camera angle |
| `test_05_scatter_seven.png` | 7 | Seven scattered coins on fabric under a spotlight |
| `test_06_touching_pair.png` | 2 | Two coins about 1 px apart: the mask merges them into one blob |
| `test_07_touching_row_six.png` | 6 | Six coins in a tight row: one long merged blob |
| `test_08_overlapping_pair.png` | 2 | Two coins genuinely overlapping, polished metal, harsh side light |
| `test_09_overlapping_chain.png` | 3 | Three heavily overlapping coins in a chain, low light |
| `test_10_cluster_twelve.png` | 12 | Twelve coins in a loose cluster, several pairs almost touching |
| `test_11_grid_fifteen.png` | 15 | Fifteen coins in a 5x3 grid: the largest count |
| `test_12_four_large.png` | 4 | Four large coins, strong brightness gradient, slight camera angle |
| `test_13_six_dim.png` | 6 | Six coins in dim light: low contrast, soft focus, heavy noise |
| `test_14_spotlight_eight.png` | 8 | Eight coins in a ring under a narrow spotlight, slight camera angle |
| `test_15_mixed_ten.png` | 10 | Ten mixed-size coins, one overlapping pair, harsh side light |

**Ground-truth format.** Two files sit next to the images.

`test_images/test_images_ground_truth.txt` - one line per image, for a human:

```
<file name> | <true number of coins> | <what the image tests>
```

`test_images/test_images_ground_truth.json` - the same information for the
evaluation script, plus the true centre and radius of every coin, which is what
lets `evaluate.py` compute precision and recall instead of only counts:

```json
{
  "test_01_single_coin.png": {
    "count": 1,
    "coins": [{"x": 360.0, "y": 270.0, "radius": 40.0}],
    "note": "One coin, even lighting, plain paper: the simplest case."
  }
}
```

---

## 2. Stress set - `data/stress_images/`

**What it is.** Four rendered photographs chosen to break the pipeline, not to
flatter it. They sit outside the graded 15 on purpose.

**Size.** 4 images, **15 coins**.

**How it was produced.** The same `generate_test_images.py`, from the
`STRESS_SPECS` list, with seed `9000 + index`.

| Image | Coins | What makes it hard |
|---|---|---|
| `stress_01_low_contrast.png` | 3 | Bronze coins on light oak: coin tone and table tone nearly match |
| `stress_02_frame_edge.png` | 5 | Three of the five coins are cut by the frame edge |
| `stress_03_polished.png` | 3 | Polished coins whose specular highlight is brighter than the surface |
| `stress_04_heavy_overlap.png` | 4 | A four-coin chain at 55% overlap: only slivers of three coins are visible |

**Ground-truth format.** `data/stress_images/stress_ground_truth.txt` (the same
pipe-separated format) and `stress_ground_truth.json` (counts, centres, notes).

**Where its results are reported.** README section 4.4. The course method counts
2 of the 4 correctly; the failures are analysed in section 4.6.

---

## 3. Demo inputs - `data/input_images/`

**What it is.** Four rendered photographs that exist so that the command line
and the GUI do something sensible on a fresh checkout, without the user having
to find a photograph first.

**Size.** 4 images, **18 coins**.

**How it was produced.** The same generator, from the `SAMPLE_SPECS` list, with
seed `5000 + index`.

| Image | Coins | Content |
|---|---|---|
| `sample_01_five.png` | 5 | Five coins on paper, even light |
| `sample_02_eight.png` | 8 | Eight coins in a ring on wood |
| `sample_03_touching.png` | 3 | Three touching coins on a dark mat |
| `sample_04_overlap.png` | 2 | Two overlapping coins on fabric |

**Ground-truth format.** None. These are demo inputs, not a measured set, so
they have no ground-truth file and their counts are not part of any accuracy
figure.

---

## 4. Real photograph - `data/real_photo/`

**What it is.** `coins_skimage.png`, the coin photograph that ships with
scikit-image as `skimage.data.coins()`. It is 303x384 pixels, grayscale, with 24
coins on a textured surface, several of them touching. The course notebooks use
this same image in Week 2, Week 5 and Week 11A, which is why it is the natural
real-data check for this project.

**Size.** 1 image, **24 coins**.

**How it was produced.** Copied, not generated: `generate_test_images.py` calls
`skimage.data.coins()` and writes the array to
`data/real_photo/coins_skimage.png` so the project is self-contained. The pixels
are scikit-image's, not ours.

**Ground-truth format.** `data/real_photo/real_photo_ground_truth.json`. It
carries the count (24) and an empty `coins` list, because no per-coin centre list
is published with the image. That means only the count is scored for this image,
and precision and recall are reported as `-` in the results table.

**Where its results are reported.** README section 4.3: the course method counts
23 of 24, blob detection 24, Hough 18.

---

## 5. Regenerating everything

```powershell
python generate_test_images.py
```

This rewrites all four sets and all four ground-truth files. It is deterministic:
the images and the counts come out identical to the ones shipped in the
repository, which is why the recorded results stay valid.

The only dependency is scikit-image for the real photograph; if it is missing,
the generator prints a message and skips that one file, and the rest of the
project still works.

## 6. Using your own photographs

`main.py` accepts any folder:

```powershell
python main.py --input C:\Users\me\Pictures\coins --method contour
```

To score your own folder the way the report does, put a
`<something>_ground_truth.json` next to the images with the same schema as the
test set (a `count` per file, and optionally a `coins` list of centres), and
point `evaluate.py`'s `run_folder()` at it. Any real coin photographs added this
way immediately become better evidence than the rendered set, because they are
out-of-sample in the way that matters.
