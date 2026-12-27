# Coin Detection and Counting System Using Classical Image Processing Techniques

A Computer Vision course project that detects and counts coins in a photograph
using only classical image processing: no deep learning, no pre-trained model,
no cloud service. The whole pipeline is thresholding, morphology, contours,
shape descriptors, the distance transform and image moments, plus two
comparison methods (multi-scale blob detection and the Hough circle transform).

**Course:** Computer Vision
**Student:** Hassan Ahmed
**Language and libraries:** Python 3, OpenCV, NumPy, scikit-image
**Entry points:** `main.py` (command line), `app.py` (Tkinter window)
**Structure:** one folder per team member under `team_members/`; see
[TEAM_CONTRIBUTIONS.md](TEAM_CONTRIBUTIONS.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

The project is organised so that the five sections below match the five
criteria of the official evaluation rubric, in the same order, with the same
weights.

| Rubric criterion | Marks | Section |
|---|---|---|
| Project idea and problem definition | 1 | [Section 1](#1-project-idea-and-problem-definition-1-mark) |
| Data collection and preprocessing | 1.5 | [Section 2](#2-data-collection-and-preprocessing-15-marks) |
| Implementation of Computer Vision techniques | 3 | [Section 3](#3-computer-vision-techniques-and-why-each-one-was-chosen-3-marks) |
| Results and evaluation | 1.5 | [Section 4](#4-results-and-evaluation-15-marks) |
| Teamwork (collaboration and task distribution) | 3 | [Section 5](#5-teamwork-and-task-distribution-3-marks) |

Installation, the Windows 11 run instructions and the limitations are after the
five sections.

---

## 1. Project idea and problem definition (1 mark)

### 1.1 The problem

Counting a pile of coins by eye is slow and error-prone, and the same problem
appears in many real inspection tasks: counting pills on a tray, seeds on a
plate, components on a conveyor. The specific problem here is: **given one
photograph that contains an unknown number of coins on an unknown surface,
report how many coins there are and where each one is.**

Three things make the problem non-trivial:

1. **Lighting is not uniform.** A lamp on one side, a shadow, or a bright window
   makes one global threshold work on one half of the image and fail on the
   other.
2. **Coins touch and overlap.** Two touching coins produce one connected white
   region after thresholding, so counting connected components undercounts.
3. **Coins are not featureless discs.** A polished coin has a bright specular
   highlight, an engraved face and a raised rim, all of which disturb the mask.

### 1.2 Objectives

1. Build a complete, runnable pipeline that takes an image (or a folder of
   images) and reports the number of coins and their positions.
2. Use the techniques actually taught in this course as the main method, and
   justify every technique that is not from the course.
3. Measure the system honestly on a test set with known ground truth, including
   the images where it fails, and explain each failure.
4. Provide a graphical interface so the system can be demonstrated live.
5. Document the work so that every design decision can be defended in a viva.

### 1.3 Proposed solution

A five-stage pipeline:

```
image  ->  preprocessing  ->  edge detection  ->  coin detection  ->  counting  ->  visualisation
```

* **Preprocessing** converts the photograph into a clean binary mask where each
  coin is a white blob (grayscale, illumination flattening, Gaussian blur, Otsu
  or adaptive threshold, morphological opening and closing, hole filling).
* **Edge detection** produces a Canny edge map. It is used as a sanity check on
  the mask boundary, as the "edge detection" stage the brief asked for, and as
  the basis of an alternative segmentation path.
* **Coin detection** finds individual coins. Three methods are implemented:
  the course method (contours + shape filters + distance-transform splitting),
  multi-scale Laplacian-of-Gaussian blob detection, and the Hough circle
  transform.
* **Counting** removes duplicate detections, counts, and compares the count
  with the ground truth to compute the accuracy figures.
* **Visualisation** draws a numbered circle on every detected coin, and builds
  the before/after panels used in this report.

### 1.4 Scope

In scope: still photographs, coins of roughly circular shape, counts from 1 to
about 20 per image, a fixed camera looking at the scene from above or at a
slight angle.

Out of scope: video and tracking, coin denomination recognition (recognising
that a coin is 1 pound rather than 50 piastres), coins that are heavily
occluded or stacked in a pile, and any form of deep learning.

---

## 2. Data collection and preprocessing (1.5 marks)

### 2.1 The dataset

**Every image set is documented in detail, with its origin, size, ground-truth
format and the synthetic-versus-real distinction stated up front, in
[DATASETS.md](DATASETS.md).** The summary is below.

The project uses three image groups.

**A. The graded test set: 15 images, 92 coins** (`test_images/`).
Each image is a real PNG file of 720x540 pixels containing clearly visible
coins, and every image has a different arrangement, count, surface and lighting
condition. The images are synthesised by `generate_test_images.py`, which draws
each coin as a shaded disc with a raised rim, an engraved face and a cast
shadow, on a procedural surface (paper, wood, fabric, desk mat, tiles), then
applies a lighting field, sensor noise and an optional slight camera-angle
warp. The reason for generating rather than collecting is **exact ground
truth**: the generator knows how many coins it drew and where each centre is,
so the evaluation in Section 4 compares against a known answer instead of
against a guess. The generator is seeded, so the same 15 images can be
regenerated byte-for-byte.

**B. The real photograph** (`data/real_photo/coins_skimage.png`).
The coin photograph that ships with scikit-image and is used in the course
notebooks (`skimage.data.coins()`, 303x384 pixels, 24 coins, several touching).
This is genuine photographic data with real texture, real relief and real
shadows, and it is the only out-of-sample image in the project. Only the count
(24) is scored, because no per-coin centre list is published with it.

**C. The stress set: 4 images** (`data/stress_images/`).
Deliberately hard cases that sit outside the graded 15: bronze coins on
light oak (coin tone and table tone nearly equal), coins cut by the frame
edge, polished coins whose specular highlight is brighter than the surface,
and a four-coin chain at 55% overlap. Their purpose is to show where the
method breaks, which is more informative than another easy success.

### 2.2 The 15 test images

The full machine-readable list is `test_images/test_images_ground_truth.txt`
(and the same information with coin centres in
`test_images/test_images_ground_truth.json`).

| Image | Coins | What it tests |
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

Four extra demo photographs live in `data/input_images/` so that the command line
works out of the box on a fresh clone.

### 2.3 Preprocessing operations and why each one is there

Every operation below is from the Week 2 and Week 5 notebooks.

| Step | Operation | Why it is needed | Course source |
|---|---|---|---|
| 1 | Colour to grayscale | Thresholding, morphology and moments all work on one channel; colour adds no information for a metal disc on a surface | Week 2 (channels, bit depth) |
| 2 | Illumination flattening | Divide the image by a heavily blurred copy of itself. The blur estimates the lighting, the division is a point operation, so a shadow no longer pushes one side of the photo across the threshold | Week 2 (Gaussian blur, point operations) |
| 3 | Gaussian blur, 5x5 | Removes sensor noise and paper texture before differentiation and thresholding. A median filter is offered instead for salt-and-pepper noise | Week 2 (convolution, median filter) |
| 4 | Otsu threshold | Chooses one global threshold from the histogram by maximising the separation between the dark and bright classes. No hand-tuned constant | Week 2 |
| 5 | Adaptive Gaussian threshold (alternative) | One threshold per pixel from the local weighted mean, so a slowly varying light gradient is handled locally | Week 5 |
| 6 | Opening, elliptical 5x5 | Deletes white specks smaller than the kernel (dust, paper fibres) without shrinking the coins | Week 2, Week 5 |
| 7 | Closing, elliptical 9x9 | Repairs small dark gaps inside a coin, including part of the specular highlight, and reconnects a broken rim | Week 2, Week 5 |
| 8 | Hole filling | A coin with a dark engraved face can threshold as a ring. Filling the enclosed background with `findContours` + `drawContours(..., FILLED)` restores the solid disc | Week 5 (hole filling) |
| 9 | Border-object removal | A coin cut in half by the frame is not a countable coin, and it corrupts the area statistics. Components touching the border are dropped | Week 5 (connected components) |
| 10 | Polarity check | If the coins are dark on a bright table, the mask comes out inverted. The image border is almost always background, so a mostly-white border means "invert the mask" | Week 2 (point operations) |

The figure below is a real run, not an illustration: grayscale, flattened,
blurred, Otsu mask, and the cleaned mask after morphology and hole filling.

![Preprocessing stages](results/figures/stages_test_05_scatter_seven.png)

Two details worth defending in a viva:

* **Why flatten the illumination before Otsu instead of just using adaptive
  thresholding?** The ablation in Section 4.5 answers this with numbers: the
  same pipeline with adaptive thresholding scores 56.5% and without flattening
  68.5%, against 100% with both. Otsu on a flattened image produces solid,
  compact blobs, which is exactly what the area and solidity filters need;
  adaptive thresholding produces ragged boundaries that lose solidity.
* **Why an ellipse and not a square?** The Week 2 notebook shows that a
  rectangular element expands corners strongly. Coins are round, so an
  elliptical element changes the mask in the same directions as the object.

---

## 3. Computer vision techniques and why each one was chosen (3 marks)

The rule for this project was: **the main method uses only what the course
taught**. Section 3.10 explains the single exception (the Hough transform) and
why it is there.

### 3.1 The pipeline in one picture

```
                    +-----------------------------+
  image  ---------> | preprocessing (Section 3.2) | ---> clean binary mask
                    +-----------------------------+
                                  |
                                  +--> findContours --> area filter --> convex hull
                                  |        |                            (solidity)
                                  |        +--> circularity from perimeter
                                  |        |
                                  |        +--> distance transform --> local maxima
                                  |             (splits touching coins)
                                  |
                                  +--> moments --> centroid of each coin

  edges (Canny) ---------------------> boundary sanity check + alternative mask
```

### 3.2 Grayscale, blur and point operations (Week 2)

**What it does.** `cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)` collapses the three
channels to one intensity per pixel. `cv2.GaussianBlur(image, (5,5), 0)` replaces
each pixel by a weighted average of its neighbours, where the weights follow a
2D Gaussian, so nearby pixels count more than distant ones. The kernel size
must be odd so the kernel has a centre; sigma 0 lets OpenCV derive sigma from
the kernel size.

**Parameters and why these values.**

| Parameter | Value | Reason |
|---|---|---|
| Gaussian kernel | 5x5 | Large enough to remove sensor noise and paper fibres, small enough not to erase a coin rim. A 9x9 or 11x11 kernel visibly rounds the rims and costs accuracy |
| Median alternative | 5x5 | Used when the noise is salt-and-pepper, because the median rejects outliers instead of averaging them in |

**Why not something else.** A sharpening kernel or histogram equalisation were
rejected: both amplify noise, and equalisation changes the histogram that Otsu
depends on.

### 3.3 Thresholding: Otsu, adaptive, and the fixed threshold (Week 2 and Week 5)

**Otsu's method.** For every candidate threshold `t`, the pixels are split into
two classes. Otsu computes the between-class variance and keeps the `t` that
maximises it, which is the same as minimising the variance inside each class.
The result is one global threshold, chosen from the histogram, with no
hand-tuned constant.

`cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)` returns both
the chosen threshold and the mask. Otsu assumes the histogram is roughly
bimodal (coins and background), which is true after the illumination has been
flattened.

**Adaptive Gaussian thresholding.** Each pixel is compared with a
Gaussian-weighted mean of its own neighbourhood minus a constant `C`:

```
T(x, y) = gaussian_mean(x, y) - C
```

so a shadow on one side of the image no longer matters. `block_size` (51 in the
default configuration) controls how much neighbourhood is used and must be an
odd number larger than 1; `C = -10` raises the local threshold slightly, which
keeps a coin's darker interior inside the mask.

**Fixed threshold.** `cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY)` is kept
only as a comparison in the ablation. It is the technique the course warns
about: one number cannot survive a change of lighting.

**Which one is the default, and why.** Otsu on the flattened image. The
ablation (Section 4.5) shows it is the best of the three on this data, and it
has no per-image parameter to tune, which matters for a system that is supposed
to run unattended on a folder of photographs.

### 3.4 Morphology: opening, closing and the structuring element (Week 2 and Week 5)

**Opening** = erosion then dilation. It removes white details smaller than the
structuring element and keeps larger objects at roughly their original size.
Here it deletes dust and paper fibres that survived the threshold.

**Closing** = dilation then erosion. It fills dark gaps smaller than the
element. Here it repairs the dark engraving inside a coin and the thin break a
specular highlight can cut into the rim.

**Structuring element.** `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))`.
The shape matters: a rectangle expands corners, a cross acts only horizontally
and vertically, an ellipse matches a round object. The size matters more - the
kernel must be larger than the defect it should remove and smaller than the
feature it must preserve. The defaults are 5x5 for opening (small defects) and
9x9 for closing (the highlight gap is wider than the dust).

**Why not a hit-or-miss transform or skeletonisation?** Both were studied in
Week 5 and both are the wrong tool here. Hit-or-miss detects an exact
foreground/background pattern at a fixed orientation, which is useful for
endpoints and corners, not for counting discs. Skeletonisation reduces each
coin to a dot, which throws away the area that the area filter needs.

### 3.5 Contours, area, convex hull and solidity (Week 5)

**`cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`** traces
the outer boundary of every white region. `RETR_EXTERNAL` keeps only the outer
contour of each blob, which is what a coin is; `CHAIN_APPROX_SIMPLE` stores only
the endpoints of straight runs instead of every boundary pixel.

**`cv2.contourArea`** gives the area in pixels. Two limits are applied, both as
a fraction of the image area so they do not depend on resolution:

| Filter | Default | Rejects |
|---|---|---|
| Minimum area | 0.04% of the image | Noise blobs, single bright pixels |
| Maximum area | 20% of the image | A huge region that is clearly not one coin |

**Convex hull and solidity.** The convex hull is the smallest convex region
containing the contour. `solidity = contourArea / hullArea` measures how much
the shape bends inwards:

* a full disc has solidity close to 1.0;
* a crescent (two overlapping coins, or a coin with a bite taken out of it) has
  solidity well below 1.0;
* a row of touching coins has solidity around 0.6.

This is the single most useful descriptor in the project, because it is what
detects "this blob is not one coin".

**Circularity** = `4 * pi * area / perimeter^2`. It is 1.0 for a perfect circle
and falls towards 0 for elongated or ragged shapes. It catches blobs that are
convex but not round, such as the long thin highlight that sometimes survives
on a polished coin.

**Defaults:** solidity >= 0.86, circularity >= 0.55. The values come from the
measured distribution on the test set, and the ablation shows what happens when
the filters are switched off (96.7% instead of 100%: two images over-count
because a shadow is accepted as a coin).

### 3.6 The distance transform and local maxima: splitting touching coins (Week 5)

This is the part of the course method that makes touching and overlapping coins
countable, and it is worth explaining slowly.

`cv2.distanceTransform(mask, cv2.DIST_L2, 5)` replaces every foreground pixel
with its Euclidean distance to the nearest background pixel. Inside a disc of
radius `r`, the centre has distance `r` and the rim has distance 0. The map is
therefore a cone whose peak sits on the centre of each coin.

Two touching coins form one connected blob, but the distance map still has
**two peaks**, one at each coin centre, joined by a low saddle at the contact
point. So:

1. Compute the distance transform of the blob.
2. Find the local maxima with the course's own trick: dilate the distance map
   with an elliptical kernel of about one coin radius, and keep the pixels that
   equal the dilated value. A pixel that is the maximum of its neighbourhood
   survives.
3. Label the surviving peaks with `connectedComponentsWithStats` and merge any
   two peaks closer than about one radius (they describe the same coin).
4. Each surviving peak is one coin.

**How the coin radius is estimated.** From the 99.5th percentile of the
distance map itself. This is deliberately *not* the median contour area,
because as soon as several coins touch, the median is computed over merged
blobs and comes out much too large. The distance transform does not have that
problem: its value at a coin centre is that coin's radius whether the coin is
alone or touching a neighbour.

**When the split is attempted.** Only for a blob that is either concave
(solidity below 0.94) or clearly larger than one coin (area above 1.45 times
the area of a coin of the estimated radius). A clean, separate coin is never
sent through the splitter, so the splitter cannot invent extra coins on an easy
image.

**Why not the watershed transform?** Watershed is the textbook way to separate
touching objects, but it is not in the course sections, and it needs the same
distance map and the same markers as a starting point. The peak-finding above
uses only dilation, thresholding, connected components and the distance
transform - all taught - so it delivers the same result without adding an
outside algorithm.

### 3.7 Image moments for the centroid (Week 11A)

For a binary mask, the raw moment of order `(p, q)` is

```
M_pq = sum over pixels of  x^p * y^q * I(x, y)
```

* `M00` is the number of foreground pixels, that is, the area.
* `M10` and `M01` are the sums of the x and y coordinates.
* The centroid is `(M10/M00, M01/M00)`.

`cv2.moments(contour)` computes these for a contour. The centroid is what the
program draws and numbers, and it is what the evaluation uses to decide whether
a detection matches a real coin. The second-order central moments
(`mu20`, `mu02`, `mu11`) also give an orientation, but the Week 11A notebook
makes the point that a disc has `mu20` almost equal to `mu02`, so the angle is
unstable for a round object. The project therefore computes the centroid and
deliberately does not report an orientation per coin.

### 3.8 Multi-scale blob detection with `blob_log` (Week 11A)

**What it does.** The Laplacian of Gaussian responds strongly at the centre of
a spot whose size matches the blur scale. `blob_log` blurs the image at several
scales between `min_sigma` and `max_sigma`, applies the Laplacian at each, and
keeps the local maxima across both space and scale. It returns one row per
blob: `(row, column, sigma)`, with radius approximately `sqrt(2) * sigma`.

**Parameters.**

| Parameter | Value | Reason |
|---|---|---|
| `min_sigma`, `max_sigma` | derived from the estimated coin radius, +/- 55%, divided by `sqrt(2)` | The scale range must contain the real coin radius or the detector either misses the coins or finds their engraved details |
| `num_sigma` | 10 | Enough scales to resolve the radius, few enough to stay fast |
| `threshold` | 0.06 | On a 0-1 normalised image; lower values admit shadow edges |
| `overlap` | 0.5 | Two blobs overlapping by more than half are the same coin |

**Polarity.** `blob_log` looks for bright spots on a dark background, so the
image and its inverse are both processed and the result with the stronger
inside-minus-surround contrast is kept. This is what makes the method work on
both a dark coin on white paper and a bright coin on a dark mat.

**Why it is the second method.** It is the only method in the project that is
scale-aware, so it handles touching coins without any special case, and it is
literally the example in the Week 11A notebook, which demonstrates `blob_log`,
`blob_dog` and `blob_doh` on a coin photograph.

**Why it is not the main method.** It has no notion of "this is a coin": a
shadow, a printed mark or a strong highlight can be a blob. On the stress set it
over-counts badly (18 blobs for 3 low-contrast coins). The course method's
shape filters are what stop that.

### 3.9 Edge detection: Sobel, Prewitt and Canny (edge-detection lab)

**Sobel** convolves the image with two 3x3 kernels, one for the horizontal
derivative and one for the vertical, giving `Gx` and `Gy`. The centre row or
column has weight 2, which adds a little smoothing. `G = sqrt(Gx^2 + Gy^2)` is
the edge strength and `atan2(Gy, Gx)` the edge direction.

**Prewitt** uses the same idea with equal weights. OpenCV has no Prewitt
function, so the kernels are written by hand and applied with `cv2.filter2D`,
exactly as in the notebook.

**Canny** is the complete detector: Gaussian smoothing, Sobel gradients,
non-maximum suppression (thin the ridge to one pixel), double threshold (strong
and weak edges), and hysteresis (keep a weak edge only if it connects to a
strong one). The implementation calls
`cv2.Canny(gray, low, high, apertureSize=3, L2gradient=True)`.

**How the project uses edges.**

1. The edge map is displayed as the "edge detection" stage of the pipeline.
2. `boundary_agreement` samples 72 points on a detected circle and measures how
   many of them land on a Canny edge. A real coin rim scores high; a shadow
   that happens to be round scores low. This is available as a diagnostic.
3. `edges.edge_mask` closes a Canny edge map and fills the enclosed regions,
   which is an alternative segmentation path for an image whose histogram is
   not bimodal.

**Why edges are not the primary segmentation.** Canny gives a thin, broken
outline, not a filled region. The Week 5 notebook warns about exactly this.
Closing and filling can turn the outline into a region, but on a textured
surface the edge map contains the texture as well, and the filled mask then
merges neighbouring coins. Thresholding produces a region directly, which is
why it is the primary path.

### 3.10 The Hough circle transform (not in the course, added on request)

**What it does.** Every edge pixel votes for all the circle centres that could
have produced it. With a known radius the vote is a circle in parameter space;
with an unknown radius the accumulator is three-dimensional `(x, y, r)`. Peaks
in the accumulator are the detected circles. `cv2.HOUGH_GRADIENT` is the
gradient-based variant that uses the edge direction to vote along a line
instead of a full circle, which is much cheaper.

**Parameters.**

| Parameter | Value | Reason |
|---|---|---|
| `dp` | 1.0 | Accumulator resolution. 1.0 means the accumulator has the same resolution as the image; 1.2 was measurably worse here because it loses the exact centre |
| `minDist` | 1.1 x estimated radius | Two centres closer than this are merged. Too small and one coin produces several circles |
| `param1` | 120 | Canny high threshold used internally |
| `param2` | 32 | Accumulator threshold: lower finds more circles and more false ones |
| `minRadius`, `maxRadius` | estimated radius +/- 55% | Keeps the search inside the plausible coin size |

**Why it is in the project.** The project brief asked for the Hough circle
transform explicitly. It is **the one technique in this project that the course
sections do not cover**, so it is implemented as a third, selectable mode, and
it is never the default. The comparison is also useful material for the results
section: Hough is the method that copes best with the hard stress cases, and the
worst on the real photograph, which is a genuinely interesting result
(Section 4).

**Why it is not the main method.** It is not in the course material, and it has
three practical weaknesses visible in the results: it needs a radius range, it
collapses when `param2` is too low (54 circles for 2 coins in an early run), and
it silently loses coins when the rim is faint.

### 3.11 Techniques from Week 9 that were deliberately not used

**Chain code** stores a boundary as a sequence of directions. It is a compact
shape description and could be used to reject non-circular blobs by the
distribution of its direction codes, but it is a much heavier way to answer the
same question that circularity answers in one line. **GLCM** describes texture,
which is the right tool for separating grass from brick and the wrong tool for
counting discs on an arbitrary surface: the texture here belongs to the
background, which changes from image to image. Both are listed in
"Possible improvements" as extensions rather than being forced into the
pipeline.

---

## 4. Results and evaluation (1.5 marks)

### 4.1 How the system was measured

Every number below comes from `evaluate.py`, which runs the three methods on
every image and writes `results/results_per_image.csv`,
`results/results_summary.md`, `results/ablation.csv` and the figures in
`results/figures/`. Nothing in this section is estimated or typed by hand.

**Metrics.**

* **Exact count** - the predicted number of coins equals the true number.
* **MAE** - mean absolute error of the count per image.
* **Accuracy** - `1 - sum(|predicted - true|) / sum(true)`, so a method that
  misses two coins out of 92 loses about 2%. When a method over-counts heavily
  this value can go negative (blob detection on the stress set predicts 18 coins
  for 3), which is reported as it is rather than clipped.
* **Precision, recall and F1** - a detection is a true positive when its centre
  is within half a coin radius of an unmatched true centre (greedy one-to-one
  matching). These are computed only for the images whose true centres are
  known, that is the generated sets.

**Test conditions.** Python 3.10, OpenCV 5.1.0, scikit-image 0.25.2,
NumPy 2.2.6, CPU only. Measured on a 720x540 image with 15 coins: 0.01 s for
the course method, 1.0 s for blob detection (it convolves the image at ten
scales) and 0.01 s for Hough.

### 4.2 Results on the 15-image test set

| Method | Exact counts | Exact rate | MAE | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Course method (contour) | 15/15 | 100.0% | 0.00 | 100.0% | 98.7% | 98.7% | 98.7% |
| Blob LoG | 13/15 | 86.7% | 0.53 | 91.3% | 91.4% | 96.0% | 92.9% |
| Hough circles | 15/15 | 100.0% | 0.00 | 100.0% | 100.0% | 100.0% | 100.0% |

Per-image counts (`*` over-count, `†` under-count):

| Image | True | Course method | Blob (LoG) | Hough |
|---|---|---|---|---|
| `test_01_single_coin.png` | 1 | 1 | 1 | 1 |
| `test_02_two_separated.png` | 2 | 2 | 2 | 2 |
| `test_03_grid_nine.png` | 9 | 9 | 9 | 9 |
| `test_04_row_five.png` | 5 | 5 | 12 * | 5 |
| `test_05_scatter_seven.png` | 7 | 7 | 7 | 7 |
| `test_06_touching_pair.png` | 2 | 2 | 2 | 2 |
| `test_07_touching_row_six.png` | 6 | 6 | 6 | 6 |
| `test_08_overlapping_pair.png` | 2 | 2 | 2 | 2 |
| `test_09_overlapping_chain.png` | 3 | 3 | 3 | 3 |
| `test_10_cluster_twelve.png` | 12 | 12 | 12 | 12 |
| `test_11_grid_fifteen.png` | 15 | 15 | 15 | 15 |
| `test_12_four_large.png` | 4 | 4 | 4 | 4 |
| `test_13_six_dim.png` | 6 | 6 | 6 | 6 |
| `test_14_spotlight_eight.png` | 8 | 8 | 9 * | 8 |
| `test_15_mixed_ten.png` | 10 | 10 | 10 | 10 |

**Reading this honestly.** The course method and Hough both recover every count
on these 15 images, and that is a weaker result than it looks, for two reasons
that are stated plainly rather than hidden:

1. **The test set is in-sample.** The thresholds, kernel sizes and split rules
   were chosen while looking at these same images. A perfect score here means
   "the parameters fit the set", not "the method generalises".
2. **The set is synthetic.** The coins are shaded discs, not real metal with
   relief and tarnish, so the segmentation problem is easier than a real
   photograph.

The evidence that the system is not simply lucky is in Sections 4.3 and 4.4,
which are out-of-sample: the real photograph and the stress set. The honest
summary of the project is **not** "100% accuracy". It is: *on this test set the
course method counts every image correctly; on a real coin photograph it misses
one coin in 24; on deliberately hard images it fails two of four.*

### 4.3 The real photograph (out-of-sample)

`data/real_photo/coins_skimage.png` is the coin photograph used in the course
notebooks: 24 coins, real relief, real shadows, several coins touching.

| Method | Predicted | True | Error |
|---|---|---|---|
| Course method (contour) | 23 | 24 | -1 |
| Blob LoG | 24 | 24 | 0 |
| Hough circles | 18 | 24 | -6 |

![Method comparison on the real photograph](results/figures/real_photo_methods.png)

What the three methods do differently here:

* The **course method** misses one coin in the top-right corner, where a large
  coin is cut by the frame. The border-object rule (Section 2.3, step 9) removes
  it, which is the rule working as designed but counting one coin too few.
* **Blob detection** finds all 24, because a scale-space detector does not care
  whether a coin is cut by the frame: the visible part still produces a blob at
  the right scale.
* **Hough** loses six coins. The radii in this photograph vary a lot and the
  `minRadius`/`maxRadius` window derived from the distance transform is too
  narrow for the largest coins, so they never get a vote.

This is the most useful result in the project: the method that is worst on the
synthetic set is the best on the real photograph, which shows that the choice of
method depends on the data rather than on one absolute ranking.

### 4.4 The stress set (out-of-sample)

| Image | True | Course method | Blob (LoG) | Hough |
|---|---|---|---|---|
| `stress_01_low_contrast.png` | 3 | 0 † | 18 * | 3 |
| `stress_02_frame_edge.png` | 5 | 2 † | 5 | 5 |
| `stress_03_polished.png` | 3 | 3 | 3 | 3 |
| `stress_04_heavy_overlap.png` | 4 | 4 | 5 * | 4 |
| **Totals** | **15** | **2/4 exact, 60.0% accuracy** | **2/4 exact, -6.7% accuracy** | **4/4 exact, 100%** |

![Stress set](results/figures/stress_set_contact_sheet.png)

### 4.5 Ablation: what each stage actually contributes

Each row re-runs the course method on all 15 test images with one component
removed. This is the measured evidence for the claim that every stage earns its
place, and it is where the fragility of the pipeline shows.

| Variant | Exact counts | MAE | Accuracy |
|---|---|---|---|
| Full pipeline | 15/15 | 0.00 | 100.0% |
| No distance-transform split | 12/15 | 0.33 | 94.6% |
| No illumination flattening | 7/15 | 1.93 | 68.5% |
| No morphology | 8/15 | 1.00 | 83.7% |
| Fixed threshold 120 instead of Otsu | 12/15 | 0.40 | 93.5% |
| Adaptive threshold instead of Otsu | 8/15 | 2.67 | 56.5% |
| No shape filters (area only) | 13/15 | 0.20 | 96.7% |

Reading the table:

* **Illumination flattening is the single most valuable step** (100% to 68.5%
  when removed). Without it, the gradient and spotlight images lose whole coins
  to a global threshold.
* **The distance-transform split is what makes touching coins countable**
  (100% to 94.6%): `test_06`, `test_07` and `test_09` undercount without it.
* **Morphology matters** (83.7% without it): the mask fragments into specks and
  the area filter then rejects real coins.
* **Shape filters are worth two images** (96.7% without them): a shadow or a
  highlight gets counted as a coin.
* **Adaptive thresholding is the worst option here** (56.5%). It is the right
  tool for a document with a lighting gradient, but it produces ragged
  boundaries, and ragged boundaries lose solidity, so the shape filters reject
  real coins.

### 4.6 Where the system fails, and why

**(a) Coins touching the frame edge** - `stress_02_frame_edge.png`, 5 coins, 2
counted. Three coins are cut by the border, and the border-object rule deletes
them. The rule exists because a half coin has no reliable area or solidity, but
the cost is an undercount whenever the photograph is tightly framed.

**(b) Coin tone equal to the surface tone** - `stress_01_low_contrast.png`, 3
bronze coins on light oak, 0 counted. After thresholding, no threshold value
separates coin from table because the two intensity distributions overlap. Otsu
picks a threshold that puts the whole scene on one side. This is a fundamental
limit of a global threshold and the reason the system needs a lighting
assumption.

**(c) Specular highlights** - `stress_03_polished.png` is counted correctly
(3/3), but the mask loses part of each coin where the highlight is brighter than
the surface. It survives because closing repairs the gap and the shape filters
tolerate the rest. On a shinier coin it would not: the highlight would cut the
disc into a crescent and the solidity filter would reject it.

**(d) Heavy overlap** - `stress_04_heavy_overlap.png`, 4 coins at 55% overlap,
4 counted, but only because the distance transform still sees four peaks. Beyond
about 65% overlap the centre of the lower coin is covered and the peak
disappears, which is the point where any count-only method breaks.

**(e) Blob detection over-counts textured surfaces** - `test_04` gives 12 blobs
for 5 coins: the engraved marks on each coin and the wood grain both produce
blobs at the right scale. This is exactly the failure mode the shape filters in
the course method are designed to prevent, and the reason blob detection is not
the default.

**(f) Localisation can be right on count and wrong on position** - on `test_04`
the course method reports 5 coins but one detection sits on the wrong coin (one
false positive and one false negative in the matching), which is why its F1 is
98.7% while its count accuracy is 100%. A count can be right for the wrong
reason, and the matching metric is what exposes that.

### 4.7 Visual results

Touching row, six coins, one merged blob in the mask, six detections after the
distance-transform split:

![Touching row result](results/figures/result_test_07_touching_row_six.png)

The same image through the three methods:

![Method comparison](results/figures/method_comparison_touching_row.png)

Fifteen coins in a 5x3 grid:

![Grid result](results/figures/result_test_11_grid_fifteen.png)

The whole test set, with the measured count next to the true count:

![Contact sheet](results/figures/test_set_contact_sheet.png)

---

## 5. Teamwork and task distribution (3 marks)

The project is split into five technical roles. **Hassan Ahmed is the Team Leader.**
team lead.** Members 2 to 5 are placeholders: replace them with the real team
members' names, and adjust the share column to what actually happened. No name
and no contribution has been invented here.

The source tree mirrors this split exactly: each role owns a folder under
`team_members/`, and every technique lives in exactly one place.

```
team_members/
├── member_1_team_leader/          preprocessing/  integration/
├── member_2_edge_detection/       sobel/  prewitt/  canny/
├── member_3_morphology/           erosion_dilation/  opening_closing/  distance_transform/
├── member_4_coin_detection/       contours/  connected_components/  shape_analysis/  moments/
└── member_5_counting_evaluation/  blob_detection/  counting/  evaluation/  visualization/
```

### 5.1 Contribution table

| Member | Role | Computer vision techniques they own | Modules and functions in this codebase | Share |
|---|---|---|---|---|
| Hassan Ahmed - Team Leader | Preprocessing and integration | Grayscale conversion, Gaussian and median filtering, histogram processing, Otsu thresholding, illumination flattening, polarity handling, pipeline architecture and final verification | `team_members/member_1_team_leader/preprocessing/grayscale.py` (`load_image`, `to_gray`); `preprocessing/filtering.py` (`blur`); `preprocessing/thresholding.py` (`estimate_background`, `flatten_illumination`, `ensure_foreground_polarity`, `threshold`); `integration/params.py` (`Params`, `Params.area_limits`); `integration/pipeline.py` (`preprocess`, `preprocess_with_params`); `src/pipeline.py` (wiring of the three methods); `main.py`, `app.py` | 20% |
| Member 2 | Edge detection | Sobel operator, Prewitt operator, gradient magnitude and direction, Canny (all five stages), median-based threshold selection, edge-map closing, boundary-agreement analysis | `team_members/member_2_edge_detection/sobel/sobel.py` (`gradients`, `magnitude`, `direction`, `edge_strength`); `prewitt/prewitt.py` (`gradients`, `magnitude`, `edge_strength`); `canny/canny.py` (`canny_edges`, `auto_canny_thresholds`, `edge_mask`, `boundary_agreement`) | 20% |
| Member 3 | Morphological processing | Erosion and dilation, opening and closing, structuring-element choice, hole filling, morphological boundaries, distance transform, local-maximum detection, touching-coin splitting | `team_members/member_3_morphology/erosion_dilation/morphology_ops.py` (`structuring_element`, `erode`, `dilate`, `dilate_with_kernel`, `gradient`, `internal_boundary`, `external_boundary`); `opening_closing/cleaning.py` (`opening`, `closing`, `clean_mask`, `fill_holes`); `distance_transform/splitting.py` (`distance_map`, `local_maxima`, `find_peaks`, `split_touching`, `estimate_coin_radius`) | 20% |
| Member 4 | Coin detection and shape analysis | findContours, connected components, contour area, convex hull, solidity, circularity, moments and centroid, coin boundary detection, Hough circles | `team_members/member_4_coin_detection/contours/contours.py` (`find_contours`, `contour_mask`, `find_coin_contours`); `connected_components/components.py` (`remove_border_objects`); `shape_analysis/shape.py` (`area`, `hull_area`, `solidity`, `circularity`, `is_plausible_coin`, `looks_like_several_coins`); `moments/moments.py` (`centroid`, `area_from_moments`, `orientation`); `hough.py` (`detect_hough_circles`); `detection.py` (`Detection`, `DetectionResult`) | 20% |
| Member 5 | Counting and evaluation | Laplacian-of-Gaussian blob detection, polarity selection, duplicate suppression, counting, result visualisation, evaluation metrics and the experimental comparison | `team_members/member_5_counting_evaluation/blob_detection/blob_log.py` (`blob_contrast`, `sigma_range`, `detect_blobs`); `counting/counting.py` (`merge_detections`, `count`, `Score`, `summarize`); `evaluation/evaluation.py` (`match_centres`, `precision_recall`, `load_ground_truth`, `tolerance_for`, `write_scores_csv`, `markdown_table`); `visualization/visualization.py` (`draw_detections`, `side_by_side`, `stage_panel`, `comparison_grid`, `save`); `evaluate.py` | 20% |

The 20% column is an equal baseline for five roles, not a measurement. Replace it
with the real split; if one member carried more, say so - an honest share column
is what the rubric is asking for.

### 5.2 What each member contributed, in their own terms

**Hassan Ahmed - preprocessing and integration.** Owns the path from a colour
photograph to a binary mask, and owns the architecture. The two decisions worth
defending are the illumination flattening (divide the image by a heavily blurred
copy of itself, so a shadow no longer pushes one side of the photograph across a
global threshold) and choosing Otsu on the flattened image rather than adaptive
thresholding, which the ablation supports with numbers: 100% against 56.5%. Also
owns `Params`, the single place where every tunable number lives, and the wiring
in `src/pipeline.py` that lets the command line, the GUI and the evaluation
script run identical code.

**Member 2 - edge detection.** Owns the gradient operators and Canny. Sobel and
Prewitt are implemented from their kernels rather than from a black box, which
is what the lab asks for; Canny is used with median-derived thresholds so it
adapts to image contrast instead of using constants. The honest finding is that
edges are not the primary segmentation here: Canny returns a thin, broken
outline, and filling it merges neighbouring coins, so thresholding produces the
mask and edges serve as the displayed stage, the alternative path for a
non-bimodal histogram, and the boundary-agreement score.

**Member 3 - morphological processing.** Owns the shape of the mask and the
touching-coin split. Opening removes specks, closing repairs gaps, hole filling
makes a coin with a dark face a solid disc. The centrepiece is the distance
transform: inside a merged blob, the distance from a coin centre to the nearest
background pixel is that coin's radius, so the peaks of the distance map are the
coin centres. That is what turns six touching coins in one blob into six
detections, and the ablation shows the cost of removing it (100% to 94.6%).

**Member 4 - coin detection and shape analysis.** Owns the decision "this blob
is a coin". Contours give the boundary, area rejects noise and oversized
regions, solidity from the convex hull catches crescents and merged rows,
circularity catches long or ragged shapes, and moments give the centroid that
the program draws and the evaluation matches against. Also owns the Hough method
and is the member who should say plainly that Hough is not in the course
sections and why it was added.

**Member 5 - counting and evaluation.** Owns the second detection method, the
count, and every number in the report. `blob_log` is the Week 11A technique and
the only scale-aware method in the project, which is why it handles touching
coins without a special case. Also owns duplicate suppression (two detections
closer than 0.7 x the mean radius are one coin), the one-to-one centre matching
that produces precision and recall, and the visualisation. The evaluation is the
part to defend hardest: the numbers are produced by `evaluate.py`, not typed by
hand.

### 5.3 Viva preparation per member

**Hassan Ahmed - preprocessing and integration**

1. Walk the pipeline from photograph to mask, naming the operation and the
   parameter at each step.
2. Explain why the illumination is flattened before thresholding, and what
   happens to `test_12` (brightness gradient) without it.
3. Explain the difference between Otsu and adaptive Gaussian thresholding, and
   why Otsu won here (100% against 56.5% in the ablation).
4. Explain how `Params` and `src/pipeline.py` keep the GUI, the CLI and the
   evaluation on the same code path.

Likely parameter questions:
* *Why a 5x5 Gaussian kernel?* Large enough to remove sensor noise and paper
  fibre, small enough not to round a coin rim; 9x9 or 11x11 visibly erodes the
  rim and costs accuracy.
* *Why is `block_size` 51 in the adaptive mode?* It must be odd and larger than
  the coin diameter; at 51 px it covers a coin plus some background, so the
  local mean is a real background estimate.
* *What does `C = -10` do?* It is subtracted from the local mean, which raises
  the local threshold by 10 and keeps a coin's slightly darker interior inside
  the mask.

**Member 2 - edge detection**

1. Apply a 3x3 Sobel kernel to a patch by hand and compute `G` and `theta`.
2. Name the five Canny stages and say what each one removes.
3. Explain why edges are not used as the primary segmentation here.
4. Explain what `boundary_agreement` measures and when you would trust it.

Likely parameter questions:
* *Why `L2gradient=True`?* It uses the true Euclidean magnitude instead of
  `|Gx| + |Gy|`, which is more accurate at diagonal edges.
* *How were the Canny thresholds chosen?* From the median intensity:
  `low = 0.66 * median`, `high = 1.33 * median`, because the lab states the
  thresholds are not universal.
* *Why does Sobel have a larger response than Prewitt?* The centre row/column
  weight of 2 (227 against 163 on `test_03`), which also makes Sobel slightly
  more noise-resistant.

**Member 3 - morphological processing**

1. Define erosion and dilation, then opening and closing, and say which defect
   each one repairs.
2. Explain why the structuring element is elliptical and why its size matters
   more than its shape.
3. Explain the distance transform and why its peaks are coin centres.
4. Explain how `estimate_coin_radius` works and why it is not the median contour
   area.

Likely parameter questions:
* *Why 5x5 for opening and 9x9 for closing?* Opening must be larger than the
  specks it removes but smaller than a coin; closing must be wide enough to
  bridge the gap a specular highlight cuts into the rim.
* *Why `0.9 * radius` for the local-maxima window?* A window of about one coin
  radius makes each coin centre a local maximum without merging two neighbouring
  coins into one peak.
* *Why is the estimated radius 20 px on `test_07` when the coins are 30 px?*
  Because the coins touch, so no pixel is a full radius from the background; the
  estimate is a lower bound, which is why the split uses a 0.45 depth ratio.

**Member 4 - coin detection and shape analysis**

1. Explain the contour decision chain and what each rejection counter means.
2. Explain solidity and circularity, and which failure each one catches.
3. Derive the centroid from `M00`, `M10` and `M01`.
4. Explain the Hough transform and say honestly that it is outside the course.

Likely parameter questions:
* *Why solidity 0.86 and circularity 0.55?* They come from the measured
  distribution on the test set; the ablation shows that removing them costs two
  images (96.7% instead of 100%).
* *Why `RETR_EXTERNAL` and `CHAIN_APPROX_SIMPLE`?* Only the outer boundary of a
  blob is a coin, and storing only the endpoints of straight runs is enough for
  area and shape.
* *Why `dp = 1.0` and `param2 = 32` for Hough?* `dp = 1.0` keeps the accumulator
  at image resolution, which preserves exact centres; `param2` is the
  accumulator threshold, and lower values flood the result with false circles.

**Member 5 - counting and evaluation**

1. Explain `blob_log`: what a scale is, why several scales are needed, and why
   the radius is about `sqrt(2) * sigma`.
2. Explain the duplicate-suppression rule and why the higher score survives.
3. Explain precision, recall and F1 from the centre matching, and why a correct
   count can still have F1 below 1 (`test_04`).
4. Explain why the report does not claim 100% accuracy.

Likely parameter questions:
* *Why `num_sigma = 10` and `threshold = 0.06`?* Ten scales resolve the radius
  without being slow; 0.06 on a 0-1 normalised image rejects shadow edges while
  keeping real coins.
* *Why run the detector on the image and its inverse?* `blob_log` looks for
  bright spots on a dark background, so the polarity with the stronger
  inside-minus-surround contrast is the right one for that photograph.
* *Why is the matching tolerance half a coin radius?* It is tight enough that a
  detection on the wrong coin is not counted as correct, and loose enough to
  tolerate a centroid that sits a few pixels off centre.

### 5.4 Collaboration log (to be completed by the team)

| Date | Activity | Members present | Decisions taken |
|---|---|---|---|
| ________ | ________ | ________ | ________ |
| ________ | ________ | ________ | ________ |
| ________ | ________ | ________ | ________ |

Use the real version-control history as evidence: `git log --oneline --stat`
shows who wrote which file and when, which is stronger than a written claim. If
a member wrote a module, name the module. "Helped with the project" is not a
task distribution.

## Installation

The project needs Python 3.9 or newer, on Windows 11, Linux or macOS.

```powershell
# from the project folder
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` contains four packages:

```
opencv-python>=4.8
numpy>=1.24
scikit-image>=0.21
scipy>=1.10
```

Tkinter, which the interface uses, ships with the official Python installer for
Windows, so there is nothing else to install. If `import tkinter` fails on
Linux, install the distribution package (`sudo apt install python3-tk`).

## How to run it on Windows 11 (PowerShell)

Open PowerShell in the project folder and activate the environment first:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. The graphical interface

```powershell
python app.py
```

Pick an image with **Open image...**, choose a method, press **Detect coins**.
The left panel shows the original, the right panel shows the numbered
detections, and the count is in the top-right corner. **Save result...** writes
the annotated image to `output_images/`.

### 2. The command line, on the demo images

```powershell
python main.py --input data/input_images --method contour
```

Every annotated result is written to `output_images/`.

### 3. The command line, on one image with all three methods

```powershell
python main.py --input test_images\test_07_touching_row_six.png --method all --save-stages
```

`--save-stages` also writes the preprocessing stages and the edge map for that
image, which is what the figures in Section 2 come from.

### 4. The command line, on the whole test set

```powershell
python main.py --input test_images --method contour
```

### 5. Reproduce the numbers in Section 4

```powershell
python evaluate.py
```

This writes `results/results_per_image.csv`, `results/results_summary.md`,
`results/ablation.csv` and the figures. It takes about 30 seconds.

### 6. Regenerate the test images

```powershell
python generate_test_images.py
```

The generator is seeded, so the images and the ground truth come out identical.

### Useful options

| Option | Meaning |
|---|---|
| `--input`, `-i` | An image file or a folder of images (default `data/input_images`) |
| `--method`, `-m` | `contour` (default), `blob`, `hough` or `all` |
| `--threshold`, `-t` | `otsu` (default), `adaptive` or `fixed` |
| `--no-flatten` | Skip the illumination flattening step |
| `--save-stages` | Also save the preprocessing stages and the edge map |
| `--output`, `-o` | Output folder (default `output_images`) |
| `--csv` | Write the measured counts to a CSV file |

## Project structure

```
coin_counter/
├── main.py                       command line entry point
├── app.py                        Tkinter interface
├── evaluate.py                   runs the experiments, writes results/
├── generate_test_images.py       builds the test, stress and demo images
├── requirements.txt
├── README.md                     the report (five rubric sections first)
├── DATASETS.md                   every image set, synthetic versus real
├── TEAM_CONTRIBUTIONS.md         who owns what, and the submission checklist
├── src/
│   └── pipeline.py               wires the members' modules into three methods
├── team_members/
│   ├── member_1_team_leader/     preprocessing/  integration/      + README
│   ├── member_2_edge_detection/  sobel/  prewitt/  canny/          + README
│   ├── member_3_morphology/      erosion_dilation/  opening_closing/
│   │                             distance_transform/               + README
│   ├── member_4_coin_detection/  contours/  connected_components/
│   │                             shape_analysis/  moments/  hough.py + README
│   └── member_5_counting_evaluation/  blob_detection/  counting/
│                                 evaluation/  visualization/        + README
├── data/
│   ├── input_images/             four demo photographs
│   ├── stress_images/            4 deliberately hard images + ground truth
│   └── real_photo/               the scikit-image coin photograph
├── test_images/                  15 test images + ground truth (txt and json)
├── docs/
│   └── ARCHITECTURE.md           the pipeline diagram and the dependency map
├── output_images/                sample annotated results from the verified run
└── results/                      CSV tables, summary Markdown, figures/
```

There is no duplicated code: the GUI, the command line and the evaluation script
all call the same functions through `src/pipeline.py`, which imports each
member's modules from `team_members/`. A technique is implemented once, in the
folder of the member who owns it, and every other part of the project imports
it from there.

## Limitations and possible improvements

### Limitations of the method

1. **A global threshold needs a lighting assumption.** Otsu assumes two
   intensity groups. A bronze coin on light oak breaks that assumption
   (`stress_01`, 0 of 3 counted).
2. **Coins cut by the frame are dropped**, by design, which undercounts a
   tightly framed photograph (`stress_02`, 2 of 5).
3. **Overlap beyond about 65% is not recoverable** by a count-only method: the
   covered coin's centre disappears from the distance transform.
4. **No denomination recognition.** The system counts coins; it does not say
   which coin is which, so it cannot report a total value.
5. **Coins must be roughly circular and roughly the same size in one image.**
   The radius range for Hough and blob detection is derived from one estimate
   per image, so a mixture of very different coin sizes in one photo is hard.
6. **Shiny coins under direct light** lose part of their mask to the specular
   highlight. Closing repairs small gaps, not a crescent.

### Limitations of the evaluation

1. The graded test set is **synthetic and in-sample**; the parameters were
   tuned while looking at it. Section 4.2 says so explicitly.
2. Only **one real photograph** is scored, because the project had no access to
   a larger annotated real coin dataset.
3. Precision and recall use a **centre-distance rule**, not a segmentation IoU,
   because the ground truth is a set of centres rather than pixel masks.
4. The stress set is **four images**, enough to demonstrate failure modes, not
   enough to quantify them.

### Possible improvements

1. **Watershed segmentation** on the distance map, which separates touching
   coins more cleanly than peak counting when the overlap is severe.
2. **Circle fitting (RANSAC)** on each contour, which would let the system
   reject a crescent with a principled geometric test instead of a solidity
   threshold.
3. **Chain-code shape descriptors** (Week 9) as a stronger shape filter than
   circularity, and **GLCM** (Week 9) to detect a textured surface and switch
   the segmentation strategy automatically.
4. **Denomination recognition** by radius and by the coin's face pattern, which
   would turn a count into a total value.
5. **A calibrated radius range per image** from a histogram of blob scales,
   which would fix the Hough failure on the real photograph.
6. **A larger real dataset** with pixel-level masks, so precision and recall
   could be measured with IoU and the parameters could be tuned on a training
   split instead of on the test set.

## References

* Course notebooks, Weeks 2, 5, 9 and 11A, and the Sobel/Prewitt/Canny lab
  (the source of every technique used in the main method).
* OpenCV documentation: filtering, thresholding, morphological transformations,
  image gradients, Canny, contours and shape descriptors, distance transform,
  moments, Hough circles.
* scikit-image documentation: `feature.blob_log`, `feature.blob_dog`,
  `feature.blob_doh`, `data.coins`.
* Otsu, N. (1979). A threshold selection method from gray-level histograms.
  *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62-66.
* Bradski, G. (2000). The OpenCV library. *Dr. Dobb's Journal of Software Tools*.
