# Member 2 - Edge detection

## Responsibility

Member 2 owns every edge operator in the project: the Sobel and Prewitt
gradients, the Canny detector, the visualisation of edge maps, and the analysis
that uses edges (edge-based masks and the boundary-agreement check).

## Algorithms implemented

| Technique | Course source | What it does |
|---|---|---|
| 3x3 derivative kernels | Sobel/Prewitt/Canny lab | Multiply a neighbourhood by a kernel and sum, giving the local intensity slope |
| Sobel operator | Lab (cv2.Sobel) | Gradient with weight 2 on the centre row/column, so it is less noise-sensitive than a plain difference |
| Prewitt operator | Lab (hand-written kernel + cv2.filter2D) | Same idea with equal weights; OpenCV has no Prewitt function, so the kernels are written by hand |
| Gradient magnitude and direction | Lab | `G = sqrt(Gx^2 + Gy^2)`, `theta = atan2(Gy, Gx)` |
| Canny | Lab (all five stages) | Gaussian smoothing, Sobel gradients, non-maximum suppression, double threshold, hysteresis |
| Median-based threshold selection | Lab ("thresholds are not universal") | `low = 0.66 * median`, `high = 1.33 * median` |
| Edge-based segmentation | Week 5 warning, handled | Close a thin edge map, then fill the enclosed regions |
| Boundary agreement | Lab + Week 5 | Fraction of a circle outline that sits on a real edge |

## Files and functions

| File | Functions |
|---|---|
| `sobel/sobel.py` | `gradients`, `magnitude`, `direction`, `edge_strength` |
| `prewitt/prewitt.py` | `gradients`, `magnitude`, `edge_strength` |
| `canny/canny.py` | `canny_edges`, `auto_canny_thresholds`, `edge_mask`, `boundary_agreement` |

## How it plugs into the pipeline

`src/pipeline.py` calls `canny.canny_edges(stages["smoothed"], *canny.auto_canny_thresholds(...))`
to produce the edge map that every detection result carries, and
`main.py --save-stages` writes it next to the annotated image. Edges are **not**
the primary segmentation: Canny returns a thin, broken outline, and filling it
merges neighbouring coins. `edge_mask` exists for the case where the histogram
is not bimodal, and `boundary_agreement` is available as a diagnostic score for
how well a detected circle sits on a real rim.

## Testing this part on its own

```powershell
python -c "import cv2; from team_members.member_2_edge_detection.sobel import sobel; from team_members.member_2_edge_detection.prewitt import prewitt; from team_members.member_2_edge_detection.canny import canny; g = cv2.imread('test_images/test_03_grid_nine.png', cv2.IMREAD_GRAYSCALE); gx, gy, mag = sobel.edge_strength(g); px, py, pmag = prewitt.edge_strength(g); print('sobel max', round(float(mag.max()), 1), 'prewitt max', round(float(pmag.max()), 1)); print('sobel >= prewitt everywhere:', bool((mag >= pmag - 1e-3).all())); print('canny edge pixels', int((canny.canny_edges(g, 50, 150) > 0).sum()))"
```

Expected: Sobel's maximum magnitude is larger than Prewitt's on the same image
(about 227 against 163), because Sobel weights the centre row/column by 2.
Sobel is not larger at every single pixel - the comparison is between maxima,
which is the point the lab makes. Canny returns a thin binary map of about 2000
edge pixels instead of a thick gradient image.
