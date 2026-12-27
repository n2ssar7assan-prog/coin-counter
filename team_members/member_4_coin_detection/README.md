# Member 4 - Coin detection and shape analysis

## Responsibility

Member 4 owns the step that turns a mask into a list of coins: contour
extraction, connected-component analysis, the shape descriptors that reject
non-coins, the centroid from image moments, and the Hough circle method.

## Algorithms implemented

| Technique | Course source | What it does |
|---|---|---|
| findContours (RETR_EXTERNAL, CHAIN_APPROX_SIMPLE) | Week 5 | Traces the outer boundary of every white blob |
| contourArea | Week 5 | Area of each blob, used for the min/max area filter |
| Convex hull | Week 5 | Smallest convex region containing the contour |
| Solidity | Week 5 | `area / hull_area`; a disc is close to 1.0, a crescent or a merged row is much lower |
| Circularity | Week 5 | `4*pi*area / perimeter^2`; 1.0 for a perfect circle |
| Moments and centroid | Week 11A | `M00` is the area, `M10/M00` and `M01/M00` are the centroid |
| Central moments / orientation | Week 11A | Second-order moments; the angle is unstable for a disc, so it is computed but not reported per coin |
| connectedComponentsWithStats | Week 2, Week 5 | Labels components, gives area and bounding box, used to drop blobs cut by the frame |
| Hough circle transform | **Not in the course** | Votes for circle centres in (x, y, r) space; included because the brief asked for it |

## Files and functions

| File | Functions |
|---|---|
| `contours/contours.py` | `find_contours`, `contour_mask`, `find_coin_contours` |
| `connected_components/components.py` | `remove_border_objects` |
| `shape_analysis/shape.py` | `area`, `hull_area`, `solidity`, `circularity`, `is_plausible_coin`, `looks_like_several_coins` |
| `moments/moments.py` | `moments_of`, `centroid`, `area_from_moments`, `orientation` |
| `hough.py` | `detect_hough_circles` |
| `detection.py` | `Detection`, `DetectionResult` (the result types the whole system shares) |

## How it plugs into the pipeline

`src/pipeline.detect_contours` preprocesses the image, asks Member 3 for the
coin radius, then calls `contours.find_coin_contours(mask, params, radius)`. That
function walks every contour through the decision chain:

```
area < min            -> rejected (noise)
area > max            -> rejected (not one coin)
concave or too large  -> try the distance-transform split (Member 3)
solidity < 0.86       -> rejected (crescent, shadow)
circularity < 0.55    -> rejected (long or ragged)
otherwise             -> accepted, centroid from moments
```

`src/pipeline.detect_hough` calls `hough.detect_hough_circles` with the same
estimated radius, which is what makes the three methods comparable on one photo.

## Testing this part on its own

```powershell
python -c "import cv2; from team_members.member_1_team_leader.integration.params import Params; from team_members.member_1_team_leader.integration.pipeline import preprocess; from team_members.member_3_morphology.distance_transform import splitting; from team_members.member_4_coin_detection.contours import contours; p = Params(); img = cv2.imread('test_images/test_03_grid_nine.png'); mask = preprocess(img)['cleaned_mask']; r = splitting.estimate_coin_radius(mask, p); dets, rejected = contours.find_coin_contours(mask, p, r); print('coins', len(dets)); print('rejected', rejected); print('first centroid', (round(dets[0].x, 1), round(dets[0].y, 1)))"
```

Expected on `test_03`: nine coins, every rejection counter at zero. The first
centroid is not necessarily the top-left coin: findContours returns contours in
scan order of the mask, not in a reading order, so compare the count, not the
first coordinate.
