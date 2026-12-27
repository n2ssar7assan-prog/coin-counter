# Member 3 - Morphological processing

## Responsibility

Member 3 owns the shape of the binary mask: erosion and dilation, opening and
closing, the choice of structuring element, hole filling, and the distance
transform that separates touching coins.

## Algorithms implemented

| Technique | Course source | What it does |
|---|---|---|
| Erosion | Week 2 | Keeps a foreground pixel only where the structuring element fits inside the object |
| Dilation | Week 2 | Grows the foreground by the shape of the element |
| Structuring elements | Week 2 | Ellipse / rectangle / cross; the shape decides which directions are affected |
| Opening | Week 2, Week 5 | Erosion then dilation: deletes white specks smaller than the element |
| Closing | Week 2, Week 5 | Dilation then erosion: fills dark gaps smaller than the element |
| Hole filling | Week 5 (reconstruction) | Fills background enclosed by foreground, so a coin with a dark face is a solid disc |
| Morphological boundaries | Week 5 | Internal and external boundary, and the morphological gradient |
| Distance transform | Week 5 | Distance from each foreground pixel to the nearest background pixel |
| Local maxima by dilation | Week 2 + Week 5 | A peak is a pixel equal to the maximum of its neighbourhood |
| Touching-coin split | Week 5 (distance transform + connected components) | One peak per coin, even inside one merged blob |

## Files and functions

| File | Functions |
|---|---|
| `erosion_dilation/morphology_ops.py` | `structuring_element`, `erode`, `dilate`, `dilate_with_kernel`, `gradient`, `internal_boundary`, `external_boundary` |
| `opening_closing/cleaning.py` | `opening`, `closing`, `clean_mask`, `fill_holes` |
| `distance_transform/splitting.py` | `distance_map`, `local_maxima`, `find_peaks`, `split_touching`, `estimate_coin_radius` |

## How it plugs into the pipeline

Two places. `member_1_team_leader.integration.pipeline.preprocess` calls
`clean_mask` and `fill_holes` on the thresholded mask, and
`member_4_coin_detection.contours.contours` calls `split_touching` whenever a
blob is concave or too large to be one coin. `estimate_coin_radius` is used by
all three detection methods, because the radius range for Hough and the sigma
range for blob detection both come from the distance transform.

The key idea to be able to defend: the distance transform of a merged blob has
one peak per coin, at that coin's centre, because the distance from a centre to
the nearest background pixel equals the radius. Touching coins therefore become
countable without watershed.

## Testing this part on its own

```powershell
python -c "import cv2; from team_members.member_1_team_leader.integration.params import Params; from team_members.member_1_team_leader.integration.pipeline import preprocess; from team_members.member_3_morphology.distance_transform import splitting; img = cv2.imread('test_images/test_07_touching_row_six.png'); mask = preprocess(img)['cleaned_mask']; r = splitting.estimate_coin_radius(mask, Params()); peaks = splitting.find_peaks(mask, r); print('estimated radius', round(r, 1)); print('peaks found', len(peaks)); print([(round(x), round(y)) for _, x, y in peaks])"
```

Expected on `test_07`: an estimated radius of about 20 px and six peaks, one per
coin, even though the mask contains a single connected blob. The radius is
smaller than the true coin radius (30 px) because the coins touch, so the
distance transform never reaches the full radius anywhere.
