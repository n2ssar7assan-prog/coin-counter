# Team contributions

Five roles, five folders under `team_members/`, and every technique in exactly
one place. This file is the index: who owns what, where it lives, and how to
check it.

**Hassan Ahmed is the Team Leader.** Members 2 to 5 are placeholders -
replace them with the real names before submitting. No name and no contribution
has been invented here, and the 20% shares are an equal baseline, not a
measurement.

## Ownership map

| Member | Role | Folder | Detailed record |
|---|---|---|---|
| Hassan Ahmed | Preprocessing and integration | `team_members/member_1_team_leader/` | [README](team_members/member_1_team_leader/README.md) |
| Member 2 | Edge detection | `team_members/member_2_edge_detection/` | [README](team_members/member_2_edge_detection/README.md) |
| Member 3 | Morphological processing | `team_members/member_3_morphology/` | [README](team_members/member_3_morphology/README.md) |
| Member 4 | Coin detection and shape analysis | `team_members/member_4_coin_detection/` | [README](team_members/member_4_coin_detection/README.md) |
| Member 5 | Counting and evaluation | `team_members/member_5_counting_evaluation/` | [README](team_members/member_5_counting_evaluation/README.md) |

The full contribution table with every module and function name, the per-member
write-up and the viva preparation list are in README section 5. This file adds
the file-level map and the submission checklist.

## File-level map

| Member | Files | Key entry points |
|---|---|---|
| Hassan Ahmed | `preprocessing/grayscale.py`, `preprocessing/filtering.py`, `preprocessing/thresholding.py`, `integration/params.py`, `integration/pipeline.py`, plus `src/pipeline.py`, `main.py`, `app.py` | `preprocess`, `preprocess_with_params`, `Params` |
| Member 2 | `sobel/sobel.py`, `prewitt/prewitt.py`, `canny/canny.py` | `sobel.edge_strength`, `prewitt.edge_strength`, `canny.canny_edges`, `canny.auto_canny_thresholds` |
| Member 3 | `erosion_dilation/morphology_ops.py`, `opening_closing/cleaning.py`, `distance_transform/splitting.py` | `clean_mask`, `fill_holes`, `split_touching`, `estimate_coin_radius` |
| Member 4 | `contours/contours.py`, `connected_components/components.py`, `shape_analysis/shape.py`, `moments/moments.py`, `hough.py`, `detection.py` | `find_coin_contours`, `solidity`, `centroid`, `detect_hough_circles` |
| Member 5 | `blob_detection/blob_log.py`, `counting/counting.py`, `evaluation/evaluation.py`, `visualization/visualization.py`, plus `evaluate.py` | `detect_blobs`, `merge_detections`, `match_centres`, `draw_detections` |

## Who to ask about what

| Question | Owner | Where the answer lives |
|---|---|---|
| Why is the image flattened before thresholding? | Hassan Ahmed | `thresholding.flatten_illumination`, README 2.3 and 4.5 |
| Why Otsu and not adaptive thresholding? | Hassan Ahmed | `thresholding.threshold`, README 4.5 (ablation) |
| What does Canny do that Sobel does not? | Member 2 | `canny.canny_edges`, README 3.9 |
| Why is solidity the most useful descriptor? | Member 4 | `shape.solidity`, README 3.5 |
| How are touching coins separated? | Member 3 | `splitting.split_touching`, README 3.6 |
| How is the centroid computed? | Member 4 | `moments.centroid`, README 3.7 |
| Why does blob detection over-count? | Member 5 | README 4.6(e) |
| Where do the accuracy numbers come from? | Member 5 | `evaluate.py`, `results/results_summary.md` |
| Why is Hough not the default method? | Member 4 | `hough.py`, README 3.10 |

## How the split was kept honest in the code

* A technique is implemented once. Sobel and Prewitt share `sobel.magnitude`
  instead of each defining their own; the area limits exist only as
  `Params.area_limits`; the coin radius is estimated once in
  `splitting.estimate_coin_radius` and used by all three detection methods.
* Member modules import downwards only: Member 4 imports Member 3 and Hassan Ahmed's
  preprocessing, Member 5 imports Member 4's result types, and `src/pipeline.py`
  imports all of them. There is no circular import and no copy of a function.
* `src/pipeline.py`, `main.py`, `app.py` and `evaluate.py` all go through the
  member modules, so no member's work is bypassed by the application.

## Submission checklist

- [ ] Replace Member 2 to Member 5 with the real names in README section 5 and
      in this file.
- [ ] Replace the 20% baseline shares with the real split.
- [ ] Fill the collaboration log in README section 5.4 with dated entries.
- [ ] Attach `git log --oneline --stat` as evidence if the rubric asks for it.
- [ ] Run `python evaluate.py` once more on the submission machine and keep the
      printed table, so the reported numbers match the machine they were run on.
