# Member 5 - Counting, blob detection, evaluation and visualisation

## Responsibility

Member 5 owns the last third of the pipeline: multi-scale blob detection as the
second method, duplicate handling, the final count, the drawn result, and the
evaluation that produces every number in the report.

## Algorithms implemented

| Technique | Course source | What it does |
|---|---|---|
| Laplacian of Gaussian blob detection (`blob_log`) | Week 11A | Blurs at several scales, applies the Laplacian, keeps maxima across space and scale; radius is about `sqrt(2) * sigma` |
| Polarity selection | Week 11A (bright blobs on dark) | Runs the detector on the image and on its inverse, keeps the polarity with the stronger inside-minus-surround contrast |
| Duplicate suppression | Project design | Two detections closer than 0.7 x the mean radius are the same coin; the higher-scoring one survives |
| Counting | Project design | The number of merged detections |
| One-to-one matching | Project design | A detection is a true positive when its centre is within half a coin radius of an unmatched true centre |
| Precision, recall, F1 | Project design | Computed from the matching, not from the counts, so a right count in the wrong places is penalised |
| Result visualisation | Project design | Numbered circles, side-by-side panels, stage panels, contact sheets |

## Files and functions

| File | Functions |
|---|---|
| `blob_detection/blob_log.py` | `blob_contrast`, `sigma_range`, `detect_blobs` |
| `counting/counting.py` | `merge_detections`, `count`, `Score`, `summarize` |
| `evaluation/evaluation.py` | `match_centres`, `precision_recall`, `load_ground_truth`, `tolerance_for`, `write_scores_csv`, `markdown_table` |
| `visualization/visualization.py` | `draw_detections`, `side_by_side`, `stage_panel`, `comparison_grid`, `save` |

## How it plugs into the pipeline

`src/pipeline.detect_blobs` preprocesses the image, gets the radius estimate from
Member 3, and calls `blob_log.detect_blobs(flattened, radius, params)`.
`src/pipeline.count_coins` then runs `counting.merge_detections` on whatever the
chosen method returned, so all three methods are de-duplicated the same way.
`evaluate.py` drives `counting.Score`, `counting.summarize` and
`evaluation.match_centres` to produce `results/results_per_image.csv` and
`results/results_summary.md`, and `visualization` to produce every figure.

## Testing this part on its own

```powershell
python -c "import cv2; from src import pipeline; from team_members.member_5_counting_evaluation.counting import counting; img = cv2.imread('test_images/test_06_touching_pair.png'); r = pipeline.count_coins(img, method='blob'); print('blob count', r.count); print('scores', [round(d.score, 1) for d in r.detections]); print('merged duplicates ->', counting.count(counting.merge_detections(r.detections))); print('summary', counting.summarize([counting.Score('x', 'blob', 2, r.count)]))"
```

Expected on `test_06`: a count of 2, two positive contrast scores, the merged
count still 2, and a summary with `exact_rate` 1.0.
