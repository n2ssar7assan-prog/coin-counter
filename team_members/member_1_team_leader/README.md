# Hassan Ahmed - Team lead: preprocessing and integration

## Responsibility

Hassan Ahmed owns everything that happens to the image before a coin is looked for,
and owns the integration of the whole system: the shared configuration, the
preprocessing chain, the architecture, and the final verification that the
modules work together.

## Algorithms implemented

| Technique | Course source | What it does |
|---|---|---|
| Grayscale conversion | Week 2 (channels, bit depth) | Collapses BGR to one intensity channel |
| Gaussian smoothing | Week 2 (convolution) | Weighted local average; removes sensor noise before thresholding |
| Median filtering | Week 2 (median filter) | Rejects salt-and-pepper noise instead of averaging it in |
| Illumination flattening | Week 2 (point operations) | Divides the image by a heavily blurred copy of itself, so a shadow no longer breaks a global threshold |
| Otsu thresholding | Week 2 (histograms, Otsu) | Chooses one global threshold by maximising the between-class variance |
| Adaptive Gaussian thresholding | Week 5 | One threshold per pixel from its local Gaussian mean |
| Polarity check | Week 2 (point operations) | Inverts the mask when the coins are darker than the table |
| Pipeline wiring | Week 2 (the CV pipeline) | acquisition -> preprocessing -> segmentation -> features -> decision |

## Files and functions

| File | Functions |
|---|---|
| `preprocessing/grayscale.py` | `load_image`, `to_gray` |
| `preprocessing/filtering.py` | `blur` (gaussian / median / none) |
| `preprocessing/thresholding.py` | `estimate_background`, `flatten_illumination`, `ensure_foreground_polarity`, `threshold` (otsu / adaptive / fixed) |
| `integration/params.py` | `Params` dataclass, `Params.area_limits` |
| `integration/pipeline.py` | `preprocess`, `preprocess_with_params` |

## How it plugs into the pipeline

`src/pipeline.py` calls `preprocess_with_params(image, params)` at the start of
every detection method. The chain is:

```
grayscale -> flatten illumination -> blur -> threshold -> open/close (Member 3)
          -> hole fill (Member 3) -> border removal (Member 4) -> mask
```

The function returns a dictionary with every intermediate stage (`gray`,
`flattened`, `smoothed`, `mask`, `cleaned_mask`), which is what the GUI's stage
panel and the README figures display. `Params` is the single place where every
tunable number lives; the other members read it instead of hard-coding values.

## Testing this part on its own

```powershell
python -c "import cv2; from team_members.member_1_team_leader.integration.pipeline import preprocess; img = cv2.imread('test_images/test_05_scatter_seven.png'); s = preprocess(img); print({k: v.shape for k, v in s.items()}); print('foreground fraction', round(float(s['cleaned_mask'].mean())/255, 3))"
```

Expected: five stage images of 540x720 and a foreground fraction of about
0.036, which is the share of the frame the seven coins actually cover. To see the stages as
pictures, run `python main.py --input test_images/test_05_scatter_seven.png --save-stages`.
