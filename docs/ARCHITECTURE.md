# Architecture

One photograph in, one count out, with three interchangeable detection methods
and a shared evaluation.

```
                      ┌──────────────────────────────────────────┐
  image file  ───────►│ Hassan Ahmed: preprocessing                  │
                      │ grayscale → flatten → blur → threshold    │
                      └───────────────────┬──────────────────────┘
                                          │ binary mask
                      ┌───────────────────▼──────────────────────┐
                      │ Member 3: morphology                     │
                      │ opening → closing → hole fill            │
                      │ distance transform → coin radius, peaks  │
                      └───────────────────┬──────────────────────┘
                          ┌───────────────┴────────────────┐
                          │                                │
              ┌───────────▼────────────┐      ┌────────────▼─────────────┐
              │ Member 4: contours     │      │ Member 5: blob_log       │
              │ area, hull, solidity,  │      │ multi-scale LoG,         │
              │ circularity, moments   │      │ polarity selection       │
              │ (+ Hough circles)      │      │                          │
              └───────────┬────────────┘      └────────────┬─────────────┘
                          │                                │
                          └───────────────┬────────────────┘
                                          │ list of Detection
                      ┌───────────────────▼──────────────────────┐
                      │ Member 5: counting                       │
                      │ duplicate suppression → count             │
                      └───────────────────┬──────────────────────┘
                          ┌───────────────┴────────────────┐
              ┌───────────▼────────────┐      ┌────────────▼─────────────┐
              │ Member 5: visualisation│      │ Member 5: evaluation     │
              │ numbered circles,      │      │ centre matching,         │
              │ stage panels           │      │ precision / recall / F1  │
              └────────────────────────┘      └──────────────────────────┘
                          │
              ┌───────────▼────────────┐
              │ Member 2: edges        │  Canny map for the displayed stage,
              │ Sobel, Prewitt, Canny  │  edge-based alternative mask,
              └────────────────────────┘  boundary-agreement diagnostic
```

## Module dependency direction

```
member_1.preprocessing  (no project imports)
member_2.*              → member_2.sobel (shared magnitude)
member_3.*              → member_3.erosion_dilation
member_4.*              → member_3.distance_transform, member_4.shape/moments
member_5.*              → member_4.detection (result types)
member_1.integration    → member_1.preprocessing, member_3, member_4.connected_components
src.pipeline            → everything
main.py / app.py / evaluate.py → src.pipeline and member_5
```

No module imports the application layer, so there is no cycle and any member
module can be imported and tested on its own.

## Where the numbers come from

| Artefact | Produced by | Consumed by |
|---|---|---|
| `results/results_per_image.csv` | `evaluate.py` | README section 4 tables |
| `results/results_summary.md` | `evaluate.py` | README section 4 tables |
| `results/ablation.csv` | `evaluate.py` | README section 4.5 |
| `results/figures/*.png` | `evaluate.py` → `visualization` | README sections 2 and 4 |
| `output_images/*.png` | `main.py`, `app.py` → `visualization` | manual inspection |

## Design decisions worth defending

1. **Thresholding is the primary segmentation, edges are secondary.** Canny
   produces a thin, broken outline; filling it merges neighbouring coins, so it
   cannot be the main path.
2. **One radius estimate per image, shared by all three methods.** It comes from
   the distance transform of the mask, so Hough's radius range and blob
   detection's sigma range are derived from the same evidence and the three
   methods are comparable.
3. **The touching-coin split is attempted only when the shape asks for it.**
   A concave blob, or one much larger than a coin, is a candidate; a clean disc
   never reaches the splitter, so the splitter cannot invent coins.
4. **The count and the localisation are scored separately.** A method can return
   the right number of coins in the wrong places, which the centre matching
   exposes and a count comparison would hide.
