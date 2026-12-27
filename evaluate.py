"""Run every method on every image set and write the report artefacts.

    python evaluate.py

Outputs (all under results/):
    results_per_image.csv   one row per image per method, with the true count
    results_summary.md      the tables that are pasted into README section 4
    ablation.csv            what each pipeline component contributes
    figures/*.png           the before/after panels used in the README

The numbers in the README come from this script.  Nothing is typed by hand.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from src import pipeline
from team_members.member_5_counting_evaluation.counting import counting
from team_members.member_5_counting_evaluation.evaluation import evaluation
from team_members.member_5_counting_evaluation.visualization import visualization

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
DATA = ROOT / "data"
METHOD_LABELS = {"contour": "Course method (contour)", "blob": "Blob LoG", "hough": "Hough circles"}
FIGURE_MAX_WIDTH = 900


def load_truth(folder):
    """Read the JSON ground truth that sits next to the images."""
    for name in ("test_images_ground_truth.json", "stress_ground_truth.json",
                 "real_photo_ground_truth.json"):
        path = folder / name
        if path.exists():
            return evaluation.load_ground_truth(path)
    raise SystemExit(f"No ground truth file found in {folder}")


def run_folder(folder, methods=("contour", "blob", "hough")):
    """Run every method on every image in a folder and score the counts."""
    truth = load_truth(folder)
    scores = []
    details = []
    for image_path in sorted(folder.glob("*.png")):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        entry = truth[image_path.name]
        true_count = entry["count"]
        tolerance = evaluation.tolerance_for(entry)
        for method in methods:
            result = pipeline.count_coins(image, method=method)
            score = counting.Score(image=image_path.name, method=method,
                                   truth=true_count, predicted=result.count)
            scores.append(score)
            row = {"image": image_path.name, "method": method, "truth": true_count,
                   "predicted": result.count, "error": score.error}
            if entry.get("coins"):
                tp, fp, fn = evaluation.match_centres(
                    result.detections, [(c["x"], c["y"]) for c in entry["coins"]], tolerance
                )
                row.update({"true_positives": tp, "false_positives": fp, "false_negatives": fn})
                row["precision"], row["recall"], row["f1"] = evaluation.precision_recall(tp, fp, fn)
            details.append(row)
    return scores, details


def summarise_by_method(details):
    summary = {}
    for method in sorted({row["method"] for row in details}):
        rows = [row for row in details if row["method"] == method]
        truths = np.array([r["truth"] for r in rows], dtype=float)
        predictions = np.array([r["predicted"] for r in rows], dtype=float)
        errors = np.abs(predictions - truths)
        entry = {
            "images": len(rows),
            "exact": int(sum(1 for r in rows if r["error"] == 0)),
            "exact_rate": float(np.mean([r["error"] == 0 for r in rows])),
            "mae": float(errors.mean()),
            "accuracy": float(1.0 - errors.sum() / truths.sum()),
            "total_truth": int(truths.sum()),
            "total_predicted": int(predictions.sum()),
        }
        if all("precision" in r for r in rows):
            entry["precision"] = float(np.mean([r["precision"] for r in rows]))
            entry["recall"] = float(np.mean([r["recall"] for r in rows]))
            entry["f1"] = float(np.mean([r["f1"] for r in rows]))
        summary[method] = entry
    return summary


def summary_table(summary):
    lines = ["| Method | Exact counts | Exact rate | MAE | Count Accuracy | Precision | Recall | F1 |",
             "|---|---|---|---|---|---|---|---|"]
    for method in ("contour", "blob", "hough"):
        entry = summary[method]
        lines.append(
            f"| {METHOD_LABELS[method]} | {entry['exact']}/{entry['images']} | "
            f"{entry['exact_rate']*100:.1f}% | {entry['mae']:.2f} | "
            f"{entry['accuracy']*100:.1f}% | "
            + (f"{entry['precision']*100:.1f}% | {entry['recall']*100:.1f}% | {entry['f1']*100:.1f}% |"
               if "precision" in entry else "- | - | - |")
        )
    return "\n".join(lines)


def run_ablation(folder="test_images"):
    """Remove one pipeline component at a time and re-measure.

    This is the evidence for the claim that each stage earns its place, and it
    is also where the fragility of the method shows.
    """
    truth = load_truth(ROOT / folder)
    images = [(p.name, cv2.imread(str(p), cv2.IMREAD_COLOR))
              for p in sorted((ROOT / folder).glob("*.png"))]
    variants = {
        "full pipeline": pipeline.Params(),
        "no distance-transform split": pipeline.Params(split_low_solidity=0.0, split_area_ratio=99.0),
        "no illumination flattening": pipeline.Params(use_flattening=False),
        "no morphology": pipeline.Params(open_kernel=0, close_kernel=0),
        "fixed threshold 120": pipeline.Params(threshold_method="fixed"),
        "adaptive threshold": pipeline.Params(threshold_method="adaptive"),
        "no shape filters (area only)": pipeline.Params(min_solidity=0.0, min_circularity=0.0,
                                                        split_low_solidity=0.0, split_area_ratio=99.0),
    }
    rows = []
    for label, params in variants.items():
        errors = 0
        exact = 0
        total = 0
        for name, image in images:
            count = pipeline.count_coins(image, method="contour", params=params).count
            true_count = truth[name]["count"]
            errors += abs(count - true_count)
            total += true_count
            exact += int(count == true_count)
        rows.append({"variant": label, "exact": exact, "images": len(images),
                     "mae": errors / len(images), "accuracy": 1.0 - errors / total})
    return rows


def save_figure(name, image):
    """Write a figure at a size that keeps the archive small but readable."""
    height, width = image.shape[:2]
    if width > FIGURE_MAX_WIDTH:
        scale = FIGURE_MAX_WIDTH / width
        image = cv2.resize(image, (FIGURE_MAX_WIDTH, int(round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FIGURES / name), image, [cv2.IMWRITE_PNG_COMPRESSION, 9])


def save_figures():
    """Before/after panels and contact sheets, straight from real runs."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    picks = ["test_01_single_coin.png", "test_05_scatter_seven.png",
             "test_07_touching_row_six.png", "test_11_grid_fifteen.png"]
    for name in picks:
        image = cv2.imread(str(ROOT / "test_images" / name), cv2.IMREAD_COLOR)
        result = pipeline.count_coins(image, method="contour")
        overlay = visualization.draw_detections(image, result.detections, method_label="contour")
        save_figure(f"stages_{name}", visualization.stage_panel(result.stages))
        save_figure(f"result_{name}", visualization.side_by_side(image, overlay))

    truth = load_truth(ROOT / "test_images")
    entries = []
    for path in sorted((ROOT / "test_images").glob("*.png")):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        result = pipeline.count_coins(image, method="contour")
        entries.append((visualization.draw_detections(image, result.detections),
                        f"{path.stem[:14]}: {result.count}/{truth[path.name]['count']}"))
    save_figure("test_set_contact_sheet.png",
                visualization.comparison_grid(entries, columns=4, tile_width=260))

    real_path = DATA / "real_photo" / "coins_skimage.png"
    if real_path.exists():
        real_image = cv2.imread(str(real_path), cv2.IMREAD_COLOR)
        real_tiles = [(real_image, "Original, 24 coins")]
        for method in ("contour", "blob", "hough"):
            result = pipeline.count_coins(real_image, method=method)
            real_tiles.append((visualization.draw_detections(real_image, result.detections,
                                                             method_label=method),
                               f"{method}: {result.count} of 24"))
        save_figure("real_photo_methods.png",
                    visualization.comparison_grid(real_tiles, columns=2, tile_width=380))

    stress_dir = DATA / "stress_images"
    if stress_dir.exists():
        stress_truth = load_truth(stress_dir)
        stress_tiles = []
        for path in sorted(stress_dir.glob("*.png")):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            result = pipeline.count_coins(image, method="contour")
            stress_tiles.append((visualization.draw_detections(image, result.detections),
                                 f"{path.stem[7:]}: {result.count}/{stress_truth[path.name]['count']}"))
        save_figure("stress_set_contact_sheet.png",
                    visualization.comparison_grid(stress_tiles, columns=2, tile_width=400))

    comparison = []
    for method in ("contour", "blob", "hough"):
        image = cv2.imread(str(ROOT / "test_images" / "test_07_touching_row_six.png"),
                           cv2.IMREAD_COLOR)
        result = pipeline.count_coins(image, method=method)
        comparison.append((visualization.draw_detections(image, result.detections,
                                                         method_label=method),
                           f"{method}: {result.count} of 6"))
    save_figure("method_comparison_touching_row.png",
                visualization.comparison_grid(comparison, columns=3, tile_width=380))


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    test_scores, test_details = run_folder(ROOT / "test_images")
    stress_dir = DATA / "stress_images"
    real_dir = DATA / "real_photo"
    stress_details = run_folder(stress_dir)[1] if stress_dir.exists() else []
    real_details = run_folder(real_dir)[1] if real_dir.exists() else []

    summary = summarise_by_method(test_details)
    stress_summary = summarise_by_method(stress_details) if stress_details else {}
    real_summary = summarise_by_method(real_details) if real_details else {}

    with open(RESULTS / "results_per_image.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(test_details[0].keys()))
        writer.writeheader()
        writer.writerows(test_details)

    ablation = run_ablation()
    with open(RESULTS / "ablation.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ablation[0].keys()))
        writer.writeheader()
        writer.writerows(ablation)

    lines = ["## Test set results (15 images, 92 coins)", "",
             summary_table(summary), "",
             evaluation.markdown_table(test_details, "### Per-image counts")]
    if stress_details:
        lines += ["## Stress set (deliberately hard, outside the graded set)", "",
                  summary_table(stress_summary), "",
                  evaluation.markdown_table(stress_details, "### Per-image counts (stress)")]
    if real_details:
        lines += ["## Real photograph (scikit-image `data.coins()`, 24 coins)", "",
                  summary_table(real_summary), "",
                  evaluation.markdown_table(real_details, "### Per-image counts (real photo)")]
    lines += ["## Ablation: what each stage contributes", "",
              "| Variant | Exact counts | MAE | Count Accuracy |", "|---|---|---|---|"]
    for row in ablation:
        lines.append(f"| {row['variant']} | {row['exact']}/{row['images']} | "
                     f"{row['mae']:.2f} | {row['accuracy']*100:.1f}% |")
    lines += [
        "",
        "### Evaluation metric",
        "",
        "Count Accuracy = (1 - total absolute counting error / total ground-truth coins) percent.",
        "This is a counting-specific metric, not conventional classification accuracy. "
        "It can be negative when total counting error exceeds the total number of ground-truth coins.",
        "MAE = mean absolute counting error per image.",
        ""
    ]
    (RESULTS / "results_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    save_figures()

    print(summary_table(summary))
    print()
    for row in ablation:
        print(f"{row['variant']:<32} exact {row['exact']}/{row['images']}  "
              f"MAE {row['mae']:.2f}  acc {row['accuracy']*100:.1f}%")
    print(f"\nArtefacts written to {RESULTS}")


if __name__ == "__main__":
    sys.exit(main())
