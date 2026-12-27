"""Command line entry point.

Examples
--------
    python main.py --input test_images --method contour
    python main.py --input input_images/coins_01.png --method all --save-stages
    python main.py --input test_images --method contour --threshold adaptive
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2

from src import pipeline
from team_members.member_5_counting_evaluation.counting import counting
from team_members.member_5_counting_evaluation.evaluation import evaluation
from team_members.member_5_counting_evaluation.visualization import visualization

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(target):
    """Return a sorted list of image paths from a file or a folder."""
    path = Path(target)
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED:
            raise SystemExit(f"Unsupported file type: {path.suffix}. Use one of {sorted(SUPPORTED)}.")
        return [path]
    if path.is_dir():
        images = [p for p in sorted(path.iterdir()) if p.suffix.lower() in SUPPORTED]
        if not images:
            raise SystemExit(f"No images found in {path}. Supported: {sorted(SUPPORTED)}.")
        return images
    raise SystemExit(f"Input path does not exist: {target}")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="Detect and count coins in images using classical image processing."
    )
    parser.add_argument("--input", "-i", default="data/input_images",
                        help="Image file or folder of images (default: data/input_images).")
    parser.add_argument("--method", "-m", default="contour",
                        choices=["contour", "blob", "hough", "all"],
                        help="Detection method (default: contour, the course method).")
    parser.add_argument("--output", "-o", default="output_images",
                        help="Folder for the annotated results (default: output_images).")
    parser.add_argument("--threshold", "-t", default="otsu", choices=["otsu", "adaptive", "fixed"],
                        help="Segmentation threshold (default: otsu).")
    parser.add_argument("--no-flatten", action="store_true",
                        help="Skip the illumination flattening step.")
    parser.add_argument("--save-stages", action="store_true",
                        help="Also save the preprocessing stages and the edge map.")
    parser.add_argument("--csv", default=None,
                        help="Optional path for a CSV file with the measured counts.")
    parser.add_argument("--quiet", "-q", action="store_true", help="Only print the final counts.")
    return parser.parse_args(argv)


def main(argv=None):
    arguments = parse_arguments(argv)
    images = collect_images(arguments.input)
    methods = list(pipeline.METHODS) if arguments.method == "all" else [arguments.method]

    params = pipeline.Params()
    params.threshold_method = arguments.threshold
    params.use_flattening = not arguments.no_flatten

    output_dir = Path(arguments.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    scores = []
    failures = []
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            failures.append(str(image_path))
            print(f"[skip] could not read {image_path}")
            continue

        for method in methods:
            result = pipeline.count_coins(image, method=method, params=params)
            overlay = visualization.draw_detections(
                image, result.detections, count=result.count, method_label=method
            )
            stem = f"{image_path.stem}_{method}"
            visualization.save(output_dir / f"{stem}.png", overlay)

            if arguments.save_stages:
                panel = visualization.stage_panel(result.stages)
                visualization.save(output_dir / f"{stem}_stages.png", panel)
                if result.edges is not None:
                    visualization.save(
                        output_dir / f"{stem}_edges.png",
                        cv2.cvtColor(result.edges, cv2.COLOR_GRAY2BGR),
                    )

            scores.append(
                counting.Score(
                    image=image_path.name, method=method, truth=0, predicted=result.count
                )
            )
            if not arguments.quiet:
                print(f"{image_path.name:<34} {method:<8} coins = {result.count}")

    if arguments.csv and scores:
        evaluation.write_scores_csv([{"image": s.image, "method": s.method, "truth": s.truth, "predicted": s.predicted, "error": s.error, "absolute_error": s.absolute_error, "exact": int(s.exact)} for s in scores], arguments.csv)

    print()
    print(f"Processed {len(images) - len(failures)} image(s), {len(scores)} run(s).")
    print(f"Results written to {output_dir.resolve()}")
    if failures:
        print("Images that could not be read:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
