"""Evaluation metrics and the results tables - Member 5.

Techniques: one-to-one greedy matching between predicted centres and true
centres, precision / recall / F1 from that matching, and the per-image and
summary tables the report quotes.

The matching rule: a detection is a true positive when its centre is within half
a coin radius of an unmatched true centre.  That is the usual rule for a
counting detector, and it is stricter than comparing counts, because a method
can return the right number of coins in the wrong places.
"""

from __future__ import annotations

import csv
import json

import numpy as np


def match_centres(predicted, truth_centres, tolerance):
    """Return (true_positives, false_positives, false_negatives)."""
    unmatched = list(range(len(truth_centres)))
    true_positives = 0
    for detection in sorted(predicted, key=lambda d: d.score, reverse=True):
        best_index = None
        best_distance = None
        for index in unmatched:
            tx, ty = truth_centres[index]
            distance = float(np.hypot(detection.x - tx, detection.y - ty))
            if distance <= tolerance and (best_distance is None or distance < best_distance):
                best_distance = distance
                best_index = index
        if best_index is not None:
            unmatched.remove(best_index)
            true_positives += 1
    false_positives = len(predicted) - true_positives
    false_negatives = len(truth_centres) - true_positives
    return true_positives, false_positives, false_negatives


def precision_recall(true_positives, false_positives, false_negatives):
    """Precision, recall and F1 from the three counts."""
    precision = (true_positives / (true_positives + false_positives)
                 if (true_positives + false_positives) else 0.0)
    recall = (true_positives / (true_positives + false_negatives)
              if (true_positives + false_negatives) else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def load_ground_truth(path):
    """Read a *_ground_truth.json file: counts, true centres and notes."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def tolerance_for(entry):
    """Half the median coin radius of one ground-truth entry."""
    radii = [coin["radius"] for coin in entry.get("coins", [])] or [30.0]
    return 0.5 * float(np.median(radii))


def write_scores_csv(rows, path):
    """Write the per-image table so the numbers can be checked by anyone."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows, caption, methods=("contour", "blob", "hough")):
    """Render the per-image results as a Markdown table for the README."""
    by_image = {}
    for row in rows:
        by_image.setdefault(row["image"], {})[row["method"]] = row
    lines = [caption, "",
             "| Image | True | Course method | Blob (LoG) | Hough |",
             "|---|---|---|---|---|"]
    for image in sorted(by_image):
        group = by_image[image]
        truth = next(iter(group.values()))["truth"]
        cells = []
        for method in methods:
            entry = group.get(method)
            if entry is None:
                cells.append("-")
            else:
                mark = "" if entry["error"] == 0 else (" +" if entry["error"] > 0 else " -")
                cells.append(f"{entry['predicted']}{mark}")
        lines.append(f"| `{image}` | {truth} | " + " | ".join(cells) + " |")
    lines += ["", "`+` over-count, `-` under-count.", ""]
    return "\n".join(lines)
