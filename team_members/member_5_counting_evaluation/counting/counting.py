"""Duplicate removal and the count - Member 5.

Techniques: proximity-based duplicate suppression (one coin must not be
reported twice) and the per-image score record used by the results tables.

Counting looks trivial - len(detections) - until two methods return duplicates
or a split blob is reported twice.  This module owns that cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def merge_detections(detections, overlap_factor=0.7):
    """Remove duplicates that describe the same coin.

    Two detections are the same coin when their centres are closer than
    overlap_factor times the mean of their radii.  The stronger detection
    (higher score) wins, so the better-fitting circle survives.
    """
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept = []
    for candidate in ordered:
        duplicate = False
        for existing in kept:
            distance = np.hypot(candidate.x - existing.x, candidate.y - existing.y)
            if distance < overlap_factor * 0.5 * (candidate.radius + existing.radius):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def count(detections):
    """The number of coins in a merged detection list."""
    return len(detections)


@dataclass
class Score:
    """One row of the results table."""

    image: str
    method: str
    truth: int
    predicted: int

    @property
    def error(self):
        return self.predicted - self.truth

    @property
    def absolute_error(self):
        return abs(self.error)

    @property
    def exact(self):
        return self.error == 0

    @property
    def relative_error(self):
        if self.truth == 0:
            return 0.0 if self.predicted == 0 else 1.0
        return self.absolute_error / self.truth


def summarize(scores):
    """Aggregate a list of Score objects into the numbers the README quotes."""
    if not scores:
        return {}
    truths = np.array([s.truth for s in scores], dtype=float)
    predictions = np.array([s.predicted for s in scores], dtype=float)
    errors = np.abs(predictions - truths)
    return {
        "images": len(scores),
        "exact_count": int(sum(1 for s in scores if s.exact)),
        "exact_rate": float(sum(1 for s in scores if s.exact) / len(scores)),
        "mean_absolute_error": float(errors.mean()),
        "total_truth": int(truths.sum()),
        "total_predicted": int(predictions.sum()),
        "accuracy": float(1.0 - errors.sum() / truths.sum()) if truths.sum() else 0.0,
        "worst_error": int(errors.max()),
    }
