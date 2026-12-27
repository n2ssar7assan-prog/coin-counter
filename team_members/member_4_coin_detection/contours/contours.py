"""Contour extraction and the course detection method - Member 4.

Techniques: findContours with RETR_EXTERNAL and CHAIN_APPROX_SIMPLE, the area
filter, the convex-hull solidity filter, the circularity filter and the
centroid from moments
(course Week 5: contours, contourArea, convex hull; Week 11A: moments).

This is the detector of the main, course-based method.  It asks Member 3's
distance-transform split for help when a blob looks like several coins, and
Member 4's own shape descriptors decide whether what is left is a coin.
"""

from __future__ import annotations

import cv2
import numpy as np

from team_members.member_3_morphology.distance_transform import splitting
from team_members.member_4_coin_detection import detection
from team_members.member_4_coin_detection.moments import moments
from team_members.member_4_coin_detection.shape_analysis import shape


def find_contours(mask):
    """Outer contours of every white blob (RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)."""
    contours, _hierarchy = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return contours


def contour_mask(contour, shape_of_mask):
    """A mask that contains only this contour, filled solid."""
    canvas = np.zeros(shape_of_mask, dtype=np.uint8)
    cv2.drawContours(canvas, [contour], -1, 255, thickness=cv2.FILLED)
    return canvas


def find_coin_contours(mask, params, expected_radius):
    """Return (detections, rejected_counts) for one binary mask.

    The loop is deliberately explicit, because every branch is a decision the
    report has to defend: too small, too large, several coins stuck together,
    not solid enough, not round enough, accepted.
    """
    min_area, max_area = params.area_limits(mask.shape)
    detections = []
    rejected = {"small": 0, "large": 0, "solidity": 0, "circularity": 0}

    for contour in find_contours(mask):
        contour_area = shape.area(contour)
        if contour_area < min_area:
            rejected["small"] += 1
            continue
        if contour_area > max_area:
            rejected["large"] += 1
            continue

        # A blob that is concave or much larger than one coin is probably
        # several coins stuck together: try to split it into its centres.
        if shape.looks_like_several_coins(contour, params, expected_radius):
            split = splitting.split_touching(
                contour_mask(contour, mask.shape), expected_radius
            )
            if len(split) >= 2:
                for cx, cy, radius, depth in split:
                    detections.append(
                        detection.Detection(cx, cy, radius, method="contour", score=depth)
                    )
                continue

        if shape.solidity(contour) < params.min_solidity:
            rejected["solidity"] += 1
            continue
        if shape.circularity(contour) < params.min_circularity:
            rejected["circularity"] += 1
            continue

        centre = moments.centroid(contour)
        if centre is None:
            continue
        cx, cy = centre
        detections.append(
            detection.Detection(
                cx, cy, float(np.sqrt(contour_area / np.pi)),
                method="contour", score=shape.solidity(contour), area=contour_area,
            )
        )
    return detections, rejected
