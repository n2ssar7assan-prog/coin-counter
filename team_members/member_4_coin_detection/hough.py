"""Hough circle detection - Member 4 (technique outside the course sections).

The Hough circle transform is NOT part of the course material.  It is included
because the project brief asked for it explicitly, it is never the default
method, and README section 3.10 says so plainly.

How it works: every edge pixel votes for all the circle centres that could have
produced it.  With an unknown radius the accumulator is three-dimensional
(x, y, r) and its peaks are the detected circles.  cv2.HOUGH_GRADIENT uses the
edge direction to vote along a line instead of a whole circle.
"""

from __future__ import annotations

import cv2
import numpy as np

from team_members.member_4_coin_detection import detection


def detect_hough_circles(gray, expected_radius, params):
    """Return a list of Detection objects from cv2.HoughCircles.

    The radius range is derived from the radius estimated on the segmentation
    mask, which keeps this method comparable with the other two on the same
    photograph.
    """
    blurred = cv2.medianBlur(gray, 5)
    min_radius = int(max(4, expected_radius * (1 - params.radius_slack)))
    max_radius = int(expected_radius * (1 + params.radius_slack) * 1.35)
    if max_radius <= min_radius:
        max_radius = min_radius + 2

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=params.hough_dp,
        minDist=max(8.0, expected_radius * params.hough_min_dist_factor),
        param1=params.hough_param1,
        param2=params.hough_param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    found = []
    if circles is not None:
        for x, y, radius in np.round(circles[0]).astype(int):
            found.append(detection.Detection(float(x), float(y), float(radius),
                                             method="hough", score=1.0))
    return found, (min_radius, max_radius)
