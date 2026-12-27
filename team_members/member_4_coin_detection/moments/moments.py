"""Image moments and the centroid - Member 4.

Techniques: raw moments, the area from M00, the centroid from M10/M00 and
M01/M00, and the second-order central moments
(course Week 11A: moments, centroid, central moments and orientation).

The centroid is what the program draws and numbers, and what the evaluation
uses to decide whether a detection matches a real coin.
"""

from __future__ import annotations

import cv2
import numpy as np


def moments_of(contour):
    """cv2.moments for one contour."""
    return cv2.moments(contour)


def centroid(contour):
    """Return (x, y) of the centroid, or None for a degenerate contour.

    M00 is the area, M10 and M01 are the sums of the x and y coordinates, so
    dividing each total by the area gives the average position.
    """
    moments = moments_of(contour)
    if moments["m00"] == 0:
        return None
    return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


def area_from_moments(contour):
    """M00, the number of foreground pixels inside the contour."""
    return moments_of(contour)["m00"]


def orientation(contour):
    """Angle of the major axis in degrees, in [-90, 90).

    Only meaningful for a stretched object: a disc has mu20 almost equal to
    mu02, so the angle of a round coin is unstable and should not be reported.
    """
    moments = moments_of(contour)
    if moments["m00"] == 0:
        return 0.0
    return 0.5 * np.degrees(np.arctan2(
        2 * moments["mu11"], moments["mu20"] - moments["mu02"]
    ))
