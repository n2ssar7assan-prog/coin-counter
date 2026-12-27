"""Shape descriptors used to reject non-coins - Member 4.

Techniques: contour area, the convex hull, solidity (area / hull area) and
circularity from the perimeter
(course Week 5: convex hull, contourArea, shape description).

Solidity is the most useful descriptor in the project: a disc scores close to
1.0, a crescent made by two overlapping coins scores well below it, and a row
of touching coins scores around 0.6.  That is what tells the detector "this
blob is not one coin".
"""

from __future__ import annotations

import cv2
import numpy as np


def area(contour):
    """Area enclosed by a contour, in pixels (cv2.contourArea)."""
    return cv2.contourArea(contour)


def hull_area(contour):
    """Area of the smallest convex region that contains the contour."""
    return cv2.contourArea(cv2.convexHull(contour))


def solidity(contour):
    """area / hull_area, in [0, 1]. 1.0 means the shape is convex."""
    hull = hull_area(contour)
    if hull <= 0:
        return 0.0
    return area(contour) / hull


def circularity(contour):
    """4*pi*area / perimeter^2. 1.0 for a perfect circle, falling towards 0."""
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return 0.0
    return 4.0 * np.pi * area(contour) / (perimeter ** 2)


def is_plausible_coin(contour, params):
    """True when the contour passes the solidity and circularity thresholds."""
    if solidity(contour) < params.min_solidity:
        return False
    return circularity(contour) >= params.min_circularity


def looks_like_several_coins(contour, params, expected_radius):
    """True when the blob is concave or clearly larger than a single coin.

    Such a blob is a candidate for the distance-transform split instead of
    being rejected: two touching coins have low solidity, and a merged cluster
    has an area well above the area of one coin.
    """
    if solidity(contour) < params.split_low_solidity:
        return True
    return area(contour) > params.split_area_ratio * np.pi * expected_radius ** 2
