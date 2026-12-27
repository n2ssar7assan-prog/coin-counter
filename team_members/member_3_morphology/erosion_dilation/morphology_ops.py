"""Erosion, dilation and structuring elements - Member 3.

Responsibility: Member 3 owns morphological processing.
Techniques: erosion, dilation, elliptical / rectangular / cross structuring
elements, and the morphological gradient
(course Week 2: morphological transformations and structuring elements;
Week 5: boundary extraction, opening and closing).
"""

from __future__ import annotations

import cv2
import numpy as np

SHAPES = {
    "ellipse": cv2.MORPH_ELLIPSE,
    "rectangle": cv2.MORPH_RECT,
    "cross": cv2.MORPH_CROSS,
}


def structuring_element(size, shape="ellipse"):
    """Build a structuring element of the requested shape.

    The shape matters: a rectangle expands corners, a cross acts only
    horizontally and vertically, an ellipse matches a round object.  Coins are
    round, so every default in this project is elliptical.
    """
    size = max(1, int(size))
    return cv2.getStructuringElement(SHAPES.get(shape, cv2.MORPH_ELLIPSE), (size, size))


def erode(mask, size=5, shape="ellipse", iterations=1):
    """Erosion: keep a foreground pixel only where the element fits inside."""
    return cv2.erode(mask, structuring_element(size, shape), iterations=iterations)


def dilate(mask, size=5, shape="ellipse", iterations=1):
    """Dilation: grow the foreground by the shape of the element."""
    return cv2.dilate(mask, structuring_element(size, shape), iterations=iterations)


def dilate_with_kernel(mask, kernel):
    """Dilation with a kernel that was built once and reused (faster in loops)."""
    return cv2.dilate(mask, kernel)


def gradient(mask, size=5):
    """Morphological gradient = dilation - erosion (Week 5 boundary extraction)."""
    return cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, structuring_element(size))


def internal_boundary(mask, size=5):
    """Pixels removed by erosion: the inner side of the boundary."""
    return cv2.subtract(mask, erode(mask, size))


def external_boundary(mask, size=5):
    """Pixels added by dilation: the outer side of the boundary."""
    return cv2.subtract(dilate(mask, size), mask)
