"""Sobel gradient operator - Member 2.

Responsibility: Member 2 owns edge detection.
Techniques: the 3x3 derivative kernels, the Sobel operator with its weight-2
centre row/column, gradient magnitude and gradient direction
(course Sobel/Prewitt/Canny lab: gradient kernels, cv2.Sobel, cv2.magnitude).

Gx measures change from left to right (a large Gx marks a vertical edge);
Gy measures change from top to bottom (a large Gy marks a horizontal edge).
"""

from __future__ import annotations

import cv2
import numpy as np

# Hand-written kernels from the lab notebook.
SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)


def gradients(gray, ksize=3):
    """Sobel Gx and Gy as signed floats, so negative slopes survive."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    return gx, gy


def magnitude(gx, gy):
    """G = sqrt(Gx^2 + Gy^2), the edge strength."""
    return cv2.magnitude(gx.astype(np.float32), gy.astype(np.float32))


def direction(gx, gy):
    """theta = atan2(Gy, Gx) in degrees; atan2 keeps the correct quadrant."""
    return np.degrees(np.arctan2(gy.astype(np.float64), gx.astype(np.float64)))


def edge_strength(gray, ksize=3):
    """Convenience: Gx, Gy and the magnitude in one call."""
    gx, gy = gradients(gray, ksize)
    return gx, gy, magnitude(gx, gy)
