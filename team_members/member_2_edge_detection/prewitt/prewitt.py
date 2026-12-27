"""Prewitt gradient operator - Member 2.

Techniques: the Prewitt kernels with equal weights, applied with cv2.filter2D
because OpenCV has no Prewitt function
(course Sobel/Prewitt/Canny lab: the hand-written Prewitt kernel).

Prewitt detects the same boundaries as Sobel with a smaller magnitude, because
it gives no extra weight to the centre row or column.
"""

from __future__ import annotations

import cv2
import numpy as np

from team_members.member_2_edge_detection.sobel import sobel

PREWITT_X = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
PREWITT_Y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)


def gradients(gray):
    """Prewitt Gx and Gy with the hand-written kernels and cv2.filter2D."""
    gx = cv2.filter2D(gray, cv2.CV_32F, PREWITT_X)
    gy = cv2.filter2D(gray, cv2.CV_32F, PREWITT_Y)
    return gx, gy


def magnitude(gx, gy):
    """G = sqrt(Gx^2 + Gy^2); shared with Sobel, so it is defined once there."""
    return sobel.magnitude(gx, gy)


def edge_strength(gray):
    """Convenience: Gx, Gy and the magnitude in one call."""
    gx, gy = gradients(gray)
    return gx, gy, magnitude(gx, gy)
