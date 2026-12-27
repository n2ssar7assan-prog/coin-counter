"""Canny edge detector and edge analysis - Member 2.

Techniques: the five Canny stages (Gaussian smoothing, Sobel gradients,
non-maximum suppression, double threshold, hysteresis), median-based automatic
threshold selection, closing an edge map into a filled region, and measuring how
much of a circle outline sits on a real edge
(course Sobel/Prewitt/Canny lab: every Canny stage and its parameters).

Canny returns a thin, one-pixel edge map, not a filled region: the Week 5
notebook warns about exactly that, which is why edge_mask() has to close the
edges before they can enclose an object.
"""

from __future__ import annotations

import cv2
import numpy as np


def canny_edges(gray, low=50, high=150, aperture=3):
    """One OpenCV call for the whole five-stage detector."""
    return cv2.Canny(gray, low, high, apertureSize=aperture, L2gradient=True)


def auto_canny_thresholds(gray):
    """Thresholds from the median intensity of the image.

    The lab says thresholds are not universal and must follow the image
    contrast; this applies that rule with the standard median estimate,
    low = 0.66 * median and high = 1.33 * median.
    """
    median = float(np.median(gray))
    low = int(max(0, 0.66 * median))
    high = int(min(255, max(low + 10, 1.33 * median)))
    return low, high


def edge_mask(gray, low=None, high=None, close_kernel=7):
    """Close a thin edge map and fill the enclosed regions.

    Returns (filled_mask, edge_map).  Useful when the histogram is not bimodal
    and thresholding cannot produce a region on its own.
    """
    if low is None or high is None:
        low, high = auto_canny_thresholds(gray)
    edges = canny_edges(gray, low, high)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (int(close_kernel) | 1, int(close_kernel) | 1)
    )
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(gray)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled, edges


def boundary_agreement(edges, center, radius, band=3):
    """Fraction of a circle outline that lies on a Canny edge.

    A real coin rim produces a strong circular edge; a shadow or a printed
    label does not.  The circle is sampled at 72 points and each sample is
    checked against a small band around the edge map.
    """
    height, width = edges.shape[:2]
    cx, cy = center
    hits = 0
    samples = 72
    for index in range(samples):
        angle = 2.0 * np.pi * index / samples
        x = int(round(cx + radius * np.cos(angle)))
        y = int(round(cy + radius * np.sin(angle)))
        if not (0 <= x < width and 0 <= y < height):
            continue
        patch = edges[
            max(0, y - band):min(height, y + band + 1),
            max(0, x - band):min(width, x + band + 1),
        ]
        if patch.size and np.any(patch > 0):
            hits += 1
    return hits / float(samples)
