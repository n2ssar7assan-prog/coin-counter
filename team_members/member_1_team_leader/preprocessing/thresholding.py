"""Illumination flattening and thresholding - Member 1 (team lead).

Techniques: point operations (division by a blurred background), histogram-based
automatic thresholding with Otsu, and adaptive Gaussian thresholding
(course Week 2: histograms, Otsu; Week 5: adaptive thresholding).
"""

from __future__ import annotations

import cv2
import numpy as np


def estimate_background(gray, sigma=None):
    """Estimate the slowly varying illumination with a heavy Gaussian blur.

    A Gaussian blur with a large sigma averages the coins away and keeps only
    the lighting trend; dividing the image by that trend is a point operation.
    Both pieces are Week 2 material (neighbourhood filtering + point
    operations), so this is a composition of taught primitives rather than a
    new algorithm.  The blur runs on a quarter-size copy, which is four times
    cheaper and changes nothing visible.
    """
    height, width = gray.shape[:2]
    if sigma is None:
        sigma = max(height, width) / 14.0
    small = cv2.resize(gray, (max(1, width // 4), max(1, height // 4)),
                       interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), max(1.0, sigma / 4.0))
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def flatten_illumination(gray, kernel_size=None):
    """Divide the image by its background estimate and rescale to 0-255."""
    background = estimate_background(gray, kernel_size)
    background = np.where(background == 0, 1, background).astype(np.float32)
    flattened = gray.astype(np.float32) / background
    flattened = cv2.normalize(flattened, None, 0, 255, cv2.NORM_MINMAX)
    return flattened.astype(np.uint8)


def ensure_foreground_polarity(mask):
    """Make sure the coins are the white region.

    A photograph of dark coins on a white table would otherwise give an
    inverted mask.  The image border is almost always background, so if the
    border is mostly white the mask is inverted.
    """
    border = np.concatenate(
        [mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]]
    )
    if float(np.mean(border)) > 127.0:
        return cv2.bitwise_not(mask)
    return mask


def threshold(gray, method="otsu", block_size=51, c=-10, fixed_value=127):
    """Segment the coins from the background.

    method="otsu"     : one global threshold chosen from the histogram
                        (Week 2).  Needs roughly even lighting.
    method="adaptive" : a threshold per pixel from its local Gaussian mean
                        (Week 5), which survives a shadow or a lamp on one side.
    method="fixed"    : a threshold you choose by hand, for comparison.
    """
    if method == "adaptive":
        block_size = int(block_size) | 1
        block_size = max(3, block_size)
        mask = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            c,
        )
    elif method == "fixed":
        _, mask = cv2.threshold(gray, fixed_value, 255, cv2.THRESH_BINARY)
    else:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ensure_foreground_polarity(mask)
