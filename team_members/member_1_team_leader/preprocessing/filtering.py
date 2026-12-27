"""Neighbourhood filtering - Member 1 (team lead).

Techniques: convolution, Gaussian smoothing and the median filter
(course Week 2: convolution, filter2D, median filtering).
"""

from __future__ import annotations

import cv2


def blur(gray, method="gaussian", kernel_size=5, sigma=0):
    """Smooth the image before thresholding (Week 2: convolution / median).

    Gaussian blur is the default because it is a weighted average that keeps
    coin boundaries reasonably sharp.  The median filter is offered as well
    because the Week 2 notebook shows it is the right tool for salt-and-pepper
    noise, which a phone camera in low light produces.
    """
    kernel_size = int(kernel_size)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel_size = max(3, kernel_size)
    if method == "median":
        return cv2.medianBlur(gray, kernel_size)
    if method == "none":
        return gray.copy()
    return cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigma)
