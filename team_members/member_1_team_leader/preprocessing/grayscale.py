"""Grayscale conversion and image loading - Member 1 (team lead).

Responsibility: Member 1 owns preprocessing and integration.
Techniques: image acquisition, colour channels, grayscale conversion
(course Week 2: channels and bit depth).
"""

from __future__ import annotations

import cv2


def load_image(path):
    """Read an image from disk and fail loudly if it cannot be read."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {path}. Check the path and the file extension "
            "(supported: .jpg, .jpeg, .png, .bmp, .tif, .tiff)."
        )
    return image


def to_gray(image):
    """Colour -> single channel grayscale (Week 2: channels and bit depth)."""
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
