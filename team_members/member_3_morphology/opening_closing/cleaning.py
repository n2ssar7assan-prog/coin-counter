"""Morphological opening, closing and hole filling - Member 3.

Techniques: opening (erosion then dilation) to delete white specks smaller than
the structuring element, closing (dilation then erosion) to repair dark gaps,
elliptical structuring elements, and hole filling
(course Week 2: opening and closing; Week 5: morphological boundary repair and
hole filling by reconstruction).
"""

from __future__ import annotations

import cv2
import numpy as np

from team_members.member_3_morphology.erosion_dilation import morphology_ops


def opening(mask, kernel_size=5, shape="ellipse"):
    """Opening: removes white details smaller than the element, keeps the rest."""
    kernel = morphology_ops.structuring_element(kernel_size, shape)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def closing(mask, kernel_size=9, shape="ellipse"):
    """Closing: fills dark gaps smaller than the element."""
    kernel = morphology_ops.structuring_element(kernel_size, shape)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def clean_mask(mask, open_kernel=5, close_kernel=5):
    """Opening then closing with an elliptical element.

    Opening deletes white specks that are smaller than the kernel (dust,
    highlights) and closing repairs small dark gaps inside a coin.  An ellipse
    is used because the objects are round.
    """
    cleaned = mask
    if open_kernel:
        cleaned = opening(cleaned, open_kernel)
    if close_kernel:
        cleaned = closing(cleaned, close_kernel)
    return cleaned


def fill_holes(mask):
    """Fill enclosed background holes by drawing filled external contours.

    This is the same result as the Week 5 morphological reconstruction hole
    filling, done with findContours + drawContours.  A coin with a dark
    engraved face can otherwise look like a ring and confuse the area filter.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled
