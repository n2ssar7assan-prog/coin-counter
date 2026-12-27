"""Connected-component analysis - Member 4.

Techniques: connectedComponentsWithStats, component labelling, per-component
area and bounding box, and filtering components by position
(course Week 2 and Week 5: connected components).
"""

from __future__ import annotations

import cv2


def remove_border_objects(mask, margin=2):
    """Delete components that touch the image border.

    A coin cut in half by the frame is not a coin the system can count, and
    the truncated blob also breaks the area statistics.  Components that
    touch the border are cleared.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    height, width = mask.shape[:2]
    cleaned = mask.copy()
    for label in range(1, count):
        left, top, comp_width, comp_height, _area = stats[label]
        touches = (
            left <= margin
            or top <= margin
            or left + comp_width >= width - margin
            or top + comp_height >= height - margin
        )
        if touches:
            cleaned[labels == label] = 0
    return cleaned
