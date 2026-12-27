"""Distance transform, local maxima and the touching-coin split - Member 3.

Techniques: the Euclidean distance transform, local-maximum detection by
dilation, and connected-component labelling of the peaks
(course Week 5: distanceTransform, connected components, morphology).

Why this module exists: after thresholding, two touching coins form one white
blob, so counting connected components undercounts.  The distance transform of
that blob still has one peak per coin, because the distance from a coin centre
to the nearest background pixel is that coin's radius.  The peaks are therefore
the coin centres.
"""

from __future__ import annotations

import cv2
import numpy as np

from team_members.member_3_morphology.erosion_dilation import morphology_ops


def distance_map(mask):
    """Euclidean distance from every foreground pixel to the nearest background."""
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5)


def local_maxima(distance, window):
    """Keep the pixels that equal the maximum of their neighbourhood.

    A pixel that is the maximum of a window centred on it is a local peak.
    Dilating the distance map with that window and comparing gives the same
    answer with one pass of the course's own dilation operator.
    """
    window = max(3, int(window) | 1)
    kernel = morphology_ops.structuring_element(window)
    dilated = morphology_ops.dilate_with_kernel(distance.astype(np.float32), kernel)
    return distance >= dilated - 1e-4


def find_peaks(mask, expected_radius, min_depth_ratio=0.45, min_separation_ratio=1.2):
    """Return the coin centres inside a blob as (depth, x, y) tuples.

    depth is the distance-transform value at the peak, which is close to the
    coin radius.  Peaks closer together than min_separation_ratio * radius are
    merged, keeping the deeper one.
    """
    distance = distance_map(mask)
    if float(distance.max()) <= 0:
        return []
    peaks = local_maxima(distance, expected_radius * 0.9)
    peaks = np.uint8(peaks & (distance > expected_radius * min_depth_ratio)) * 255
    count, labels, _stats, centroids = cv2.connectedComponentsWithStats(peaks, connectivity=8)
    candidates = []
    for label in range(1, count):
        cx, cy = centroids[label]
        candidates.append((float(distance[labels == label].max()), float(cx), float(cy)))
    candidates.sort(reverse=True)
    kept = []
    for depth, cx, cy in candidates:
        if all(np.hypot(cx - kx, cy - ky) >= expected_radius * min_separation_ratio
               for _, kx, ky in kept):
            kept.append((depth, cx, cy))
    return kept


def split_touching(mask, expected_radius, min_peaks=2):
    """Split one merged blob into its coins.

    Returns a list of (x, y, radius, depth) tuples, or an empty list when the
    blob really is a single coin (fewer than min_peaks peaks).
    """
    peaks = find_peaks(mask, expected_radius)
    if len(peaks) < min_peaks:
        return []
    return [(cx, cy, depth * 1.15, depth) for depth, cx, cy in peaks]


def estimate_coin_radius(mask, params):
    """Estimate one coin radius from the distance transform of the mask.

    The contour-area median is unreliable as soon as several coins touch,
    because the merged blob is counted as one very large object.  The distance
    transform does not have that problem: its value at a coin centre is that
    coin's radius whether the coin stands alone or touches its neighbour.  The
    99.5th percentile of the distance map is therefore a good single-coin
    radius, and it is robust to a few stray pixels.
    """
    if mask is None:
        return 20.0
    if not np.any(mask):
        return float(min(mask.shape[:2])) * 0.05
    distance = distance_map(mask)
    radius = float(np.percentile(distance[distance > 0], 99.5))
    if radius < 3:
        min_area, max_area = params.area_limits(mask.shape)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        radii = [np.sqrt(cv2.contourArea(c) / np.pi) for c in contours
                 if min_area <= cv2.contourArea(c) <= max_area]
        radius = float(np.median(radii)) if radii else float(min(mask.shape[:2])) * 0.05
    return radius
