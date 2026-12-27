"""Multi-scale blob detection with the Laplacian of Gaussian - Member 5.

Responsibility: Member 5 owns blob detection, counting, evaluation and
visualisation.
Techniques: blob_log from scikit-image, which blurs the image at several scales,
applies the Laplacian at each and keeps local maxima across space and scale
(course Week 11A: blob_log / blob_dog / blob_doh on a coin image).

blob_log finds bright spots on a dark background, so the image and its inverse
are both processed and the polarity with the stronger inside-minus-surround
contrast wins.  That is what makes the method work on a dark coin on white
paper and on a bright coin on a dark mat.
"""

from __future__ import annotations

import cv2
import numpy as np

from team_members.member_4_coin_detection import detection


def blob_contrast(gray, blob):
    """Mean intensity inside the blob minus the mean in a ring around it."""
    row, column, sigma = blob
    radius = max(2, int(round(np.sqrt(2) * sigma)))
    mask = np.zeros_like(gray)
    cv2.circle(mask, (int(column), int(row)), radius, 255, -1)
    ring = np.zeros_like(gray)
    cv2.circle(ring, (int(column), int(row)), int(radius * 1.6), 255, -1)
    cv2.circle(ring, (int(column), int(row)), radius, 0, -1)
    inside = gray[mask > 0]
    outside = gray[ring > 0]
    if inside.size == 0 or outside.size == 0:
        return 0.0
    return float(np.mean(inside)) - float(np.mean(outside))


def sigma_range(expected_radius, params):
    """Smallest and largest blur scale to try, from the estimated coin radius.

    The scale range must contain the real coin radius, or the detector either
    misses the coins or finds their engraved details instead.
    """
    min_sigma = max(1.5, expected_radius * (1 - params.radius_slack) / np.sqrt(2))
    max_sigma = max(min_sigma + 1.0, expected_radius * (1 + params.radius_slack) / np.sqrt(2))
    return min_sigma, max_sigma


def detect_blobs(gray, expected_radius, params, detector="log"):
    """Return (detections, sigma_range) for one flattened grayscale image."""
    from skimage.feature import blob_dog, blob_doh, blob_log

    functions = {"log": blob_log, "dog": blob_dog, "doh": blob_doh}
    function = functions[detector]
    min_sigma, max_sigma = sigma_range(expected_radius, params)

    kwargs = dict(min_sigma=float(min_sigma), max_sigma=float(max_sigma), overlap=0.5)
    if detector == "doh":
        kwargs["threshold"] = params.blob_threshold / 12.0
        kwargs["num_sigma"] = params.blob_num_sigma
    elif detector == "dog":
        kwargs["threshold"] = params.blob_threshold
    else:
        kwargs["threshold"] = params.blob_threshold
        kwargs["num_sigma"] = params.blob_num_sigma

    best = []
    best_contrast = -1e9
    for candidate_image in (gray, cv2.bitwise_not(gray)):
        try:
            blobs = function(candidate_image.astype(np.float32) / 255.0, **kwargs)
        except TypeError:  # older scikit-image without num_sigma for this detector
            kwargs.pop("num_sigma", None)
            blobs = function(candidate_image.astype(np.float32) / 255.0, **kwargs)
        if len(blobs) == 0:
            continue
        contrasts = np.array([blob_contrast(gray, blob) for blob in blobs])
        score = float(np.mean(np.abs(contrasts)))
        if score > best_contrast:
            best_contrast = score
            best = list(zip(blobs, contrasts))

    min_radius = max(4.0, expected_radius * (1 - params.radius_slack))
    max_radius = expected_radius * (1 + params.radius_slack) * 1.35
    detections = []
    for (row, column, sigma), contrast in best:
        radius = float(np.sqrt(2) * sigma)
        if not (min_radius <= radius <= max_radius):
            continue
        if abs(contrast) < 6.0:
            continue
        detections.append(
            detection.Detection(float(column), float(row), radius,
                                method="blob", score=float(abs(contrast)))
        )
    return detections, (float(min_sigma), float(max_sigma))
