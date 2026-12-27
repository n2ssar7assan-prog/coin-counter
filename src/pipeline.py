"""The application pipeline: every member's module, wired together.

Owner: Member 1 (team lead), who owns integration.  This is the only place
where the three detection methods are assembled, so the command line, the GUI
and the evaluation script all run exactly the same code.

    image -> preprocessing (Member 1) -> mask
          -> morphology + distance transform (Member 3)
          -> contours, shape analysis, moments, Hough (Member 4)
          -> blob detection, counting, evaluation, visualisation (Member 5)
          -> edges for display and boundary checks (Member 2)
"""

from __future__ import annotations

from team_members.member_1_team_leader.integration import params as params_module
from team_members.member_1_team_leader.integration import pipeline as preprocessing_pipeline
from team_members.member_2_edge_detection.canny import canny
from team_members.member_3_morphology.distance_transform import splitting
from team_members.member_4_coin_detection import detection, hough
from team_members.member_4_coin_detection.contours import contours
from team_members.member_5_counting_evaluation.blob_detection import blob_log
from team_members.member_5_counting_evaluation.counting import counting

Params = params_module.Params
Detection = detection.Detection
DetectionResult = detection.DetectionResult

METHODS = ("contour", "blob", "hough")


def detect_contours(image, params=None):
    """Course method: threshold, morphology, contours, shape filters, moments."""
    params = params or Params()
    stages = preprocessing_pipeline.preprocess_with_params(image, params)
    mask = stages["cleaned_mask"]

    expected_radius = splitting.estimate_coin_radius(mask, params)
    detections, rejected = contours.find_coin_contours(mask, params, expected_radius)

    stages["rejected"] = rejected
    stages["expected_radius"] = expected_radius
    edge_map = canny.canny_edges(
        stages["smoothed"], *canny.auto_canny_thresholds(stages["smoothed"])
    )
    return DetectionResult("contour", detections, mask=mask, edges=edge_map, stages=stages)


def detect_blobs(image, params=None, detector="log"):
    """Week 11A method: multi-scale blob detection on the flattened image."""
    params = params or Params()
    stages = preprocessing_pipeline.preprocess_with_params(image, params)
    expected_radius = splitting.estimate_coin_radius(stages["cleaned_mask"], params)
    detections, sigma_range = blob_log.detect_blobs(
        stages["flattened"], expected_radius, params, detector=detector
    )
    stages["sigma_range"] = sigma_range
    stages["expected_radius"] = expected_radius
    return DetectionResult("blob", detections, mask=stages["cleaned_mask"],
                           edges=None, stages=stages)


def detect_hough(image, params=None):
    """Third method: Hough circles (outside the course sections)."""
    params = params or Params()
    stages = preprocessing_pipeline.preprocess_with_params(image, params)
    expected_radius = splitting.estimate_coin_radius(stages["cleaned_mask"], params)
    detections, radius_range = hough.detect_hough_circles(
        stages["flattened"], expected_radius, params
    )
    stages["expected_radius"] = expected_radius
    stages["radius_range"] = radius_range
    edge_map = canny.canny_edges(
        stages["flattened"], *canny.auto_canny_thresholds(stages["flattened"])
    )
    return DetectionResult("hough", detections, mask=stages["cleaned_mask"],
                           edges=edge_map, stages=stages)


def detect(image, method="contour", params=None):
    """Dispatch to one of the three methods."""
    if method == "contour":
        return detect_contours(image, params)
    if method == "blob":
        return detect_blobs(image, params)
    if method == "hough":
        return detect_hough(image, params)
    raise ValueError(f"Unknown method {method!r}. Choose one of {METHODS}.")


def count_coins(image, method="contour", params=None, merge=True):
    """Run one method and return the merged detection list.

    This is the single entry point used by main.py, app.py and evaluate.py.
    """
    result = detect(image, method=method, params=params)
    if merge:
        result.detections = counting.merge_detections(result.detections)
    return result
