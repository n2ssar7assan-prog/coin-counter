"""The preprocessing pipeline - Member 1 (team lead).

Member 1 owns the integration: this module wires the preprocessing functions
(grayscale, filtering, thresholding), Member 3's morphology and Member 4's
border-component filter into one chain, and returns every intermediate stage so
the GUI and the report can show them.

Course source: Week 2 (pipeline, point operations, thresholding, morphology)
and Week 5 (adaptive thresholding, hole filling).
"""

from __future__ import annotations

from team_members.member_1_team_leader.preprocessing import (
    filtering,
    grayscale,
    thresholding,
)
from team_members.member_3_morphology.opening_closing import cleaning
from team_members.member_4_coin_detection.connected_components import components


def preprocess(image, use_flattening=True, blur_method="gaussian", blur_kernel=5,
               threshold_method="otsu", block_size=51, c=-10, fixed_value=127,
               open_kernel=5, close_kernel=9, fill=True, drop_border=True):
    """Run the whole preprocessing chain and return every intermediate image.

    Returning the stages (instead of only the final mask) is what lets the GUI
    and the report show a before/after panel for every step.
    """
    gray = grayscale.to_gray(image)
    flattened = thresholding.flatten_illumination(gray) if use_flattening else gray.copy()
    smoothed = filtering.blur(flattened, method=blur_method, kernel_size=blur_kernel)
    mask = thresholding.threshold(
        smoothed,
        method=threshold_method,
        block_size=block_size,
        c=c,
        fixed_value=fixed_value,
    )
    cleaned = cleaning.clean_mask(mask, open_kernel=open_kernel, close_kernel=close_kernel)
    if fill:
        cleaned = cleaning.fill_holes(cleaned)
    if drop_border:
        cleaned = components.remove_border_objects(cleaned)
    return {
        "gray": gray,
        "flattened": flattened,
        "smoothed": smoothed,
        "mask": mask,
        "cleaned_mask": cleaned,
    }


def preprocess_with_params(image, params):
    """Convenience wrapper used by the detection pipeline."""
    return preprocess(
        image,
        use_flattening=params.use_flattening,
        blur_method=params.blur_method,
        blur_kernel=params.blur_kernel,
        threshold_method=params.threshold_method,
        block_size=params.block_size,
        c=params.c,
        open_kernel=params.open_kernel,
        close_kernel=params.close_kernel,
    )
