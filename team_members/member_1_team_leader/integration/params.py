"""Shared configuration for the whole system - Member 1 (team lead).

Every tunable number in the project lives here and nowhere else, so that the
command line, the GUI and the evaluation script all run the same settings.
Member 1 owns this file as the integrator: the other members read the values
they need instead of hard-coding their own.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Params:
    """All tunable numbers, with the defaults the report used."""

    # --- preprocessing (Member 1) ---
    use_flattening: bool = True
    blur_method: str = "gaussian"
    blur_kernel: int = 5
    threshold_method: str = "otsu"
    block_size: int = 51
    c: int = -10
    # --- morphology (Member 3) ---
    open_kernel: int = 5
    close_kernel: int = 9
    # --- shape filters (Member 4) ---
    min_area_fraction: float = 0.0004
    max_area_fraction: float = 0.20
    min_solidity: float = 0.86
    min_circularity: float = 0.55
    # --- touching-coin splitting (Member 3) ---
    split_low_solidity: float = 0.94
    split_area_ratio: float = 1.45
    # --- blob_log (Member 5) ---
    blob_threshold: float = 0.06
    blob_num_sigma: int = 10
    # --- hough circles (Member 4) ---
    hough_dp: float = 1.0
    hough_param1: int = 120
    hough_param2: int = 32
    hough_min_dist_factor: float = 1.1
    # --- radius search window, shared by all three methods ---
    radius_slack: float = 0.55

    def area_limits(self, shape):
        """Smallest and largest acceptable blob area, in pixels.

        Expressed as a fraction of the image area so the same defaults work at
        any resolution.  Both the shape filters (Member 4) and the radius
        estimator (Member 3) use this one definition.
        """
        image_area = float(shape[0] * shape[1])
        return image_area * self.min_area_fraction, image_area * self.max_area_fraction
