"""The data types a detector returns - Member 4.

Member 4 owns coin detection, so it also owns the small result objects that the
detection methods hand to Member 5's counting and visualisation code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """One detected coin, in pixel coordinates."""

    x: float
    y: float
    radius: float
    method: str = ""
    score: float = 0.0
    area: float = 0.0

    @property
    def center(self):
        return (self.x, self.y)


@dataclass
class DetectionResult:
    """Everything a method produced, including the stages worth showing."""

    method: str
    detections: list = field(default_factory=list)
    mask: np.ndarray | None = None
    edges: np.ndarray | None = None
    stages: dict = field(default_factory=dict)

    @property
    def count(self):
        return len(self.detections)
