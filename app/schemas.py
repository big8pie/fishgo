"""Data structures shared between backend modules."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0


@dataclass
class FishState:
    """Persistent state for one numbered fish."""

    track_id: int
    display_id: int
    label: str
    color: tuple[int, int, int]
    bbox: tuple[float, float, float, float]
    center_px: tuple[float, float]
    world_cm: Optional[tuple[float, float]] = None
    total_distance_cm: float = 0.0
    speed_cm_s: float = 0.0
    trail_px: list[tuple[float, float]] = field(default_factory=list)
    trail_cm: list[tuple[float, float]] = field(default_factory=list)
    last_seen: float = 0.0
    last_frame: int = 0
    missing_frames: int = 0
    feature: Optional[np.ndarray] = None
    active: bool = True

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "id": self.display_id,
            "code": f"F{self.display_id:02d}",
            "label": self.label,
            "color": "#%02x%02x%02x" % (self.color[2], self.color[1], self.color[0]),
            "bbox": [round(v, 1) for v in self.bbox],
            "center": [round(v, 1) for v in self.center_px],
            "world_cm": [round(v, 2) for v in self.world_cm] if self.world_cm else None,
            "distance_cm": round(self.total_distance_cm, 2),
            "distance_m": round(self.total_distance_cm / 100.0, 3),
            "speed_cm_s": round(self.speed_cm_s, 2),
            "active": self.active,
            "missing_frames": self.missing_frames,
        }
