"""Pixel-plane to real-world-plane calibration using a perspective (homography) transform.

The camera is assumed fixed. The user marks four corners of a rectangle on the
aquarium (either the front glass plane or the top water surface) and enters the
real width/height of that rectangle in centimetres. A homography then maps any
pixel coordinate on that plane to centimetres, letting us measure real travel
distance instead of pixels.
"""
from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np


class Calibration:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.width_cm: float = 0.0
        self.height_cm: float = 0.0
        # Corner order: top-left, top-right, bottom-right, bottom-left (normalized 0..1)
        self.corners_norm: Optional[list[list[float]]] = None
        self.corners_px: Optional[np.ndarray] = None
        self.image_size: Optional[tuple[int, int]] = None  # (w, h) the corners were captured at
        self._H: Optional[np.ndarray] = None   # pixel -> cm
        self._Hinv: Optional[np.ndarray] = None  # cm -> pixel

    # ------------------------------------------------------------------ setters
    def configure(self, width_cm: float, height_cm: float,
                  corners_norm: list[list[float]], image_size: tuple[int, int]) -> None:
        """Set tank dimensions and the four plane corners (normalized coordinates)."""
        if len(corners_norm) != 4:
            raise ValueError("需要 4 个角点")
        if width_cm <= 0 or height_cm <= 0:
            raise ValueError("鱼缸尺寸必须为正数")

        w, h = image_size
        pts = np.array([[float(x) * w, float(y) * h] for x, y in corners_norm], dtype=np.float32)
        self._compute_homography(pts, width_cm, height_cm, image_size)
        with self._lock:
            self.width_cm = float(width_cm)
            self.height_cm = float(height_cm)
            self.corners_norm = [[float(x), float(y)] for x, y in corners_norm]
            self.corners_px = pts
            self.image_size = image_size

    def set_dimensions(self, width_cm: float, height_cm: float) -> None:
        """Update only the physical size while keeping the same corner geometry."""
        with self._lock:
            w, h = self.width_cm, self.height_cm
        if w <= 0 or h <= 0:
            raise ValueError("请先完成标定")
        if self.corners_px is None or self.image_size is None:
            raise ValueError("请先完成标定")
        self._compute_homography(self.corners_px.copy(), float(width_cm), float(height_cm), self.image_size)
        with self._lock:
            self.width_cm = float(width_cm)
            self.height_cm = float(height_cm)

    def _compute_homography(self, pts: np.ndarray, width_cm: float, height_cm: float,
                            image_size: tuple[int, int]) -> None:
        src = pts.astype(np.float32)
        dst = np.array([[0, 0], [width_cm, 0], [width_cm, height_cm], [0, height_cm]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        Hinv = np.linalg.inv(H)
        with self._lock:
            self._H = H
            self._Hinv = Hinv
            self.image_size = image_size

    def reset(self) -> None:
        with self._lock:
            self.width_cm = 0.0
            self.height_cm = 0.0
            self.corners_norm = None
            self.corners_px = None
            self._H = None
            self._Hinv = None
            self.image_size = None

    # -------------------------------------------------------------------- query
    @property
    def is_valid(self) -> bool:
        with self._lock:
            return self._H is not None

    def pixel_to_cm(self, x: float, y: float) -> Optional[tuple[float, float]]:
        with self._lock:
            H = None if self._H is None else self._H.copy()
        if H is None:
            return None
        p = H @ np.array([x, y, 1.0], dtype=np.float64)
        if abs(p[2]) < 1e-9:
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def cm_to_pixel(self, u: float, v: float) -> Optional[tuple[float, float]]:
        with self._lock:
            Hinv = None if self._Hinv is None else self._Hinv.copy()
        if Hinv is None:
            return None
        p = Hinv @ np.array([u, v, 1.0], dtype=np.float64)
        if abs(p[2]) < 1e-9:
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def state(self) -> dict:
        with self._lock:
            return {
                "calibrated": self._H is not None,
                "width_cm": round(self.width_cm, 2),
                "height_cm": round(self.height_cm, 2),
                "corners": self.corners_norm,
                "image_size": list(self.image_size) if self.image_size else None,
            }
