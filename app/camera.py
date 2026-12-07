"""Video source abstraction: webcam, RTSP/HTTP stream, video file, or built-in simulator."""
from __future__ import annotations

import logging
import math
import random
import threading
import time
from typing import Optional

import cv2
import numpy as np

from .schemas import Detection

log = logging.getLogger("fish.camera")


class Simulator:
    """Synthetic aquarium used for smoke-testing the full pipeline without hardware."""

    def __init__(self, width: int = 800, height: int = 540, count: int = 5) -> None:
        self.width, self.height = width, height
        self.fish: list[dict] = []
        palette = [(60, 200, 240), (80, 160, 255), (255, 170, 70),
                   (230, 100, 160), (120, 220, 140), (200, 140, 255)]
        for i in range(count):
            self.fish.append({
                "id": i + 1,
                "x": random.uniform(0.15, 0.85),
                "y": random.uniform(0.2, 0.8),
                "vx": random.uniform(-0.0022, 0.0022),
                "vy": random.uniform(-0.0014, 0.0014),
                "size": random.uniform(0.055, 0.09),
                "color": palette[i % len(palette)],
                "phase": random.uniform(0, 6.28),
            })
        self._t = 0.0

    def _background(self) -> np.ndarray:
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        for y in range(self.height):
            v = int(18 + 26 * (y / self.height))
            img[y, :] = (v, int(v * 1.9), int(v * 2.3))
        # subtle light rays
        for i in range(6):
            x = int((i + 0.5) * self.width / 6)
            cv2.line(img, (x, 0), (x + 60, self.height), (35, 65, 80), 2)
        return img

    def next(self) -> tuple[np.ndarray, list[Detection]]:
        self._t += 1
        frame = self._background()
        dets: list[Detection] = []
        for f in self.fish:
            f["x"] += f["vx"] + 0.0006 * math.sin(self._t * 0.03 + f["phase"])
            f["y"] += f["vy"] + 0.0004 * math.cos(self._t * 0.024 + f["phase"])
            if f["x"] < 0.08 or f["x"] > 0.92:
                f["vx"] *= -1
                f["x"] = min(0.92, max(0.08, f["x"]))
            if f["y"] < 0.12 or f["y"] > 0.88:
                f["vy"] *= -1
                f["y"] = min(0.88, max(0.12, f["y"]))

            cx, cy = f["x"] * self.width, f["y"] * self.height
            s = f["size"] * min(self.width, self.height)
            angle = math.degrees(math.atan2(f["vy"], f["vx"])) or 1.0
            color = f["color"]

            # tail
            tail = np.array([[cx - 0.85 * s, cy],
                             [cx - 1.35 * s, cy - 0.45 * s],
                             [cx - 1.35 * s, cy + 0.45 * s]], dtype=np.float32)
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            tail = cv2.transform(tail.reshape(-1, 1, 2), M).reshape(-1, 2).astype(np.int32)
            cv2.fillPoly(frame, [tail], tuple(int(c * 0.75) for c in color))
            # body
            cv2.ellipse(frame, (int(cx), int(cy)), (int(s), int(s * 0.48)), angle, 0, 360, color, -1)
            cv2.ellipse(frame, (int(cx), int(cy)), (int(s), int(s * 0.48)), angle, 0, 360,
                        tuple(min(255, int(c * 1.3)) for c in color), 1)
            # eye
            ex = cx + 0.55 * s * math.cos(math.radians(angle))
            ey = cy + 0.55 * s * math.sin(math.radians(angle))
            cv2.circle(frame, (int(ex), int(ey)), max(2, int(s * 0.09)), (20, 20, 20), -1)

            dets.append(Detection(
                x1=cx - 1.25 * s, y1=cy - 0.6 * s,
                x2=cx + 1.25 * s, y2=cy + 0.6 * s,
                confidence=0.97, class_id=0, class_name="fish (sim)", track_id=f["id"],
            ))
        return frame, dets


class VideoSource:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.cap: Optional[cv2.VideoCapture] = None
        self.source: Optional[str] = None
        self.width = 0
        self.height = 0
        self.fps = 0.0
        self.loop = True
        self._sim: Optional[Simulator] = None
        self._last_sim_dets: list[Detection] = []

    @staticmethod
    def list_cameras(max_index: int = 6) -> list[dict]:
        found: list[dict] = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i)
            try:
                if cap.isOpened():
                    ok, _ = cap.read()
                    if ok:
                        found.append({"index": i, "name": f"摄像头 {i}"})
            except Exception:
                pass
            finally:
                cap.release()
        return found

    def open(self, source, loop: bool = True, sim_count: int = 5) -> None:
        self.close()
        self.loop = loop
        src = str(source).strip()

        if src.lower() in ("simulate", "sim", "demo"):
            self._sim = Simulator(count=sim_count)
            self.source = "simulate"
            self.width, self.height, self.fps = 800, 540, 30.0
            log.info("已启动内置模拟器")
            return

        idx = int(src) if src.isdigit() else src
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"无法打开视频源: {source}")
        self.cap = cap
        self.source = src
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(raw_fps) if raw_fps and 0 < raw_fps < 240 else 25.0
        log.info("视频源已打开: %s (%dx%d @ %.1ffps)", src, self.width, self.height, self.fps)

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._sim is not None:
                frame, dets = self._sim.next()
                self._last_sim_dets = dets
                return frame
            if self.cap is None:
                return None
            ok, frame = self.cap.read()
            if not ok and self.loop and self.source and not self.source.isdigit():
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.cap.read()
            return frame if ok else None

    def sim_detections(self) -> list[Detection]:
        with self._lock:
            return list(self._last_sim_dets)

    def close(self) -> None:
        with self._lock:
            self._sim = None
            self._last_sim_dets = []
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.source = None

    @property
    def is_simulator(self) -> bool:
        return self._sim is not None
