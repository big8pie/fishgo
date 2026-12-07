"""Orchestrates video capture -> detection -> tracking -> distance -> annotated stream."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

from . import config
from .camera import VideoSource
from .detector import FishDetector
from .geometry import Calibration
from .schemas import FishState
from .tracker import FishTracker

log = logging.getLogger("fish.session")


class TrackingSession:
    def __init__(self) -> None:
        self.detector = FishDetector()
        self.calibration = Calibration()
        self.tracker = FishTracker()
        self.camera = VideoSource()

        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._jpeg: Optional[bytes] = None
        self._stats: dict = {}
        self._fps = 0.0
        self._error: Optional[str] = None

        self.conf = config.CONF_THRESHOLD
        self.iou = config.IOU_THRESHOLD
        self.imgsz = config.IMG_SIZE
        self._publish_stats()

    # ------------------------------------------------------------------- control
    def start(self, source, loop: bool = True, sim_count: int = 5) -> dict:
        self.stop()
        try:
            self.camera.open(source, loop=loop, sim_count=sim_count)
        except Exception as exc:
            self._error = str(exc)
            log.error("启动失败: %s", exc)
            self._publish_stats()
            raise
        self._error = None
        self.tracker.reset()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="fish-track")
        self._thread.start()
        self._publish_stats()
        return self.state()

    def stop(self) -> dict:
        self._running = False
        if self._thread and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self._thread = None
        self.camera.close()
        self._publish_stats()
        return self.state()

    def reset_tracking(self) -> dict:
        self.tracker.reset()
        self._publish_stats()
        return self.state()

    def set_params(self, conf: Optional[float] = None, iou: Optional[float] = None,
                   imgsz: Optional[int] = None) -> dict:
        if conf is not None:
            self.conf = max(0.05, min(0.95, float(conf)))
        if iou is not None:
            self.iou = max(0.05, min(0.95, float(iou)))
        if imgsz is not None:
            self.imgsz = int(max(160, min(1280, int(imgsz))))
        self._publish_stats()
        return self.state()

    # -------------------------------------------------------------- main loop
    def _loop(self) -> None:
        last = time.time()
        while self._running:
            t0 = time.time()
            try:
                frame = self.camera.read()
                if frame is None:
                    time.sleep(0.05)
                    continue

                if self.camera.is_simulator:
                    detections = self.camera.sim_detections()
                else:
                    detections = self.detector.track(frame, self.conf, self.iou, self.imgsz)

                now = time.time()
                dt = max(1e-4, min(1.0, now - last))
                last = now

                states = self.tracker.update(detections, frame, self.calibration, now, dt)
                overlay = self._render(frame, states)
                ok, buf = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), config.JPEG_QUALITY])
                if ok:
                    with self._lock:
                        self._jpeg = buf.tobytes()
                self._fps = 0.9 * self._fps + 0.1 * (1.0 / max(1e-4, time.time() - t0))
                self._publish_stats(states)
            except Exception as exc:
                log.exception("处理帧时出错")
                self._error = str(exc)
            elapsed = time.time() - t0
            target = 1.0 / max(1.0, config.TARGET_FPS)
            if elapsed < target:
                time.sleep(target - elapsed)

    # ---------------------------------------------------------------- rendering
    def _render(self, frame: np.ndarray, states: list[FishState]) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]

        # Calibrated plane outline
        cal = self.calibration.state()
        if cal["calibrated"] and cal["corners"]:
            pts = np.array([[x * w, y * h] for x, y in cal["corners"]], dtype=np.int32)
            cv2.polylines(out, [pts], True, (0, 255, 255), 2)
            for i, (x, y) in enumerate(pts):
                cv2.circle(out, (int(x), int(y)), 5, (0, 255, 255), -1)
                cv2.putText(out, str(i + 1), (int(x) + 7, int(y) - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

        for s in states:
            color = s.color
            # Trajectory trail
            if len(s.trail_px) > 1:
                pts = np.array([(int(x), int(y)) for x, y in s.trail_px], dtype=np.int32)
                cv2.polylines(out, [pts], False, color, 1, cv2.LINE_AA)
            x1, y1, x2, y2 = (int(v) for v in s.bbox)
            if x2 <= x1 or y2 <= y1:
                continue
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cx, cy = int(s.center_px[0]), int(s.center_px[1])
            cv2.circle(out, (cx, cy), 3, color, -1)
            code = f"F{s.display_id:02d}"
            dist = s.total_distance_cm
            dist_txt = f"{dist:.0f}cm" if dist < 100 else f"{dist/100:.2f}m"
            label = f"{code} {dist_txt}"
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            ty = y1 - 8 if y1 - 8 > th + 4 else y2 + th + 10
            cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 8, ty + base - 2), (10, 10, 10), -1)
            cv2.putText(out, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        (255, 255, 255), 1, cv2.LINE_AA)
            if not s.active:
                cv2.putText(out, "LOST", (x2 + 3, y2), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (120, 120, 120), 1, cv2.LINE_AA)

        # HUD
        cv2.rectangle(out, (0, 0), (w, 30), (12, 18, 24), -1)
        hud = (f"FishTrack  FPS:{self._fps:4.1f}  Fish:{len(states)}  "
               f"Cal:{'ON' if cal['calibrated'] else 'OFF'}  Conf:{self.conf:.2f}")
        cv2.putText(out, hud, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 235, 240), 1, cv2.LINE_AA)
        if not cal["calibrated"]:
            cv2.putText(out, "Set tank size & calibrate to measure real distance",
                        (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)

        # Overflow warning: too many tracks -> identity likely broken
        sm = self.tracker.summary()
        if sm.get("overflow_warning") and not sm.get("cooldown"):
            warn = f"WARNING: {sm['active_fish']} fish > limit {sm['max_fish']} - restarting tracking"
            (tw, _), _ = cv2.getTextSize(warn, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            x0 = max(0, (w - tw) // 2 - 12)
            cv2.rectangle(out, (x0, 38), (x0 + tw + 24, 72), (0, 0, 200), -1)
            cv2.putText(out, warn, (x0 + 12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
        return out

    # -------------------------------------------------------------------- state
    def _publish_stats(self, states: Optional[list[FishState]] = None) -> None:
        if states is None:
            states = self.tracker.all_states()
        with self._lock:
            self._stats = {
                "running": self._running,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "source": self.camera.source,
                "simulator": self.camera.is_simulator,
                "frame_index": self.tracker.frame_index,
                "fps": round(self._fps, 1),
                "image_size": [self.camera.width, self.camera.height],
                "params": {"conf": self.conf, "iou": self.iou, "imgsz": self.imgsz},
                "calibration": self.calibration.state(),
                "model": self.detector.info(),
                "summary": self.tracker.summary(),
                "fish": [s.to_dict() for s in states],
                "error": self._error or self.detector.error,
            }

    def state(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def frame_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    def set_calibration(self, width_cm: float, height_cm: float,
                        corners: list[list[float]]) -> dict:
        size = (self.camera.width, self.camera.height)
        if size[0] <= 0 or size[1] <= 0:
            # Use last known frame size when camera is not running
            raise ValueError("请先启动摄像头或视频源")
        self.calibration.configure(width_cm, height_cm, corners, size)
        self._publish_stats()
        return self.state()

    def set_dimensions(self, width_cm: float, height_cm: float) -> dict:
        self.calibration.set_dimensions(width_cm, height_cm)
        self._publish_stats()
        return self.state()

    def clear_calibration(self) -> dict:
        self.calibration.reset()
        self._publish_stats()
        return self.state()


# Single shared session instance.
session = TrackingSession()
