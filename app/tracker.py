"""Persistent fish identities (numbering) and real-world distance accumulation.

Ultralytics ByteTrack supplies short-term track IDs. This layer adds:
  * stable display numbers (F01, F02, ...) that survive short occlusions,
  * lightweight appearance-based re-identification when a ByteTrack ID is lost,
  * cumulative travel distance in centimetres via the calibration transform,
  * smoothed instantaneous speed and recent trajectory trails.
"""
from __future__ import annotations

import logging
import math
import threading
from typing import Optional

import cv2
import numpy as np

from . import config
from .geometry import Calibration
from .schemas import Detection, FishState

log = logging.getLogger("fish.tracker")

# Distinct, readable colours for overlays (BGR).
PALETTE = [
    (72, 201, 251), (80, 175, 255), (60, 220, 180), (255, 180, 60),
    (200, 120, 255), (255, 110, 130), (110, 230, 90), (90, 210, 230),
    (255, 150, 90), (180, 140, 255), (120, 255, 200), (255, 120, 200),
]


def _appearance_feature(frame: np.ndarray, det: Detection) -> Optional[np.ndarray]:
    """HSV colour histogram of the fish crop, used only for re-identification."""
    h, w = frame.shape[:2]
    x1 = max(0, int(det.x1)); y1 = max(0, int(det.y1))
    x2 = min(w, int(det.x2)); y2 = min(h, int(det.y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


class FishTracker:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.active: dict[int, FishState] = {}
        self.retired: list[FishState] = []
        self.next_id = 1
        self.frame_index = 0
        # Overflow guard state
        self.overflow_streak = 0
        self.cooldown_until = 0.0
        self.auto_resets = 0
        self.last_reset_reason: Optional[str] = None
        self.last_reset_time: Optional[float] = None
        self.reset()

    # ---------------------------------------------------------------- lifecycle
    def reset(self, reason: str = "manual", now: Optional[float] = None) -> None:
        """Clear all tracks and restart numbering. Records the reason for the UI."""
        import time
        with self._lock:
            self.active.clear()
            self.retired.clear()
            self.next_id = 1
            self.frame_index = 0
            self.overflow_streak = 0
            self.last_reset_reason = reason
            self.last_reset_time = now if now is not None else time.time()
            if reason == "overflow":
                self.auto_resets += 1
                self.cooldown_until = self.last_reset_time + config.OVERFLOW_COOLDOWN_SEC
                log.warning("检测到鱼数超过上限 %d，判定跟踪失败，已自动重启编号与里程统计（第 %d 次）",
                            config.MAX_FISH_PER_TANK, self.auto_resets)

    def _new_state(self, det: Detection, feature: Optional[np.ndarray], now: float) -> FishState:
        with self._lock:
            display_id = self.next_id
            self.next_id += 1
        return FishState(
            track_id=det.track_id,
            display_id=display_id,
            label=det.class_name,
            color=PALETTE[(display_id - 1) % len(PALETTE)],
            bbox=(det.x1, det.y1, det.x2, det.y2),
            center_px=(det.cx, det.cy),
            last_seen=now,
            last_frame=self.frame_index,
            feature=feature,
        )

    # --------------------------------------------------------------- main update
    def update(self, detections: list[Detection], frame: np.ndarray,
               calibration: Calibration, now: float, dt: float) -> list[FishState]:
        with self._lock:
            # During the cooldown right after an overflow reset, do not register any
            # new tracks. This guarantees numbering truly restarts from F01.
            if now < self.cooldown_until:
                return []

            self.frame_index += 1
            seen: set[int] = set()
            results: list[FishState] = []
            diag = math.hypot(frame.shape[1], frame.shape[0]) if frame is not None else 1.0

            for det in detections:
                tid = det.track_id
                seen.add(tid)
                feature = _appearance_feature(frame, det)
                state = self.active.get(tid)

                if state is None:
                    state = self._reidentify(det, feature, now, diag)
                    if state is None:
                        state = self._new_state(det, feature, now)
                    self.active[tid] = state

                self._advance(state, det, feature, calibration, now, dt)

            # Mark misses and retire stale tracks
            for tid, state in list(self.active.items()):
                if tid in seen:
                    results.append(state)
                    continue
                state.missing_frames += 1
                if state.missing_frames >= config.MAX_MISSING_FRAMES:
                    state.active = False
                    del self.active[tid]
                    self.retired.append(state)
                else:
                    state.active = True
                    results.append(state)

            # Forget retired tracks that are too old to be re-linked
            self.retired = [
                s for s in self.retired
                if now - s.last_seen <= config.MAX_REID_AGE_SEC
            ]

            # Overflow guard: a single tank should never hold more than MAX_FISH_PER_TANK
            # fish. If we track more than that for several consecutive frames, the
            # identity assignment has most likely broken down -> restart numbering.
            detected_count = len(seen)
            if detected_count > config.MAX_FISH_PER_TANK:
                self.overflow_streak += 1
                if (self.overflow_streak >= config.OVERFLOW_CONFIRM_FRAMES
                        and now >= self.cooldown_until):
                    self.reset(reason="overflow", now=now)
                    return []  # skip this frame; restart cleanly on the next one
            else:
                self.overflow_streak = 0

            return sorted(results, key=lambda s: s.display_id)

    def _reidentify(self, det: Detection, feature: Optional[np.ndarray],
                    now: float, diag: float) -> Optional[FishState]:
        if feature is None or not self.retired:
            return None
        best: Optional[FishState] = None
        best_score = float("inf")
        for state in self.retired:
            if state.feature is None or now - state.last_seen > config.MAX_REID_AGE_SEC:
                continue
            px = math.hypot(det.cx - state.center_px[0], det.cy - state.center_px[1])
            if px > diag * config.REID_MAX_PIXEL_DIST_RATIO:
                continue
            score = cv2.compareHist(feature, state.feature, cv2.HISTCMP_BHATTACHARYYA)
            if score < best_score:
                best_score, best = score, state
        if best is not None and best_score <= config.REID_HIST_THRESHOLD:
            log.debug("Re-ID: 新轨迹 %s -> F%02d (hist=%.3f)", det.track_id, best.display_id, best_score)
            best.track_id = det.track_id
            self.retired.remove(best)
            return best
        return None

    def _advance(self, state: FishState, det: Detection, feature: Optional[np.ndarray],
                 calibration: Calibration, now: float, dt: float) -> None:
        world = calibration.pixel_to_cm(det.cx, det.cy)
        consecutive = (state.last_frame == self.frame_index - 1)

        if world is not None and state.world_cm is not None and consecutive and dt > 0:
            step = math.hypot(world[0] - state.world_cm[0], world[1] - state.world_cm[1])
            if step <= config.MAX_STEP_CM:
                state.total_distance_cm += step
                instant = step / dt
                state.speed_cm_s = (config.SPEED_SMOOTHING * instant
                                    + (1 - config.SPEED_SMOOTHING) * state.speed_cm_s)
        elif not consecutive:
            # Do not measure distance across a gap where the fish was lost.
            state.speed_cm_s *= 0.5

        state.bbox = (det.x1, det.y1, det.x2, det.y2)
        state.center_px = (det.cx, det.cy)
        state.label = det.class_name
        if world is not None:
            state.world_cm = world
            state.trail_cm.append(world)
            if len(state.trail_cm) > config.TRAIL_LENGTH:
                state.trail_cm.pop(0)
        state.trail_px.append((det.cx, det.cy))
        if len(state.trail_px) > config.TRAIL_LENGTH:
            state.trail_px.pop(0)
        if feature is not None:
            if state.feature is None:
                state.feature = feature
            else:
                state.feature = 0.85 * state.feature + 0.15 * feature
                cv2.normalize(state.feature, state.feature)
        state.missing_frames = 0
        state.last_seen = now
        state.last_frame = self.frame_index
        state.active = True

    # ------------------------------------------------------------------ queries
    def all_states(self) -> list[FishState]:
        with self._lock:
            states = list(self.active.values())
            for s in self.retired:
                if s not in states:
                    states.append(s)
            return sorted(states, key=lambda s: s.display_id)

    def active_states(self) -> list[FishState]:
        with self._lock:
            return sorted([s for s in self.active.values()], key=lambda s: s.display_id)

    def summary(self) -> dict:
        import time
        states = self.all_states()
        active = [s for s in states if s.active]
        cooling = time.time() < self.cooldown_until
        return {
            "total_fish": len(states),
            "active_fish": len(active),
            "total_distance_cm": round(sum(s.total_distance_cm for s in states), 2),
            "average_speed_cm_s": round(sum(s.speed_cm_s for s in active) / len(active), 2) if active else 0.0,
            "max_fish": config.MAX_FISH_PER_TANK,
            "overflow_streak": self.overflow_streak,
            "overflow_warning": self.overflow_streak > 0,
            "cooldown": cooling,
            "auto_resets": self.auto_resets,
            "last_reset_reason": self.last_reset_reason,
            "last_reset_time": self.last_reset_time,
        }
