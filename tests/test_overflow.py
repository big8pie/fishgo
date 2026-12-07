"""Test the 20-fish-per-tank limit and automatic tracking restart."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from app import config
from app.geometry import Calibration
from app.schemas import Detection
from app.tracker import FishTracker


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  PASS", msg)


def make_dets(n: int, tid_offset: int = 0) -> list[Detection]:
    return [
        Detection(
            x1=50 + i * 30, y1=100, x2=80 + i * 30, y2=150,
            confidence=0.9, class_id=0, class_name="fish",
            track_id=i + 1 + tid_offset,
        )
        for i in range(n)
    ]


def main() -> None:
    print("\n[1] 鱼缸鱼数上限与自动重启")
    tracker = FishTracker()
    cal = Calibration()  # uncalibrated is fine for this test
    frame = np.zeros((540, 800, 3), dtype=np.uint8)
    now = time.time()

    # Feed 21 fish (over the configured limit) for several consecutive frames
    triggered = False
    for f in range(10):
        now += 0.05
        states = tracker.update(make_dets(21), frame, cal, now, 0.05)
        if len(states) == 0:  # auto-reset happened this frame
            triggered = True
            print(f"    自动重启发生在第 {f + 1} 帧")
            break

    check(triggered, "连续超过上限后触发自动重启")
    check(tracker.auto_resets == 1, "自动重启计数为 1")
    check(tracker.summary()["last_reset_reason"] == "overflow", "重启原因记录为 overflow")
    check(tracker.cooldown_until > now, "重启后进入冷却期，避免反复重启")

    # In cooldown, even >20 detections should not immediately restart again
    before = tracker.auto_resets
    for _ in range(config.OVERFLOW_CONFIRM_FRAMES + 2):
        now += 0.05
        tracker.update(make_dets(21), frame, cal, now, 0.05)
    check(tracker.auto_resets == before, "冷却期内不会重复重启")

    # After cooldown, numbering restarts from F01
    now = tracker.cooldown_until + 0.01
    states = tracker.update(make_dets(3), frame, cal, now, 0.05)
    check(len(states) == 3, "重启后正常跟踪")
    check([s.display_id for s in states] == [1, 2, 3], "编号从 F01 重新开始")
    check(all(s.total_distance_cm == 0 for s in states), "里程已清零")

    print("\n[2] 正常数量不会误触发")
    tracker2 = FishTracker()
    now2 = time.time()
    for _ in range(20):
        now2 += 0.05
        tracker2.update(make_dets(config.MAX_FISH_PER_TANK), frame, cal, now2, 0.05)
    check(tracker2.auto_resets == 0, "恰好 20 条鱼时不会重启")
    check(len(tracker2.active_states()) == config.MAX_FISH_PER_TANK, "20 条鱼全部正常跟踪")

    print("\n全部超限测试通过 ✅")


if __name__ == "__main__":
    main()
