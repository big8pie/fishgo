"""Core-logic smoke test — runs without a camera or the YOLO model.

    python tests/test_pipeline.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.camera import Simulator
from app.geometry import Calibration
from app.schemas import Detection
from app.tracker import FishTracker


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print("  PASS", message)


def test_calibration() -> None:
    print("\n[1] 透视标定 / 坐标换算")
    cal = Calibration()
    check(not cal.is_valid, "初始状态为未标定")
    cal.configure(100, 60, [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], (800, 540))
    check(cal.is_valid, "四角设置后标定生效")
    u, v = cal.pixel_to_cm(400, 270)  # 画面中心
    check(abs(u - 50) < 0.01 and abs(v - 30) < 0.01, f"中心点映射为 (50,30) cm, 实际 ({u:.2f},{v:.2f})")
    px = cal.cm_to_pixel(50, 30)
    check(abs(px[0] - 400) < 0.01 and abs(px[1] - 270) < 0.01, "厘米坐标可逆算回像素")
    before = cal.pixel_to_cm(400, 270)
    cal.set_dimensions(200, 120)
    after = cal.pixel_to_cm(400, 270)
    check(abs(after[0] - before[0] * 2) < 0.01, "仅改尺寸即可等比更新换算")
    cal.reset()
    check(not cal.is_valid, "清除标定生效")


def test_tracking_distance() -> None:
    print("\n[2] 多目标编号与累计游动距离")
    cal = Calibration()
    cal.configure(100, 60, [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]], (800, 540))
    sim = Simulator(width=800, height=540, count=4)
    tracker = FishTracker()
    now = time.time()
    dt = 1 / 30

    for _ in range(200):
        frame, dets = sim.next()
        now += dt
        tracker.update(dets, frame, cal, now, dt)

    states = tracker.active_states()
    check(len(states) == 4, f"4 尾鱼均被稳定跟踪 (实际 {len(states)})")
    check([s.display_id for s in states] == [1, 2, 3, 4], "编号为 F01~F04 且连续")
    check(all(s.total_distance_cm > 0 for s in states), "每尾鱼都累计了正的距离")
    check(all(s.speed_cm_s >= 0 for s in states), "速度非负")
    check(all(len(s.trail_cm) > 1 for s in states), "轨迹点已记录")
    summary = tracker.summary()
    check(summary["active_fish"] == 4 and summary["total_fish"] == 4, "汇总统计正确")
    print("    里程样例:", ", ".join(f"F{s.display_id:02d}={s.total_distance_cm:.1f}cm" for s in states))


def test_lost_and_distance_gap() -> None:
    print("\n[3] 目标丢失时不跨空洞累计距离")
    cal = Calibration()
    cal.configure(100, 60, [[0, 0], [1, 0], [1, 1], [0, 1]], (800, 540))
    tracker = FishTracker()
    frame = __import__("numpy").zeros((540, 800, 3), dtype="uint8")
    now = time.time()
    det = Detection(100, 100, 200, 200, 0.9, 0, "fish", track_id=1)
    tracker.update([det], frame, cal, now, 0.03)
    d1 = tracker.active[1].total_distance_cm
    # 目标消失 30 帧
    for i in range(30):
        now += 0.03
        tracker.update([], frame, cal, now, 0.03)
    det2 = Detection(600, 400, 700, 500, 0.9, 0, "fish", track_id=1)
    now += 0.03
    tracker.update([det2], frame, cal, now, 0.03)
    d2 = tracker.active[1].total_distance_cm
    check(abs(d2 - d1) < 1e-6, "丢失后重新出现不产生瞬移里程")


if __name__ == "__main__":
    test_calibration()
    test_tracking_distance()
    test_lost_and_distance_gap()
    print("\n全部测试通过 ✅")
