"""End-to-end API test. Start the server first:  python run.py"""
from __future__ import annotations

import json
import time

import requests

BASE = "http://127.0.0.1:8000"


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print("  PASS", msg)


def main() -> None:
    print("\n[E2E] API 全流程测试")
    r = requests.get(f"{BASE}/api/health", timeout=10)
    check(r.status_code == 200, "服务可访问")

    r = requests.post(f"{BASE}/api/start", json={"source": "simulate", "loop": True, "sim_count": 5}, timeout=30)
    check(r.status_code == 200, "启动演示视频源")
    print("    source:", r.json().get("source"))

    time.sleep(1.5)
    r = requests.post(f"{BASE}/api/calibration", json={
        "width_cm": 120, "height_cm": 70,
        "corners": [[0.05, 0.05], [0.95, 0.05], [0.95, 0.95], [0.05, 0.95]],
    }, timeout=10)
    check(r.status_code == 200, "标定成功")
    check(r.json()["calibration"]["calibrated"] is True, "状态中标定生效")

    time.sleep(4.0)  # let fish swim and accumulate distance
    s = requests.get(f"{BASE}/api/state", timeout=10).json()
    fish = s["fish"]
    check(len(fish) >= 4, f"识别到 {len(fish)} 尾鱼")
    check(all(f["id"] > 0 for f in fish), "编号已分配")
    check(len({f["code"] for f in fish}) == len(fish), "编号唯一")
    moving = [f for f in fish if f["distance_cm"] > 0]
    check(len(moving) >= 3, f"{len(moving)} 尾鱼累计了真实游动距离")
    check(all(f["world_cm"] for f in fish), "实际坐标已换算")
    print("    ", ", ".join(f"{f['code']}={f['distance_cm']}cm" for f in fish))

    # MJPEG stream
    r = requests.get(f"{BASE}/video/feed", stream=True, timeout=10)
    chunk = next(r.iter_content(chunk_size=4096))
    check(b"--frame" in chunk and b"image/jpeg" in chunk, "MJPEG 视频流正常")

    # CSV export
    r = requests.get(f"{BASE}/api/export", timeout=10)
    check(r.status_code == 200 and "F01" in r.text, "里程 CSV 导出正常")

    # Stop then reset (so no new frames are processed in between)
    r = requests.post(f"{BASE}/api/stop", timeout=10)
    check(r.json()["running"] is False, "停止视频源")
    r = requests.post(f"{BASE}/api/reset", timeout=10)
    time.sleep(0.3)
    s = requests.get(f"{BASE}/api/state", timeout=10).json()
    check(len(s["fish"]) == 0, "重置后跟踪状态清空")
    print("\nE2E 全部通过 ✅")


if __name__ == "__main__":
    main()
