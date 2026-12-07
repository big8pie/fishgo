"""Download the default pre-trained fish detector.

Source: dronefreak/brackish-yolov8n (Ultralytics YOLOv8n fine-tuned on
Brackish Underwater; classes include fish / small_fish).
Licence: AGPL-3.0 — check the upstream repo before commercial use.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "fish_yolov8n.pt"
URLS = [
    ("https://hf-mirror.com/dronefreak/brackish-yolov8n/resolve/main/best.pt", "镜像源"),
    ("https://huggingface.co/dronefreak/brackish-yolov8n/resolve/main/best.pt", "官方源"),
]


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists() and OUT.stat().st_size > 1_000_000:
        print(f"模型已存在: {OUT} ({OUT.stat().st_size / 1048576:.1f} MB)")
        return 0
    for url, name in URLS:
        print(f"尝试从{name}下载: {url}")
        try:
            with requests.get(url, stream=True, timeout=(10, 60)) as r:
                r.raise_for_status()
                tmp = OUT.with_suffix(".part")
                total = int(r.headers.get("content-length", 0))
                done = 0
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
                            done += len(chunk)
                if total and done < total:
                    raise IOError(f"下载不完整 {done}/{total}")
                tmp.replace(OUT)
            print(f"完成: {OUT} ({OUT.stat().st_size / 1048576:.1f} MB)")
            return 0
        except Exception as exc:
            print(f"  {name}失败: {exc}", file=sys.stderr)
            time.sleep(1)
    print("所有下载源均失败。请手动下载 best.pt 并放到 models/fish_yolov8n.pt", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
