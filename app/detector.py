"""YOLO fish detector with Ultralytics ByteTrack multi-object tracking."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import config
from .schemas import Detection

log = logging.getLogger("fish.detector")


class FishDetector:
    def __init__(self) -> None:
        self.model = None
        self.names: dict[int, str] = {}
        self.fish_class_ids: set[int] = set()
        self.error: Optional[str] = None
        self.model_path: Path = config.MODEL_PATH
        self._load()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        if not self.model_path.exists():
            self.error = f"模型文件不存在: {self.model_path}"
            log.error(self.error)
            return
        try:
            from ultralytics import YOLO

            self.model = YOLO(str(self.model_path))
            raw_names = self.model.names
            # Ultralytics may store names as dict or list-like
            if isinstance(raw_names, dict):
                self.names = {int(k): str(v) for k, v in raw_names.items()}
            else:
                self.names = {int(i): str(n) for i, n in enumerate(raw_names)}
            # Prefer exact class-name matches; only fall back to substring matching
            # when no exact match exists (otherwise "jellyfish"/"starfish" would be
            # wrongly included by the token "fish").
            self.fish_class_ids = {
                cid for cid, name in self.names.items()
                if name.lower() in config.FISH_CLASSES
            }
            if not self.fish_class_ids:
                self.fish_class_ids = {
                    cid for cid, name in self.names.items()
                    if any(token in name.lower() for token in config.FISH_CLASSES)
                }
            if not self.fish_class_ids and config.FALLBACK_ALL_CLASSES:
                self.fish_class_ids = set(self.names.keys())
                log.warning("模型中未找到鱼类类别，已回退为检测全部类别: %s", self.names)
            log.info("模型加载成功: %s | 类别=%s | 鱼类类别ID=%s",
                     self.model_path.name, self.names, self.fish_class_ids)
        except Exception as exc:  # pragma: no cover - depends on runtime env
            self.error = f"模型加载失败: {exc}"
            log.exception(self.error)
            self.model = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def info(self) -> dict:
        return {
            "ready": self.ready,
            "model": str(self.model_path),
            "classes": {str(k): v for k, v in self.names.items()},
            "fish_class_ids": sorted(self.fish_class_ids),
            "error": self.error,
        }

    def reload(self, path: Optional[str] = None) -> dict:
        if path:
            self.model_path = Path(path)
        self.error = None
        self.model = None
        self.names = {}
        self.fish_class_ids = set()
        self._load()
        return self.info()

    # ---------------------------------------------------------------- inference
    def track(self, frame: np.ndarray, conf: float | None = None,
              iou: float | None = None, imgsz: int | None = None) -> list[Detection]:
        if not self.ready:
            return []
        conf = config.CONF_THRESHOLD if conf is None else conf
        iou = config.IOU_THRESHOLD if iou is None else iou
        imgsz = config.IMG_SIZE if imgsz is None else imgsz

        tracker = str(config.TRACKER_CONFIG) if config.TRACKER_CONFIG.exists() else "bytetrack.yaml"
        device = "" if str(config.DEVICE).lower() == "auto" else config.DEVICE

        try:
            results = self.model.track(
                source=frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                tracker=tracker,
                persist=True,
                device=device,
                verbose=False,
            )
        except Exception as exc:
            log.exception("推理失败")
            self.error = f"推理失败: {exc}"
            return []

        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy)

        detections: list[Detection] = []
        for i in range(len(xyxy)):
            cid = int(clss[i])
            if cid not in self.fish_class_ids:
                continue
            x1, y1, x2, y2 = (float(v) for v in xyxy[i])
            tid = int(ids[i]) if ids[i] is not None else -(i + 1)
            detections.append(Detection(
                x1=x1, y1=y1, x2=x2, y2=y2,
                confidence=float(confs[i]),
                class_id=cid,
                class_name=self.names.get(cid, str(cid)),
                track_id=tid,
            ))
        return detections
