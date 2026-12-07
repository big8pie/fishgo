"""FastAPI application: REST control plane + MJPEG live video stream."""
from __future__ import annotations

import csv
import io
import logging
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config
from .camera import VideoSource
from .session import session

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("fish.api")

app = FastAPI(title="FishTrack - 观赏鱼识别与游动距离跟踪", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")


# --------------------------------------------------------------------- schemas
class StartRequest(BaseModel):
    source: str = Field(..., description="摄像头序号(如 0)、RTSP/HTTP 地址、视频文件路径，或 simulate")
    loop: bool = True
    sim_count: int = 5


class CalibrationRequest(BaseModel):
    width_cm: float = Field(..., gt=0, description="标定平面的实际宽度(厘米)")
    height_cm: float = Field(..., gt=0, description="标定平面的实际高度(厘米)")
    corners: list[list[float]] = Field(..., description="归一化四角点 [左上,右上,右下,左下]")


class DimensionsRequest(BaseModel):
    width_cm: float = Field(..., gt=0)
    height_cm: float = Field(..., gt=0)


class ParamsRequest(BaseModel):
    conf: Optional[float] = None
    iou: Optional[float] = None
    imgsz: Optional[int] = None


class ModelRequest(BaseModel):
    path: str


# ----------------------------------------------------------------------- pages
@app.get("/")
def index():
    from fastapi.responses import FileResponse
    return FileResponse(str(config.STATIC_DIR / "index.html"))


@app.get("/video/feed")
def video_feed():
    def gen():
        interval = 1.0 / 25.0
        while True:
            jpeg = session.frame_jpeg()
            if jpeg:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n"
                       b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                       + jpeg + b"\r\n")
            time.sleep(interval)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


# ------------------------------------------------------------------------ state
@app.get("/api/state")
def get_state():
    return session.state()


@app.get("/api/health")
def health():
    return {"ok": True, "running": session.state().get("running", False)}


# -------------------------------------------------------------- source control
@app.get("/api/cameras")
def list_cameras():
    return {"cameras": VideoSource.list_cameras()}


@app.post("/api/start")
def start(req: StartRequest):
    try:
        return session.start(req.source, loop=req.loop, sim_count=req.sim_count)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/stop")
def stop():
    return session.stop()


@app.post("/api/reset")
def reset():
    return session.reset_tracking()


@app.post("/api/params")
def set_params(req: ParamsRequest):
    return session.set_params(req.conf, req.iou, req.imgsz)


@app.post("/api/model/reload")
def reload_model(req: ModelRequest):
    info = session.detector.reload(req.path)
    session.state()
    return info


# ------------------------------------------------------------------ calibration
@app.post("/api/calibration")
def set_calibration(req: CalibrationRequest):
    if len(req.corners) != 4:
        raise HTTPException(status_code=400, detail="必须提供 4 个角点")
    for p in req.corners:
        if len(p) != 2 or not all(0.0 <= float(v) <= 1.0 for v in p):
            raise HTTPException(status_code=400, detail="角点必须是 0~1 之间的归一化坐标")
    try:
        return session.set_calibration(req.width_cm, req.height_cm, req.corners)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.put("/api/calibration/dimensions")
def set_dimensions(req: DimensionsRequest):
    try:
        return session.set_dimensions(req.width_cm, req.height_cm)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/calibration")
def clear_calibration():
    return session.clear_calibration()


# ---------------------------------------------------------------------- export
@app.get("/api/export")
def export_csv():
    state = session.state()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["编号", "编号代码", "类别", "累计游动距离(cm)", "累计游动距离(m)", "瞬时速度(cm/s)", "状态"])
    for f in state["fish"]:
        writer.writerow([f["id"], f["code"], f["label"], f["distance_cm"],
                         f["distance_m"], f["speed_cm_s"], "在线" if f["active"] else "丢失"])
    writer.writerow([])
    writer.writerow(["生成时间", state["timestamp"], "视频源", state["source"]])
    return Response(
        content="\ufeff" + buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=fishtrack_distances.csv"},
    )
