"""Launch FishTrack:  python run.py  ->  http://localhost:8000"""
from app.config import HOST, PORT

if __name__ == "__main__":
    import uvicorn
    print(f"\n  FishTrack 启动中 -> http://localhost:{PORT}\n")
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=False, log_level="info")
