"""
server.py — PulseView FastAPI Backend
"""
import sys
import os
import tempfile
import shutil

sys.path.insert(0, "/home/adity/rppg-pipeline/rPPG-Toolbox")
sys.path.insert(0, "/home/adity/rppg-pipeline/RhythmMamba")

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

sys.path.insert(0, "/home/adity/rppg-pipeline")
from inference.infer import analyse_video

app = FastAPI(title="PulseView rPPG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyse")
async def analyse(video: UploadFile = File(...)):
    suffix = os.path.splitext(video.filename)[-1] or ".webm"
    tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    try:
        shutil.copyfileobj(video.file, tmp_in)
        tmp_in.close()
        tmp_out.close()
        # Transcode to H.264 MP4 so OpenCV can decode it
        ret = os.system(
            f"ffmpeg -y -i {tmp_in.name} -vcodec libx264 -acodec aac "
            f"{tmp_out.name} -loglevel error"
        )
        if ret != 0:
            raise RuntimeError("FFmpeg transcoding failed")
        result = analyse_video(tmp_out.name)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(tmp_in.name):
            os.unlink(tmp_in.name)
        if os.path.exists(tmp_out.name):
            os.unlink(tmp_out.name)
