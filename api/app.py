"""REST API for other systems (e.g. a bank's call-centre software).

    VSD_CKPT=runs/e5_xlsr_rawboost_codec/best.pt uvicorn api.app:app --port 8000
    curl -F "file=@clip.wav" localhost:8000/score

Response:
    {"decision": "Real", "bona_fide_probability": 0.97, "llr": 3.4,
     "trusted": true, "segments": 2, "duration_s": 6.1}
"""
from __future__ import annotations

import io
import os

import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile

from vsd.inference import Detector

app = FastAPI(title="Voice Spoofing Detection API", version="0.2.0")
_detector: Detector | None = None


def detector() -> Detector:
    global _detector
    if _detector is None:
        _detector = Detector(os.environ.get("VSD_CKPT", "checkpoint/best.pt"))
    return _detector


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/score")
async def score(file: UploadFile = File(...)):
    try:
        wav, sr = sf.read(io.BytesIO(await file.read()), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Could not decode audio: {e}")
    try:
        return detector().score(wav, sr).as_dict()
    except ValueError as e:
        raise HTTPException(400, str(e))
