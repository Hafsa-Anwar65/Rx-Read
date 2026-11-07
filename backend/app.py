"""RxRead API.

Endpoints
  GET  /health                 - is the server up? (open this before the demo to warm it up)
  POST /scan                   - multipart "file" = prescription photo  ->  verified schedule
  GET  /demo                   - same response shape, from built-in sample data (no API key needed)
  GET  /medicines/search?q=    - search the medicine list (for fixing a name in the app)
  POST /schedule               - confirmed medicines + days -> end dates, instructions, calendar (.ics + links)
  POST /schedule.ics           - same input, returns only the .ics file (one tap adds every dose to the calendar)
  POST /tracker/summary        - medicines + the phone's taken/skipped log -> today's doses, missed, % taken, streaks

Run locally:   uvicorn app:app --reload --host 0.0.0.0 --port 8000
Deploy:        push to GitHub, import in Vercel with root directory = backend
"""

from __future__ import annotations

import hashlib
import logging
import os
from collections import OrderedDict

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from pipeline.env import load_env

load_env()   # backend/.env for local runs (GEMINI_API_KEY, GEMINI_MODEL)

from pipeline.graph import run_scan  # noqa: E402
from pipeline.llm import FakeLLM, ai_configured, make_llm, provider_name
from pipeline.retriever import get_index
from pipeline.calendar_ics import build_schedule
from pipeline.tracker import TrackerRequest, TrackerResponse, build_tracker
from pipeline.schemas import ScanResponse, ScheduleRequest, ScheduleResponse

log = logging.getLogger("rxread")

MAX_UPLOAD_BYTES = 4 * 1024 * 1024   # Vercel rejects request bodies over 4.5 MB
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/heif", "application/octet-stream"}

app = FastAPI(title="RxRead API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_llm = None

# Same photo uploaded again (retake on stage, double tap) -> same answer instantly, no extra AI cost.
_CACHE: OrderedDict[str, ScanResponse] = OrderedDict()
_CACHE_SIZE = 64


def get_llm():
    global _llm
    if _llm is None:
        try:
            _llm = make_llm()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=f"AI is not configured on the server: {exc}") from exc
    return _llm


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "ai_configured": ai_configured(),
        "ai_provider": provider_name(),
        "medicines_loaded": len(get_index().medicines),
    }


@app.post("/scan", response_model=ScanResponse)
async def scan(file: UploadFile = File(...)):
    if file.content_type and file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Please upload a photo (JPEG or PNG)")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Photo is too large. Compress it to under 4 MB before uploading")

    key = hashlib.sha256(data).hexdigest()
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key].model_copy(deep=True)

    llm = get_llm()
    try:
        result = run_scan(data, llm)
        if result.ok:
            _CACHE[key] = result.model_copy(deep=True)
            if len(_CACHE) > _CACHE_SIZE:
                _CACHE.popitem(last=False)
        return result
    except ValueError as exc:   # unreadable image
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:    # AI or network failure - never crash the app on stage
        log.exception("scan failed")
        return ScanResponse(ok=False, message=f"Could not read the prescription right now. Please try again. ({type(exc).__name__})")


@app.get("/demo", response_model=ScanResponse)
def demo():
    blank = np.full((1200, 900, 3), 255, np.uint8)
    cv2.putText(blank, "Rx", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    ok, buf = cv2.imencode(".jpg", blank)
    return run_scan(buf.tobytes(), FakeLLM())


@app.get("/medicines/search")
def search_medicines(q: str, limit: int = 8):
    index = get_index()
    return [
        {**index.medicines[c.index], "score": c.score}
        for c in index.search(q, limit=max(1, min(limit, 20)))
    ]


def _schedule(req: ScheduleRequest) -> ScheduleResponse:
    if not req.medicines:
        raise HTTPException(status_code=400, detail="No medicines to schedule")
    try:
        return build_schedule(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/schedule", response_model=ScheduleResponse)
def schedule(req: ScheduleRequest):
    return _schedule(req)


@app.post("/schedule.ics")
def schedule_ics(req: ScheduleRequest):
    return Response(
        content=_schedule(req).ics,
        media_type="text/calendar; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="rxread-medicines.ics"'},
    )


@app.post("/tracker/summary", response_model=TrackerResponse)
def tracker_summary(req: TrackerRequest):
    try:
        return build_tracker(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
