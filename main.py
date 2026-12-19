import base64
import logging
from threading import Lock
from time import perf_counter
from fastapi.responses import PlainTextResponse, JSONResponse
import os
from contextlib import asynccontextmanager
import io
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pipeline import DEMO_INPUTS, run_pipeline, load_model, predict_mask

logger = logging.getLogger("uvicorn.error")
metrics_lock = Lock()
metrics = dict(requests_total=0, errors_total=0,
               inference_seconds_sum=0.0, inference_seconds_count=0)


@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.device = torch.device(os.getenv("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    state.threshold = float(os.getenv("DETECTION_THRESHOLD", "0.5"))
    state.min_area = int(os.getenv("MIN_AREA_PX", "100"))
    if not 0 <= state.threshold <= 1 or state.min_area < 0:
        raise ValueError("Invalid detection threshold or minimum area")
    state.max_bytes = int(float(os.getenv("MAX_UPLOAD_MB", "20")) * 1024**2)
    if state.max_bytes < 1:
        raise ValueError("MAX_UPLOAD_MB must be positive")
    state.model = load_model(os.getenv("MODEL_PATH", "best_unet.pth"), state.device)
    try:
        yield
    finally:
        state.model = None


app = FastAPI(lifespan=lifespan, title="Marine Oil-Spill Intelligence API")

# Allows a frontend running on a different port/domain to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your real frontend URL before real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.middleware("http")
async def observe(request, call_next):
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        with metrics_lock:
            metrics["requests_total"] += 1
            metrics["errors_total"] += int(status >= 400)
        logger.info("%s %s status=%d duration=%.4fs", request.method,
                    request.url.path, status, perf_counter() - start)


@app.get("/health")
def health():
    loaded = getattr(app.state, "model", None) is not None
    return JSONResponse({"model_loaded": loaded, "device": str(getattr(app.state, "device", None))},
                        status_code=200 if loaded else 503)


@app.get("/metrics")
def prometheus():
    with metrics_lock:
        values = "".join(f"{key} {value}\n" for key, value in metrics.items())
    return PlainTextResponse("# TYPE requests_total counter\n# TYPE errors_total counter\n"
                             "# TYPE inference_seconds summary\n" + values,
                             media_type="text/plain; version=0.0.4")


def decode_upload(file, limit):
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, f"Upload exceeds {limit / 1024**2:g} MB")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"PNG", "JPEG", "TIFF"}:
                raise HTTPException(415, "Expected PNG, JPEG or TIFF")
            if min(image.size) < 2:
                raise HTTPException(422, "Image must be at least 2 by 2 pixels")
            if image.width * image.height > 32_000_000:
                raise HTTPException(413, "Image exceeds 32 megapixels")
            return np.array(image.convert("L"), dtype=np.float32)
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Decoded image is too large") from exc
    except (OSError, ValueError, SyntaxError, EOFError, OverflowError) as exc:
        raise HTTPException(422, "Cannot decode image. Use PNG, JPEG or TIFF.") from exc


@app.get("/")
def root():
    return {"status": "ok", "message": "Marine Oil-Spill Intelligence API is running"}


@app.post("/analyze")
def analyze(file: UploadFile = File(...)):
    """
    Upload a SAR image. Runs it through the full pipeline:
    detection -> characterization -> drift estimate -> AIS correlation -> ranking.

    NOTE: geotransform and AIS data are currently EXAMPLE/FAKE values (see
    pipeline.py) since real geolocation + real AIS integration aren't wired
    up yet. Results are illustrative of the pipeline mechanics, not yet a
    real analysis of the uploaded image's true location.
    """
    started = perf_counter()
    state = app.state
    array = decode_upload(file, state.max_bytes)
    inference_start = perf_counter()
    mask = predict_mask(state.model, array, state.threshold, state.device)
    elapsed = perf_counter() - inference_start
    with metrics_lock:
        metrics["inference_seconds_sum"] += elapsed
        metrics["inference_seconds_count"] += 1

    result = run_pipeline(mask, min_area=state.min_area, **DEMO_INPUTS)
    buffer = io.BytesIO()
    Image.fromarray(mask.astype(bool)).save(buffer, format="PNG")
    return {
        "mask_png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
        **(result or {"spill_detected": False}),
        "processing_seconds": perf_counter() - started,
        "simulated_inputs": dict.fromkeys(
            ("geotransform", "ais_vessels", "wind", "current",
             "hours_since_release", "event_time"), True),
        "disclaimer": "Demo only. Location, timing, drift inputs and vessels are simulated. "
                      "Vessel rankings cannot establish responsibility.",
    }
