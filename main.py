"""Веб-сервис FastAPI для загрузки и распознавания одежды (использует готовые веса CNN)."""

from __future__ import annotations

import base64
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from model_utils import (
    CLASSES,
    IMAGE_SIZE,
    FitMode,
    InvertMode,
    load_trained_model,
    prepare_image,
)

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "model" / "fashion_cnn.weights.h5"
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 МБ


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    app_instance.state.model = load_trained_model(WEIGHTS_PATH) if WEIGHTS_PATH.is_file() else None
    yield


app = FastAPI(
    title="Fashion-MNIST CNN",
    description="Веб-сервис для загрузки и распознавания предметов одежды",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_model() -> Any:
    model = getattr(app.state, "model", None)
    if model is None:
        if not WEIGHTS_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail="Веса модели не найдены. Сначала выполните обучение в train_fashion_mnist.ipynb.",
            )
        model = load_trained_model(WEIGHTS_PATH)
        app.state.model = model
    return model


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "model", None) is not None,
    }


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    invert_mode: InvertMode = Form("auto"),
    fit_mode: FitMode = Form("smart"),
) -> dict[str, Any]:
    model = _get_model()

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Файл больше 10 МБ.")

    try:
        prep = prepare_image(raw_bytes, invert_mode=invert_mode, fit_mode=fit_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    start = time.perf_counter()
    raw_probs = np.asarray(model(prep.tensor, training=False), dtype=np.float64)[0]
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    total = float(raw_probs.sum())
    if total > 0:
        raw_probs = raw_probs / total

    probabilities = []
    for idx, cls_meta in enumerate(CLASSES):
        p = float(raw_probs[idx])
        probabilities.append(
            {
                "id": cls_meta["id"],
                "en": cls_meta["en"],
                "ru": cls_meta["ru"],
                "probability": round(p, 6),
                "percent": round(p * 100.0, 2),
            }
        )
    probabilities.sort(key=lambda item: item["probability"], reverse=True)

    preview_b64 = base64.b64encode(prep.preview_png_bytes).decode("ascii")
    return {
        "filename": Path(file.filename or "image.png").name,
        "predicted_class": probabilities[0],
        "probabilities": probabilities,
        "preprocessing": {
            "invert_applied": prep.invert_applied,
            "invert_mode": invert_mode,
            "fit_mode": prep.fit_mode,
            "original_size": list(prep.original_size),
            "model_input_size": [IMAGE_SIZE, IMAGE_SIZE],
            "preview_data_url": f"data:image/png;base64,{preview_b64}",
        },
        "inference_ms": elapsed_ms,
    }
