"""Serving with onnxruntime only (no PyTorch in the image).  uvicorn imgclf.api:app"""
from __future__ import annotations

import io
import json
import os
import time
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .preprocess import preprocess

MAX_BYTES = 8 * 1024 * 1024
TYPES = {"image/jpeg", "image/png", "image/webp"}
app = FastAPI(title="Image classifier (ONNX Runtime)", version="2.0.0")


@lru_cache
def model():
    path = os.environ.get("MODEL_PATH", "artifacts/model.int8.onnx")
    labels = os.environ.get("LABELS_PATH", "artifacts/labels.json")
    if not os.path.exists(path):
        raise HTTPException(503, "model not found; run python -m imgclf.pipeline")
    with open(labels, encoding="utf-8") as f:
        names = json.load(f)
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"]), names, os.path.basename(path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile, top_k: int = 3) -> dict:
    if file.content_type not in TYPES:
        raise HTTPException(415, f"send one of {sorted(TYPES)}")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 8 MB")
    try:
        img = Image.open(io.BytesIO(data))
        x = preprocess(img)[None]
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "not a readable image")
    sess, names, name = model()
    t0 = time.perf_counter()
    logits = sess.run(None, {"image": x})[0][0]
    ms = (time.perf_counter() - t0) * 1000
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(-p)[:max(1, min(top_k, len(names)))]
    return {"predictions": [{"label": names[i], "probability": round(float(p[i]), 4)} for i in top],
            "inference_ms": round(ms, 2), "model": name}
