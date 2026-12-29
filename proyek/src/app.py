"""Layanan Radar Keluhan. Jalankan: uvicorn app:create_app --factory --port 8000"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints

from predict import MODELS, load_predictor


class Review(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]


class Prediction(BaseModel):
    probability: float
    label: Literal["keluhan", "bukan_keluhan"]
    threshold: float
    model_version: str


def create_app(version: str | None = None, log_path: Path | None = None, root: Path = MODELS) -> FastAPI:
    predictor = load_predictor(version or os.getenv("MODEL_VERSION", "kandidat"), root)
    log_file = Path(log_path or os.getenv("LOG_PATH", "prediksi.jsonl"))
    app = FastAPI(title="Radar Keluhan", version="1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": predictor.version}

    @app.post("/predict", response_model=Prediction, description="Peluang sebuah ulasan bernada keluhan (0 sampai 1).")
    def predict(review: Review):
        start = time.perf_counter()
        prob = predictor.predict_proba(review.text)
        label = "keluhan" if prob >= predictor.threshold else "bukan_keluhan"
        # Teks ulasan sengaja tidak dicatat.
        row = {"ts": datetime.now(timezone.utc).isoformat(), "model_version": predictor.version, "probability": prob,
               "label": label, "n_words": len(review.text.split()), "latency_ms": (time.perf_counter() - start) * 1000}
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return Prediction(probability=prob, label=label, threshold=predictor.threshold, model_version=predictor.version)

    return app
