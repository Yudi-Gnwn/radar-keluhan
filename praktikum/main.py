from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np

app = FastAPI(title="Layanan Prediksi")
model = joblib.load("model.joblib")  # dimuat sekali saat start-up


class Features(BaseModel):
    values: list[float] = Field(..., min_length=30, max_length=30)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", description="probability = peluang tumor JINAK. label: 1 = jinak, 0 = ganas.")
def predict(f: Features):
    x = np.array(f.values).reshape(1, -1)
    proba = float(model.predict_proba(x)[0, 1])
    return {"probability": proba, "label": int(proba >= 0.5)}
