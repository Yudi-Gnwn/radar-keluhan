"""Latency p50 per tahap: TF-IDF dan regresi logistik diukur terpisah."""
import json

import joblib
import pandas as pd

from benchmark import benchmark
from data import ROOT

samples = pd.read_csv(ROOT / "data" / "dev.csv")["text"].sample(200, random_state=42).tolist()
out = {}
for v in ("stabil", "kandidat"):
    m = joblib.load(ROOT / "models" / v / "model.joblib")
    rows = [m["tfidf"].transform([t]) for t in samples]
    out[v] = {"tfidf_p50_ms": benchmark(lambda t: m["tfidf"].transform([t]), samples)["p50_ms"],
              "klasifikasi_p50_ms": benchmark(m["clf"].predict_proba, rows)["p50_ms"]}
(ROOT / "hasil" / "latency_tahap.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(out)
