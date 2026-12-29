"""Ukur latency model saja dan latency lewat HTTP (Praktikum 3 nomor 4).

Jalankan server lebih dulu: uvicorn main:app --port 8000
Lalu: python benchmark.py [url]
"""
import json
import sys
import time

import joblib
import numpy as np
import requests
from sklearn.datasets import load_breast_cancer


def benchmark(predict_fn, sample, n_warmup=20, n_runs=200):  # fungsi modul Bab 5.4
    for _ in range(n_warmup):  # pemanasan: hindari bias inisialisasi
        predict_fn(sample)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predict_fn(sample)
        times.append((time.perf_counter() - t0) * 1000)  # ms
    times = np.array(times)
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "throughput_rps": float(1000 / times.mean()),
    }


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    sample = load_breast_cancer().data[0]
    model = joblib.load("model.joblib")
    session = requests.Session()

    def predict_model(x):
        model.predict_proba(x.reshape(1, -1))

    def predict_http(x):
        session.post(f"{url}/predict", json={"values": x.tolist()}, timeout=10).raise_for_status()

    hasil = {"model saja": benchmark(predict_model, sample), "lewat HTTP": benchmark(predict_http, sample)}
    print(json.dumps(hasil, indent=2))
    with open("hasil/latency.json", "w") as f:
        json.dump(hasil, f, indent=2)
