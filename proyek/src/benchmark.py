"""Bandingkan latency dan ukuran dua versi model (fungsi benchmark modul Bab 5.4)."""
import json
import time

import joblib
import numpy as np
import pandas as pd

from data import ROOT


def benchmark(predict_fn, samples, n_warmup=20, n_runs=200):
    for i in range(n_warmup):
        predict_fn(samples[i % len(samples)])
    times = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        predict_fn(samples[i % len(samples)])
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)), "throughput_rps": float(1000 / times.mean())}


if __name__ == "__main__":
    samples = pd.read_csv(ROOT / "data" / "dev.csv")["text"].sample(200, random_state=42).tolist()
    models = {v: joblib.load(ROOT / "models" / v / "model.joblib") for v in ("stabil", "kandidat")}
    runs = {v: [] for v in models}
    for r in range(5):  # urutan ditukar tiap putaran agar kondisi laptop tidak memihak satu versi
        for v in (list(models) if r % 2 == 0 else list(models)[::-1]):
            runs[v].append(benchmark(lambda s, m=models[v]: m.predict_proba([s]), samples))
    out = {}
    for v, model in models.items():
        out[v] = {k: float(np.median([x[k] for x in runs[v]])) for k in runs[v][0]}
        out[v]["p50_rentang"] = [min(x["p50_ms"] for x in runs[v]), max(x["p50_ms"] for x in runs[v])]
        out[v]["file_kb"] = (ROOT / "models" / v / "model.joblib").stat().st_size / 1024
        out[v]["fitur"] = len(model["tfidf"].vocabulary_)
    (ROOT / "hasil" / "latency.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    path = ROOT / "hasil" / "keputusan.json"
    decision = json.loads(path.read_text(encoding="utf-8"))
    decision["syarat_latency_lolos"] = out["kandidat"]["p95_ms"] < 200
    decision["model_utama"] = "kandidat" if decision["syarat_biaya_lolos"] and decision["syarat_latency_lolos"] else "stabil"
    path.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1), decision["model_utama"])
