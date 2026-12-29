"""Sinyal drift: PSI skor, PSI panjang ulasan, dan proporsi keluhan."""
import json

import numpy as np
import pandas as pd

from data import ROOT, SEED
from evaluate import metrics
from predict import load_predictor

WINDOW = 500


def psi(expected, actual, bins=10) -> float:  # modul Bab 7.5
    cuts = np.percentile(expected, np.linspace(0, 100, bins + 1))
    cuts[0], cuts[-1] = -np.inf, np.inf
    e = np.histogram(expected, cuts)[0] / len(expected)
    a = np.histogram(actual, cuts)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def signals(ref: pd.DataFrame, window: pd.DataFrame) -> dict:
    """Kolom yang dipakai: probability, n_words, label (1 = diprediksi keluhan)."""
    return {"psi_skor": psi(ref["probability"], window["probability"]),
            "psi_panjang": psi(ref["n_words"], window["n_words"]),
            "proporsi_keluhan": float(window["label"].mean())}


def check_drift(ref: pd.DataFrame, window: pd.DataFrame, limits: dict) -> list[str]:
    """Nama sinyal yang berada di luar batas [bawah, atas]."""
    return [k for k, v in signals(ref, window).items() if not limits[k][0] <= v <= limits[k][1]]


def fit_limits(ref: pd.DataFrame, n=1000, seed=SEED) -> dict:
    """Batas dari jendela tanpa drift: 1% salah alarm per sinyal."""
    rng = np.random.default_rng(seed)
    sims = pd.DataFrame([signals(ref, ref.iloc[rng.integers(0, len(ref), WINDOW)]) for _ in range(n)])
    return {"psi_skor": [0.0, float(sims.psi_skor.quantile(.99))], "psi_panjang": [0.0, float(sims.psi_panjang.quantile(.99))],
            "proporsi_keluhan": [float(sims.proporsi_keluhan.quantile(.005)), float(sims.proporsi_keluhan.quantile(.995))]}


def english_reviews(predictor) -> pd.DataFrame:
    """Ulasan bahasa Inggris buatan untuk simulasi, bukan data nyata."""
    things = ["item", "shirt", "phone case", "lamp", "book", "bag", "cable", "speaker", "shoes", "watch"]
    good = ["great {} and fast delivery", "love this {} so much", "the {} works perfectly, highly recommended", "good quality {} for the price"]
    bad = ["the {} arrived broken", "terrible {} , waste of money", "the {} stopped working after two days", "wrong {} sent and seller did not reply"]
    rows = [(t.format(x), y) for y, ts in ((0, good), (1, bad)) for t in ts for x in things]
    df = pd.DataFrame(rows, columns=["text", "y"])
    df["probability"] = df["text"].map(predictor.predict_proba)
    return df


def simulate():
    decision = json.loads((ROOT / "hasil" / "keputusan.json").read_text())
    v = decision["model_utama"]
    predictor = load_predictor(v)
    dev, oof = pd.read_csv(ROOT / "data" / "dev.csv"), pd.read_csv(ROOT / "hasil" / "oof.csv")
    ref = pd.DataFrame({"probability": oof[v], "y": dev["y"], "category": dev["category"], "text": dev["text"]})
    eng = english_reviews(predictor)
    for d in (ref, eng):
        d["n_words"] = d["text"].str.split().str.len()
        d["label"] = (d["probability"] >= predictor.threshold).astype(int)
    limits = fit_limits(ref)
    rng = np.random.default_rng(SEED + 1)
    take = lambda d, n: d.iloc[rng.integers(0, len(d), n)]

    def concept():
        w = take(ref, WINDOW).copy()
        flip = rng.random(WINDOW) < 0.2
        w.loc[:, "y"] = np.where(flip, 1 - w["y"], w["y"])
        return w

    scenarios = {
        "tanpa drift": lambda: take(ref, WINDOW),
        "30% ulasan bahasa Inggris": lambda: pd.concat([take(ref, 350), take(eng, 150)]),
        "hanya kategori Camera": lambda: take(ref[ref.category == "Camera"], WINDOW),
        "keluhan naik menjadi 80%": lambda: pd.concat([take(ref[ref.y == 1], 400), take(ref[ref.y == 0], 100)]),
        "concept drift: 20% label berubah": concept,
    }
    rows = []
    for name, make in scenarios.items():
        runs = [make() for _ in range(200)]
        fired = [check_drift(ref, w, limits) for w in runs]
        m = [metrics(w["y"], w["probability"], predictor.threshold) for w in runs]
        rows.append({"skenario": name, **{f"alert_{k}": np.mean([k in f for f in fired]) for k in limits},
                     "ada_alert": np.mean([bool(f) for f in fired]), "recall": np.mean([x["recall"] for x in m]), "f1": np.mean([x["f1"] for x in m])})
    return limits, pd.DataFrame(rows)


if __name__ == "__main__":
    limits, table = simulate()
    (ROOT / "hasil" / "ambang_drift.json").write_text(json.dumps(limits, indent=2), encoding="utf-8")
    table.to_csv(ROOT / "hasil" / "drift.csv", index=False)
    print(json.dumps(limits, indent=1)); print(table.round(3).to_string())
