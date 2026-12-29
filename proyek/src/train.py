"""Latih baseline, versi stabil, dan versi kandidat memakai data dev saja."""
import json
import re
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from data import ROOT, SEED
from evaluate import best_threshold, bootstrap_ci, expected_cost, metrics, paired_bootstrap

C_GRID = [0.5, 1, 2, 5, 10]
KEEP = 0.25
MARGIN = 1.0  # batas biaya tambahan per 100 ulasan, dari PROTOKOL.md
KEYWORDS = re.compile(r"\b(tidak|rusak|kecewa|lama|jelek|salah|kurang|cacat)\b")
HASIL = ROOT / "hasil"


def make_model(C, vocabulary=None):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2 if vocabulary is None else 1,
                                  sublinear_tf=True, vocabulary=vocabulary)),
        ("clf", LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=SEED)),
    ])


def fit_full(text, y, C):
    return make_model(C).fit(text, y)


def fit_pruned(text, y, C, keep=KEEP):
    """Simpan sebagian fitur dengan |koefisien| terbesar, lalu latih ulang."""
    full = fit_full(text, y, C)
    names = full["tfidf"].get_feature_names_out()
    top = np.abs(full["clf"].coef_[0]).argsort()[::-1][: int(len(names) * keep)]
    return make_model(C, vocabulary=sorted(names[top])).fit(text, y)


def choose_C(text, y, groups):
    """C dengan log loss terkecil pada CV 5 lipatan per produk."""
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(text, y, groups))
    loss = {C: np.mean([log_loss(y[v], fit_full(text[t], y[t], C).predict_proba(text[v])[:, 1]) for t, v in folds])
            for C in C_GRID}
    return min(loss, key=loss.get)


def crossfit_thresholds(y, prob, fold, **cost):
    """Threshold tiap lipatan dipilih dari prediksi lipatan lain."""
    return {int(k): best_threshold(y[fold != k], prob[fold != k], **cost) for k in np.unique(fold)}


def fold_summary(y, prob, fold, thr_by_fold):
    rows = pd.DataFrame([metrics(y[fold == k], prob[fold == k], thr_by_fold[int(k)]) for k in np.unique(fold)])
    return {m: [float(rows[m].mean()), float(rows[m].std(ddof=1))]
            for m in ("cost", "recall", "precision", "f1", "pr_auc", "ece")}


def keyword_prob(text):
    return np.array([float(bool(KEYWORDS.search(t))) for t in text])


def main():
    dev = pd.read_csv(ROOT / "data" / "dev.csv")
    text, y, fold, groups = dev["text"].to_numpy(), dev["y"].to_numpy(), dev["fold"].to_numpy(), dev["product"].to_numpy()

    oof = {"stabil": np.zeros(len(dev)), "kandidat": np.zeros(len(dev))}
    chosen = []
    for k in range(5):
        tr, va = fold != k, fold == k
        C = choose_C(text[tr], y[tr], groups[tr])
        chosen.append(C)
        oof["stabil"][va] = fit_full(text[tr], y[tr], C).predict_proba(text[va])[:, 1]
        oof["kandidat"][va] = fit_pruned(text[tr], y[tr], C).predict_proba(text[va])[:, 1]
    print("C tiap lipatan:", chosen)
    pd.DataFrame({"row_id": dev.row_id, "fold": fold, "y": y, **oof}).to_csv(HASIL / "oof.csv", index=False)

    half = {k: 0.5 for k in range(5)}
    summary = {
        "selalu_keluhan": fold_summary(y, np.ones(len(y)), fold, half),
        "kata_kunci": fold_summary(y, keyword_prob(text), fold, half),
        "stabil": fold_summary(y, oof["stabil"], fold, crossfit_thresholds(y, oof["stabil"], fold)),
        "kandidat": fold_summary(y, oof["kandidat"], fold, crossfit_thresholds(y, oof["kandidat"], fold)),
    }
    (HASIL / "cv.json").write_text(json.dumps({"C_per_lipatan": chosen, "ringkasan": summary}, indent=2), encoding="utf-8")
    print(pd.DataFrame({m: {k: "%.3f+-%.3f" % tuple(v) for k, v in s.items()} for m, s in summary.items()}))

    final_C = choose_C(text, y, groups)
    thr = {v: best_threshold(y, oof[v]) for v in oof}
    sens = {v: {f"{c}:1": {"threshold": best_threshold(y, oof[v], c_fn=c),
                           "cost_di_thr": expected_cost(y, oof[v], best_threshold(y, oof[v], c_fn=c), c_fn=c),
                           "cost_di_0.5": expected_cost(y, oof[v], 0.5, c_fn=c)} for c in (3, 5, 10)} for v in oof}
    models = {"stabil": fit_full(text, y, final_C), "kandidat": fit_pruned(text, y, final_C)}
    for v, model in models.items():
        path = ROOT / "models" / v
        joblib.dump(model, path / "model.joblib", compress=3)
        meta = {"version": v, "threshold": thr[v], "C": final_C, "n_features": len(model["tfidf"].vocabulary_),
                "trained_at": date.today().isoformat(), "sklearn_version": sklearn.__version__,
                "n_train": len(dev), "oof_metrics": metrics(y, oof[v], thr[v])}
        (path / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    diff = paired_bootstrap(y, oof["stabil"], thr["stabil"], oof["kandidat"], thr["kandidat"], groups)
    decision = {"C_final": final_C, "threshold": thr, "kepekaan_biaya": sens,
                "selisih_biaya_kandidat_minus_stabil": diff, "margin": MARGIN, "syarat_biaya_lolos": diff[2] < MARGIN,
                "ci_biaya_oof": {v: bootstrap_ci(lambda i, p=oof[v], t=thr[v]: expected_cost(y[i], p[i], t), groups) for v in oof}}
    (HASIL / "keputusan.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(json.dumps(decision, indent=1))

    rows = []
    rng = np.random.default_rng(SEED)
    for frac in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        for k in range(5):
            products = rng.permutation(np.unique(groups[fold != k]))
            tr = np.isin(groups, products[: int(len(products) * frac)]) & (fold != k)
            m = fit_full(text[tr], y[tr], final_C)
            f1 = [metrics(y[s], m.predict_proba(text[s])[:, 1], 0.5)["f1"] for s in (tr, fold == k)]
            rows.append({"frac": frac, "fold": k, "n": int(tr.sum()), "latih": f1[0], "validasi": f1[1]})
    pd.DataFrame(rows).to_csv(HASIL / "learning_curve.csv", index=False)
    print(pd.DataFrame(rows).groupby("frac")[["n", "latih", "validasi"]].mean().round(3))

    trade = []
    for keep in (1.0, 0.5, 0.25, 0.1, 0.05):
        p = np.zeros(len(y)); size = []
        for k in range(5):
            m = fit_pruned(text[fold != k], y[fold != k], final_C, keep)
            p[fold == k] = m.predict_proba(text[fold == k])[:, 1]; size.append(len(m["tfidf"].vocabulary_))
        t = best_threshold(y, p)
        trade.append({"sisa": keep, "fitur": int(np.mean(size)), "threshold": t, "biaya": expected_cost(y, p, t), "f1": metrics(y, p, t)["f1"]})
    pd.DataFrame(trade).to_csv(HASIL / "pruning.csv", index=False)
    print(pd.DataFrame(trade).round(3))


if __name__ == "__main__":
    main()
