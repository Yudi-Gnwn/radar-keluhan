"""Pemeriksaan tambahan untuk laporan. Semua memakai data dev, setelah model dikunci. Tidak mengubah model."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from data import RAW, ROOT
from evaluate import metrics, paired_bootstrap, wilson
from train import crossfit_thresholds, fold_summary

H = ROOT / "hasil"


def main():
    dev, raw = pd.read_csv(ROOT / "data" / "dev.csv"), pd.read_csv(RAW)
    text, y, fold = dev["text"].to_numpy(), dev["y"].to_numpy(), dev["fold"].to_numpy()
    emosi = pd.crosstab(raw["Emotion"], raw["Sentiment"])
    out = {"aturan_bintang_maks_3": metrics(y, (dev["rating"] <= 3).to_numpy(float), 0.5),
           "aturan_bintang_per_lipatan": fold_summary(y, (dev["rating"] <= 3).to_numpy(float), fold, {k: 0.5 for k in range(5)}),
           "keluhan_per_bintang": dev.groupby("rating")["y"].agg(["sum", "count"]).T.to_dict(),
           "emosi_per_sentimen": emosi.T.to_dict()}

    vec = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    lain = {"naive_bayes": lambda: ComplementNB(), "svm_linear": lambda: LinearSVC(random_state=42)}
    out["model_lain"] = {}
    for nama, clf in lain.items():
        skor = np.zeros(len(y))
        for k in range(5):
            m = Pipeline([("tfidf", vec()), ("clf", clf())]).fit(text[fold != k], y[fold != k])
            t = text[fold == k]
            # LinearSVC tidak memberi peluang, jadi margin diubah ke 0-1 hanya agar threshold bisa dipilih di grid yang sama.
            skor[fold == k] = m.predict_proba(t)[:, 1] if hasattr(m, "predict_proba") else 1 / (1 + np.exp(-2 * m.decision_function(t)))
        out["model_lain"][nama] = fold_summary(y, skor, fold, crossfit_thresholds(y, skor, fold))

    # Selisih biaya bila threshold dipilih per lipatan, seperti di tabel validasi silang (bukan satu threshold untuk seluruh dev).
    oof = pd.read_csv(H / "oof.csv")
    thr = {v: np.vectorize(crossfit_thresholds(y, oof[v].to_numpy(), fold).get)(fold) for v in ("stabil", "kandidat")}
    out["selisih_threshold_per_lipatan"] = paired_bootstrap(y, oof["stabil"], thr["stabil"], oof["kandidat"], thr["kandidat"], dev["product"])

    tag = pd.read_csv(H / "error_tags.csv")
    hitung = pd.crosstab(tag["tag"], tag["jenis"])
    out["biaya_per_tag"] = (5 * hitung["FN"] + hitung["FP"]).to_dict()
    b5 = dev["rating"] == 5
    salah = (oof["kandidat"] >= 0.37).to_numpy() != y
    out["bintang_5"] = {"bagian_data": b5.mean(), "bagian_kesalahan": salah[b5].sum() / salah.sum(), "tag_kata_negatif_dari_bintang_5": int(((tag["tag"] == "pujian memakai kata negatif") & (tag["rating"] == 5)).sum())}

    m = joblib.load(ROOT / "models" / "kandidat" / "model.joblib")
    urut = np.argsort(m["clf"].coef_[0]); kata = m["tfidf"].get_feature_names_out()
    out["bobot"] = {"keluhan": list(kata[urut[::-1][:15]]), "bukan_keluhan": list(kata[urut[:15]])}
    out["selang_tag"] = {t: [n, *wilson(n, 100)] for t, n in pd.read_csv(H / "error_tags.csv")["tag"].value_counts().items()}
    (H / "pemeriksaan_laporan.json").write_text(json.dumps(out, indent=2, default=int, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, default=int, ensure_ascii=False))


if __name__ == "__main__":
    main()
