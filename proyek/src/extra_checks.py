"""Pemeriksaan tambahan setelah model dikunci. Tidak ada keputusan model yang diubah dari sini."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import log_loss

from data import ROOT
from monitor import check_drift, signals
from train import fit_full

H = ROOT / "hasil"
dev = pd.read_csv(ROOT / "data" / "dev.csv")
text, y, fold = dev["text"].to_numpy(), dev["y"].to_numpy(), dev["fold"].to_numpy()
out = {}

# 1. C terpilih berada di ujung grid. Apakah nilai yang lebih besar mengubah hasil?
out["C_lebih_besar"] = {}
for C in (5, 10, 20, 50):
    p = np.zeros(len(y))
    for k in range(5):
        p[fold == k] = fit_full(text[fold != k], y[fold != k], C).predict_proba(text[fold == k])[:, 1]
    out["C_lebih_besar"][C] = {"log_loss": log_loss(y, p), "f1_di_0.5": float(2 * ((p >= .5) & (y == 1)).sum() / ((p >= .5).sum() + y.sum()))}

# 2. Precision dan biaya bila proporsi keluhan di lapangan lebih kecil (recall dan FPR data uji dianggap tetap).
t = json.loads((H / "test_final.json").read_text())["model"]["kandidat"]
tpr, fpr = t["tp"] / (t["tp"] + t["fn"]), t["fp"] / (t["fp"] + t["tn"])
out["prevalensi"] = {q: {"precision": q * tpr / (q * tpr + (1 - q) * fpr), "biaya_per_100": 100 * (5 * q * (1 - tpr) + (1 - q) * fpr),
                         "biaya_tanpa_model": 100 * min(5 * q, 1 - q), "ditandai_per_100": 100 * (q * tpr + (1 - q) * fpr)} for q in (.52, .3, .1, .05)}

# 3. Audit mingguan: 100 ulasan yang ditandai dan 100 yang tidak, dilabeli terpisah.
meta = json.loads((ROOT / "models/kandidat/meta.json").read_text())["oof_metrics"]
prev = y.mean()


def rates(q, tpr, fpr):
    """Proporsi salah di antara yang ditandai dan di antara yang tidak ditandai."""
    flagged = q * tpr + (1 - q) * fpr
    return (1 - q) * fpr / flagged, q * (1 - tpr) / (1 - flagged)


tpr0, fpr0 = meta["tp"] / (meta["tp"] + meta["fn"]), meta["fp"] / (meta["fp"] + meta["tn"])
e_flag, e_miss = rates(prev, tpr0, fpr0)
lim_flag, lim_miss = (int(binom.ppf(.995, 100, e)) for e in (e_flag, e_miss))


def alarm(flag, miss):
    return float(1 - binom.cdf(lim_flag, 100, flag) * binom.cdf(lim_miss, 100, miss))


flip = lambda r: .8 * r + .2 * (1 - r)
out["audit"] = {"proporsi_salah_ditandai": e_flag, "proporsi_salah_tidak_ditandai": e_miss,
                "batas_ditandai": lim_flag, "batas_tidak_ditandai": lim_miss, "salah_alarm": alarm(e_flag, e_miss),
                **{f"tertangkap_recall_{r}": alarm(*rates(prev, r, fpr0)) for r in (.95, .90, .85)},
                "tertangkap_20%_label_berubah": alarm(flip(e_flag), flip(e_miss)),
                "salah_alarm_bila_keluhan_10%": alarm(*rates(.1, tpr0, fpr0))}

# 4. Apakah alarm diam pada data uji yang memang berasal dari sumber yang sama?
oof, test, tp = pd.read_csv(H / "oof.csv"), pd.read_csv(ROOT / "data/test.csv"), pd.read_csv(H / "test_prob.csv")
thr = json.loads((ROOT / "models/kandidat/meta.json").read_text())["threshold"]
mk = lambda p, s: pd.DataFrame({"probability": p, "n_words": s.str.split().str.len(), "label": (p >= thr).astype(int)})
ref, new = mk(oof["kandidat"], dev["text"]), mk(tp["kandidat"], test["text"])
limits = json.loads((H / "ambang_drift.json").read_text())
out["drift_data_uji"] = {"n": len(new), "sinyal": signals(ref, new), "alert": check_drift(ref, new, limits)}

# 5. Teks tanpa satu pun kata yang dikenal model selalu mendapat peluang dari intersep.
model = joblib.load(ROOT / "models/kandidat/model.joblib")
kosong = model["tfidf"].transform(test["text"]).getnnz(axis=1) == 0
out["tanpa_kata_dikenal"] = {"peluang": float(model.predict_proba(["asdfgh"])[0, 1]), "n_data_uji": int(kosong.sum()), "bukan_keluhan": int((kosong & (test["y"] == 0)).sum()),
                             "salah_alarm_data_uji": t["fp"]}
(H / "pemeriksaan_tambahan.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=1))
