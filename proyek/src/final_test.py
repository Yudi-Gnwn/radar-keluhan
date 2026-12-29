"""Buka data uji satu kali. Menolak berjalan bila hasilnya sudah ada."""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from data import ROOT
from evaluate import bootstrap_ci, metrics, paired_bootstrap
from train import keyword_prob

OUT = ROOT / "hasil" / "test_final.json"
if OUT.exists():
    sys.exit("Data uji sudah pernah dibuka. Hasilnya ada di hasil/test_final.json")

test = pd.read_csv(ROOT / "data" / "test.csv")
text, y, groups = test["text"].to_numpy(), test["y"].to_numpy(), test["product"].to_numpy()
prob = {"selalu_keluhan": np.ones(len(y)), "kata_kunci": keyword_prob(text)}
thr = {"selalu_keluhan": 0.5, "kata_kunci": 0.5}
for v in ("stabil", "kandidat"):
    prob[v] = joblib.load(ROOT / "models" / v / "model.joblib").predict_proba(text)[:, 1]
    thr[v] = json.loads((ROOT / "models" / v / "meta.json").read_text())["threshold"]

out = {"n": len(y), "model": {}}
for v in prob:
    out["model"][v] = metrics(y, prob[v], thr[v])
    for m in ("cost", "recall", "precision", "f1", "pr_auc"):
        out["model"][v][m + "_ci"] = bootstrap_ci(lambda i: metrics(y[i], prob[v][i], thr[v])[m], groups, n=1000)
a, b = (prob["stabil"] >= thr["stabil"]) == y, (prob["kandidat"] >= thr["kandidat"]) == y
only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
out["mcnemar"] = {"hanya_stabil_benar": only_a, "hanya_kandidat_benar": only_b,
                  "p": float(binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0}
out["selisih_biaya"] = paired_bootstrap(y, prob["stabil"], thr["stabil"], prob["kandidat"], thr["kandidat"], groups)
OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
pd.DataFrame({"row_id": test.row_id, "y": y, "stabil": prob["stabil"], "kandidat": prob["kandidat"]}).to_csv(ROOT / "hasil" / "test_prob.csv", index=False)
print(json.dumps(out, indent=1))
