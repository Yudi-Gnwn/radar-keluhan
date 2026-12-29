"""Kesepakatan tag kesalahan antara tag awal dan 20 tag yang diberikan Yudi secara terpisah."""
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from data import ROOT
from evaluate import wilson

H = ROOT / "hasil"

if __name__ == "__main__":
    d = pd.read_csv(H / "tag_yudi.csv").merge(pd.read_csv(H / "error_tags.csv")[["row_id", "tag", "text"]], on="row_id", suffixes=("_yudi", "_awal"), validate="1:1")
    sama = d.tag_yudi == d.tag_awal
    out = {"n": len(d), "sama": int(sama.sum()), "persen": float(sama.mean()), "selang": wilson(int(sama.sum()), len(d)), "kappa": float(cohen_kappa_score(d.tag_awal, d.tag_yudi)), "berbeda": d.loc[~sama, ["row_id", "tag_awal", "tag_yudi"]].to_dict("records")}
    (H / "kesepakatan_tag.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1)); print(d.loc[~sama, "text"].to_string())
