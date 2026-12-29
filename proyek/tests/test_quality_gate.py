"""Gerbang kualitas: model tidak boleh dirilis bila di bawah ambang."""
import json

import pandas as pd
import pytest

from data import ROOT
from evaluate import metrics


@pytest.mark.parametrize("version", ["stabil", "kandidat"])
def test_minimum_quality(version):
    m = json.loads((ROOT / "models" / version / "meta.json").read_text())["oof_metrics"]
    assert m["f1"] >= 0.90
    assert m["recall"] >= 0.95


def test_candidate_not_worse_than_stable():
    d = json.loads((ROOT / "hasil" / "keputusan.json").read_text())
    assert d["selisih_biaya_kandidat_minus_stabil"][2] < d["margin"]


def test_model_file_still_works(predictor):
    """Memuat berkas model dan menilai data dev. Ini data latih, jadi hanya mendeteksi berkas yang rusak atau tertukar."""
    dev = pd.read_csv(ROOT / "data" / "dev.csv")
    m = metrics(dev["y"], predictor.model.predict_proba(dev["text"])[:, 1], predictor.threshold)
    assert m["f1"] >= 0.95 and m["recall"] >= 0.97
