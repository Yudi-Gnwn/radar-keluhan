"""Gerbang kualitas: model tidak boleh dirilis bila di bawah ambang."""
import json

import pytest

from data import ROOT


@pytest.mark.parametrize("version", ["stabil", "kandidat"])
def test_minimum_quality(version):
    m = json.loads((ROOT / "models" / version / "meta.json").read_text())["oof_metrics"]
    assert m["f1"] >= 0.90
    assert m["recall"] >= 0.95


def test_candidate_not_worse_than_stable():
    d = json.loads((ROOT / "hasil" / "keputusan.json").read_text())
    assert d["selisih_biaya_kandidat_minus_stabil"][2] < d["margin"]
