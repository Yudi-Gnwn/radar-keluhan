"""Uji container yang sedang berjalan. Aktif bila RADAR_URL diisi, misalnya http://127.0.0.1:8001"""
import os

import pytest
import requests

URL = os.getenv("RADAR_URL")
pytestmark = pytest.mark.skipif(not URL, reason="RADAR_URL tidak diisi")


def post(text):
    return requests.post(f"{URL}/predict", json={"text": text}, timeout=5)


def test_health():
    assert requests.get(f"{URL}/health", timeout=5).json()["status"] == "ok"


@pytest.mark.parametrize("text,label", [("barang rusak dan tidak bisa dipakai", "keluhan"), ("barang bagus, pengiriman cepat", "bukan_keluhan")])
def test_predict(text, label):
    assert post(text).json()["label"] == label


def test_rejects_blank():
    assert post("   ").status_code == 422
