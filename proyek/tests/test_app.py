import json

import pytest

from app import create_app


@pytest.mark.parametrize("text", ["", "   ", "a" * 5001])
def test_rejects_invalid(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


@pytest.mark.parametrize("body", [{}, {"text": 5}, {"text": None}])
def test_rejects_wrong_schema(client, body):
    assert client.post("/predict", json=body).status_code == 422


@pytest.mark.parametrize("text", ["😡😡😡", "the item is broken", "barang rusak " * 300])
def test_accepts_unusual(client, text):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1


def test_label_follows_threshold(client):
    b = client.post("/predict", json={"text": "barang rusak"}).json()
    assert b["label"] == ("keluhan" if b["probability"] >= b["threshold"] else "bukan_keluhan")


def test_health_reports_version(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_version"] in ("stabil", "kandidat")


def test_unknown_version_fails_at_startup():
    with pytest.raises(ValueError, match="MODEL_VERSION"):
        create_app(version="salah")


def test_missing_model_file_fails_at_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(version="stabil", root=tmp_path)


def test_log_has_no_review_text(client, log_path):
    client.post("/predict", json={"text": "rahasia123 rusak"})
    line = log_path.read_text(encoding="utf-8")
    assert "rahasia123" not in line
    assert set(json.loads(line)) == {"ts", "model_version", "probability", "label", "n_words", "latency_ms"}
