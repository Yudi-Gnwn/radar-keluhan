from fastapi.testclient import TestClient
from sklearn.datasets import load_breast_cancer

from main import app

client = TestClient(app)


# Tiga uji dari soal

def test_health():
    assert client.get("/health").status_code == 200


def test_predict_valid():
    r = client.post("/predict", json={"values": [0.0] * 30})
    assert r.status_code == 200
    assert 0.0 <= r.json()["probability"] <= 1.0


def test_predict_invalid_length():
    r = client.post("/predict", json={"values": [0.0] * 5})
    assert r.status_code == 422


# Uji tambahan

def test_predict_rejects_text():
    r = client.post("/predict", json={"values": ["a"] * 30})
    assert r.status_code == 422


def test_known_malignant_and_benign():
    X, y = load_breast_cancer(return_X_y=True)
    for i in (0, 19):  # baris 0 ganas (label 0), baris 19 jinak (label 1)
        r = client.post("/predict", json={"values": X[i].tolist()})
        assert r.json()["label"] == y[i]
