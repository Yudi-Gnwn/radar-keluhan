"""Panggil /predict dari luar container. Pakai: python panggil_api.py [url]"""
import sys

import requests
from sklearn.datasets import load_breast_cancer

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
data = load_breast_cancer()

print("GET /health ->", requests.get(f"{url}/health", timeout=10).json())
for i in (0, 19):
    r = requests.post(f"{url}/predict", json={"values": data.data[i].tolist()}, timeout=10)
    hasil = r.json()
    print(f"POST /predict baris {i} -> {r.status_code} peluang jinak {hasil['probability']:.4f}, "
          f"label {hasil['label']} (sebenarnya {data.target[i]})")
