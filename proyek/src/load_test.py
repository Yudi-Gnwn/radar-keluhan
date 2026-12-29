"""Uji beban: 10 klien bersamaan, 500 permintaan. Pakai: python src/load_test.py [url]"""
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from data import ROOT

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8001"
texts = pd.read_csv(ROOT / "data" / "dev.csv")["text"].sample(500, random_state=42).tolist()
local = threading.local()


def call(text):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    t0 = time.perf_counter()
    try:
        ok = local.session.post(f"{URL}/predict", json={"text": text}, timeout=10).status_code == 200
    except requests.RequestException:
        ok = False
    return (time.perf_counter() - t0) * 1000, ok


with ThreadPoolExecutor(10) as pool:
    list(pool.map(call, texts[:50]))  # pemanasan
    t0 = time.perf_counter()
    results = list(pool.map(call, texts))
    wall = time.perf_counter() - t0
ms = np.array([r[0] for r in results])
out = {"klien": 10, "permintaan": len(results), "gagal": sum(not r[1] for r in results),
       **{f"p{q}_ms": round(float(np.percentile(ms, q)), 2) for q in (50, 95, 99)}, "permintaan_per_detik": round(len(results) / wall, 1)}
(ROOT / "hasil" / "uji_beban.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
