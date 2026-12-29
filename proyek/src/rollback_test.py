"""Ukur waktu ganti versi: hapus container, jalankan versi lain, tunggu /health menjawab."""
import json
import statistics
import subprocess
import time

import requests

from data import ROOT

RUN = "wsl docker run -d --name radar -p 8001:8000 -v radar-log:/logs -e MODEL_VERSION={} radar-keluhan:1.0"


def switch(version):
    start = time.perf_counter()
    subprocess.run("wsl docker rm -f radar", capture_output=True)
    subprocess.run(RUN.format(version), capture_output=True, check=True)
    while time.perf_counter() - start < 30:
        try:
            if requests.get("http://127.0.0.1:8001/health", timeout=1).json()["model_version"] == version:
                return round(time.perf_counter() - start, 2)
        except requests.RequestException:
            time.sleep(0.05)
    raise TimeoutError(version)


times = [switch(v) for v in ("kandidat", "stabil") * 3]
out = {"detik_ganti_versi": times, "median": statistics.median(times)}
(ROOT / "hasil" / "rollback.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(out)
