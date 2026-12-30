# Panduan Menjalankan Proyek Radar Keluhan (`proyek/`)

Folder `proyek/` berisi proyek utama UAS **Radar Keluhan**: pipeline pengolahan data PRDECT-ID, pelatihan model TF-IDF + Regresi Logistik (`stabil` dan `kandidat`), analisis kesalahan, simulasi drift, layanan API FastAPI, pengujian otomatis, dan pengemasan Docker.

Semua perintah di bawah dijalankan dari folder **`proyek/`**.

---

## 1. Persiapan Environment

Butuh **Python 3.11+** (dan **Docker** untuk menjalankan layanan di container).

Masuk ke folder `proyek/`, lalu buat dan aktifkan virtual environment:

**macOS / Linux:**
```bash
cd proyek
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
cd proyek
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install semua dependensi pengembangan dan pengujian:

```bash
pip install -r requirements-dev.txt
```

---

## 2. Melatih Ulang Model, Analisis, dan Monitoring

Jalankan skrip secara berurutan dari folder `proyek/`:

```bash
python src/data.py
python src/train.py
python src/benchmark.py
python src/analysis.py
python src/monitor.py
```

Ringkasan tiap tahap:
1. `src/data.py` — membersihkan data mentah dan membagi `data/dev.csv` serta `data/test.csv` per produk.
2. `src/train.py` — melatih model `stabil` (fitur penuh) dan `kandidat` (pruning 25%), menyimpan model ke `models/`, dan menyimpan hasil CV/OOF ke `hasil/`.
3. `src/benchmark.py` — mengukur latency kedua versi model (`hasil/latency.json`) dan menetapkan `model_utama` di `hasil/keputusan.json`.
4. `src/analysis.py` — menghitung analisis slice, tag kesalahan, dan membuat grafik laporan (`hasil/g_*.png`).
5. `src/monitor.py` — menyimulasikan skenario drift dan menyimpan ambang ke `hasil/ambang_drift.json` serta `hasil/drift.csv`.

*(Opsional)* Ukur latency per tahap (TF-IDF vs klasifikasi):
```bash
python src/benchmark_stages.py
```

---

## 3. Menjalankan Layanan API

Ada dua cara menjalankan layanan Radar Keluhan.

### Cara A — Lokal tanpa Docker
```bash
uvicorn app:create_app --factory --app-dir src --port 8000
```

Buka `http://127.0.0.1:8000/docs` di browser. Secara default model yang dimuat adalah `kandidat`. Untuk memakai versi `stabil`:

**macOS / Linux:**
```bash
MODEL_VERSION=stabil uvicorn app:create_app --factory --app-dir src --port 8000
```

**Windows (PowerShell):**
```powershell
$env:MODEL_VERSION='stabil'
uvicorn app:create_app --factory --app-dir src --port 8000
```

### Cara B — Menggunakan Docker

> **Catatan Windows (WSL):** Jika Docker dipasang di WSL, tambahkan prefix `wsl` sebelum setiap perintah `docker` (misalnya `wsl docker build ...`).

Build image dan jalankan container di port `8001`:

```bash
docker build -t radar-keluhan:1.0 .
docker run -d --name radar -p 8001:8000 -v radar-log:/logs radar-keluhan:1.0
```

Buka `http://127.0.0.1:8001/docs` di browser.

Untuk mengganti ke versi `stabil` (rollback):
```bash
docker rm -f radar
docker run -d --name radar -p 8001:8000 -v radar-log:/logs -e MODEL_VERSION=stabil radar-keluhan:1.0
```

Untuk menghentikan dan menghapus container:
```bash
docker rm -f radar
```

---

## 4. Menjalankan Pengujian Otomatis dan Uji Beban

### a. Uji otomatis lokal (tanpa container)
```bash
python -m pytest
```

### b. Uji otomatis termasuk endpoint container yang sedang menyala
Pastikan container (atau server API) berjalan di `http://127.0.0.1:8001`, lalu isi variabel lingkungan `RADAR_URL`:

**macOS / Linux:**
```bash
RADAR_URL=http://127.0.0.1:8001 python -m pytest
```

**Windows (PowerShell):**
```powershell
$env:RADAR_URL='http://127.0.0.1:8001'
python -m pytest
```

### c. Uji beban (opsional, butuh layanan aktif)
```bash
python src/load_test.py http://127.0.0.1:8001
```

---

## 5. Evaluasi Data Uji dan Pemeriksaan Tambahan (Opsional)

Sesuai [PROTOKOL.md](../proyek/PROTOKOL.md), data uji hanya dibuka sekali setelah model dikunci. Karena itu `src/final_test.py` akan menolak berjalan ulang jika `hasil/test_final.json` sudah ada.

```bash
python src/final_test.py
```

Pemeriksaan tambahan untuk laporan (tidak mengubah model):

```bash
python src/extra_checks.py
python src/report_checks.py
python src/tag_agreement.py
```

Untuk skrip demo presentasi 2 menit, lihat [Panduan Demo](Panduan_Demo.md).
