# Panduan Menjalankan Tugas Praktikum (`praktikum/`)

Folder `praktikum/` berisi tugas individu Praktikum 1 sampai 4 menggunakan dataset Breast Cancer dari `scikit-learn`:

- **Praktikum 1 & 2:** Evaluasi model, kebocoran data, dan pemilihan threshold berbasis biaya (`Praktikum1-2.ipynb`).
- **Praktikum 3:** Layanan API prediksi dengan FastAPI (`main.py`), uji otomatis (`test_api.py`), dan pengukuran latency (`benchmark.py`).
- **Praktikum 4:** Pengemasan container dengan Docker (`Dockerfile`, `Dockerfile.besar`, `panggil_api.py`).

Semua perintah di bawah dijalankan dari folder **`praktikum/`**.

---

## 1. Persiapan Environment

Butuh **Python 3.11+** (dan **Docker** untuk Praktikum 4).

Masuk ke folder `praktikum/`, lalu buat dan aktifkan virtual environment:

**macOS / Linux:**
```bash
cd praktikum
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
cd praktikum
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependensi utama API dan paket tambahan untuk notebook, pengujian, serta pemanggilan API:

```bash
pip install -r requirements.txt
pip install pytest httpx requests pandas matplotlib jupyter
```

---

## 2. Praktikum 1 & 2 — Evaluasi Model & Threshold Berbasis Biaya

Buka dan jalankan seluruh sel di `Praktikum1-2.ipynb`:

- **Lewat VS Code / Jupyter:** buka `praktikum/Praktikum1-2.ipynb`, pilih kernel `.venv`, lalu klik **Run All**.
- **Lewat terminal:**
  ```bash
  jupyter notebook Praktikum1-2.ipynb
  ```

---

## 3. Praktikum 3 — Layanan API, Testing, dan Benchmark Latency

### a. Jalankan uji otomatis API
```bash
pytest test_api.py
```

### b. Jalankan server API lokal
```bash
uvicorn main:app --port 8000
```

Buka `http://127.0.0.1:8000/docs` di browser untuk mencoba endpoint `/health` dan `/predict`.

### c. Panggil API dan ukur latency
Buka **terminal baru** (pastikan tetap di folder `praktikum/` dengan `.venv` aktif) sementara server `uvicorn` berjalan:

```bash
python panggil_api.py http://127.0.0.1:8000
python benchmark.py http://127.0.0.1:8000
```

Hasil pengukuran latency model saja vs lewat HTTP akan tersimpan di `hasil/latency.json`. Setelah selesai, hentikan server `uvicorn` dengan `Ctrl+C`.

---

## 4. Praktikum 4 — Docker dan Perbandingan Ukuran Image

> **Catatan Windows (WSL):** Jika Docker berjalan di dalam WSL, tambahkan prefix `wsl` sebelum setiap perintah `docker` (misalnya `wsl docker build ...`), atau jalankan skrip otomatis `.\jalankan_docker.ps1` dari PowerShell.

### a. Build dua image (image penuh vs image slim)
```bash
docker build -t layanan-prediksi:besar -f Dockerfile.besar .
docker build -t layanan-prediksi:1.0 .
```

### b. Bandingkan ukuran kedua image
```bash
docker images layanan-prediksi
```

### c. Jalankan container
```bash
docker run -d --name praktikum4 -p 8001:8000 layanan-prediksi:1.0
```

### d. Uji panggilan API dari luar container
```bash
python panggil_api.py http://127.0.0.1:8001
```

Bisa juga membuka `http://127.0.0.1:8001/docs` di browser.

### e. Hentikan dan hapus container
```bash
docker rm -f praktikum4
```
