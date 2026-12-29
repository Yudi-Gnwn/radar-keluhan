# UAS Kecerdasan Buatan: Evaluasi dan Deployment Model

| Folder | Isi |
|---|---|
| `praktikum/` | Praktikum 1 sampai 4 (individu, Breast Cancer) |
| `proyek/` | Proyek Akhir Radar Keluhan: kode, model, uji, dan hasil |
| `laporan/` | Dokumen yang dikumpulkan (Word dan PDF) serta slide |
| `docs/` | Rancangan, rencana, panduan demo, dan tanya jawab |

## Menjalankan layanan

Dari folder `proyek`, dengan Docker di dalam WSL:

```powershell
wsl docker build -t radar-keluhan:1.0 .
wsl docker run -d --name radar -p 8001:8000 -v radar-log:/logs radar-keluhan:1.0
```

Halaman uji ada di http://127.0.0.1:8001/docs. Untuk memakai versi stabil, tambahkan `-e MODEL_VERSION=stabil`.

## Mengulang hasil

Memakai Python 3.11, dari folder `proyek`:

```powershell
pip install -r requirements-dev.txt
python src/data.py
python src/train.py
python src/benchmark.py
python src/benchmark_stages.py
python src/analysis.py
python src/monitor.py
python -m pytest
```

Untuk ikut menguji container yang sedang berjalan, jalankan `$env:RADAR_URL='http://127.0.0.1:8001'` sebelum pytest. Waktu rollback diukur dengan `src/rollback_test.py`.

`src/final_test.py` membuka data uji dan menolak berjalan bila `hasil/test_final.json` sudah ada. `src/extra_checks.py` dan `src/report_checks.py` berisi pemeriksaan setelah model dikunci (hasilnya di `hasil/pemeriksaan_tambahan.json` dan `hasil/pemeriksaan_laporan.json`). Angka latency bergantung pada laptop.

## Data

PRDECT-ID, Sutoyo dkk. (2022), https://doi.org/10.17632/574v66hf2v.1, lisensi [CC BY 4.0](http://creativecommons.org/licenses/by/4.0). Perubahan: teks dijadikan huruf kecil, spasi dirapikan, dan duplikat dibuang.
