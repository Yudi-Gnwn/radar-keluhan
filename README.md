# Radar Keluhan

Tugas UAS Kecerdasan Buatan, Teknik Informatika, Universitas Pelita Bangsa.

Radar Keluhan membaca teks ulasan toko online berbahasa Indonesia, lalu menandai ulasan yang berisi keluhan. Tujuannya membantu CS memilih ulasan mana yang perlu dibaca lebih dulu.

Modelnya memakai TF-IDF dan regresi logistik, dijalankan sebagai API dengan FastAPI, dan dikemas dengan Docker.

## Kelompok

- Muhammad Akmal Hafiz ([@akmal-hafiz](https://github.com/akmal-hafiz))
- Yudi Gunawan

## Hasil

Diuji pada 1.063 ulasan dari produk yang tidak ada di data latih:

| Ukuran | Nilai |
|---|---|
| Keluhan yang tertangkap | 543 dari 552 (98,4%) |
| Salah alarm | 55 ulasan |
| Precision | 0,908 |
| F1 | 0,944 |

Model masih sering salah pada pujian yang memakai kata negatif, misalnya "tidak ada yang rusak". Kalau rating bintang tersedia, aturan "bintang 3 ke bawah" masih lebih baik daripada model ini.

## Isi folder

| Folder | Isi |
|---|---|
| `proyek/` | Kode, data, model, uji otomatis, dan hasil Radar Keluhan |
| `praktikum/` | Praktikum 1 sampai 4 (tugas individu Akmal, data Breast Cancer) |
| `docs/` | Panduan demo |

## Menjalankan layanan

Butuh Docker. Di laptop kami Docker dipasang di WSL, jadi perintahnya diawali `wsl`. Jalankan dari folder `proyek`:

```powershell
wsl docker build -t radar-keluhan:1.0 .
wsl docker run -d --name radar -p 8001:8000 -v radar-log:/logs radar-keluhan:1.0
```

Setelah itu buka http://127.0.0.1:8001/docs untuk mencoba. Ada dua versi model. Bawaannya `kandidat`, dan versi `stabil` bisa dipakai dengan menambahkan `-e MODEL_VERSION=stabil`.

## Melatih ulang dan menguji

Butuh Python 3.11. Jalankan dari folder `proyek`:

```powershell
pip install -r requirements-dev.txt
python src/data.py
python src/train.py
python src/analysis.py
python src/monitor.py
python -m pytest
```

Kecepatan prediksi diukur dengan `src/benchmark.py` dan `src/benchmark_stages.py`. Angkanya bisa berbeda di laptop lain.

Beberapa uji butuh container yang sedang menyala. Supaya ikut dijalankan, isi dulu alamatnya:

```powershell
$env:RADAR_URL='http://127.0.0.1:8001'
```

Data uji hanya dibuka sekali, setelah model dipilih. Karena itu `src/final_test.py` tidak mau berjalan lagi kalau `hasil/test_final.json` sudah ada. Pemeriksaan tambahan setelahnya ada di `src/extra_checks.py`, `src/report_checks.py`, dan `src/tag_agreement.py`.

## Data

Data ulasan berasal dari [PRDECT-ID](https://doi.org/10.17632/574v66hf2v.1) (Sutoyo dkk., 2022), lisensi [CC BY 4.0](http://creativecommons.org/licenses/by/4.0). Teksnya kami ubah menjadi huruf kecil, spasinya dirapikan, dan ulasan yang sama dibuang.
