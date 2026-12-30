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

Repositori ini memuat **dua tugas terpisah**:

| Folder | Isi | Panduan Menjalankan |
|---|---|---|
| `praktikum/` | Tugas Praktikum 1–4 (tugas individu Akmal, data Breast Cancer) | [docs/run-praktikum.md](docs/run-praktikum.md) |
| `proyek/` | Proyek UAS Radar Keluhan (kode, data, model, uji otomatis, dan hasil) | [docs/run-proyek.md](docs/run-proyek.md) |
| `docs/` | Panduan menjalankan praktikum, proyek, dan [Panduan Demo](docs/Panduan_Demo.md) | — |

## Panduan Menjalankan

Karena `praktikum/` dan `proyek/` memiliki dependensi dan langkah kerja masing-masing, ikuti panduan sesuai bagian yang ingin dijalankan:

- **Menjalankan Tugas Praktikum (`praktikum/`):** lihat [docs/run-praktikum.md](docs/run-praktikum.md)
- **Menjalankan Proyek Radar Keluhan (`proyek/`):** lihat [docs/run-proyek.md](docs/run-proyek.md)
- **Demo Presentasi (2 menit):** lihat [docs/Panduan_Demo.md](docs/Panduan_Demo.md)

### Ringkas: menjalankan layanan Radar Keluhan dengan Docker

Jalankan dari folder `proyek/` (tambahkan prefix `wsl` jika Docker berjalan di WSL Windows):

```bash
docker build -t radar-keluhan:1.0 .
docker run -d --name radar -p 8001:8000 -v radar-log:/logs radar-keluhan:1.0
```

Setelah itu buka http://127.0.0.1:8001/docs untuk mencoba. Bawaannya model `kandidat`; untuk versi `stabil`, tambahkan `-e MODEL_VERSION=stabil`.

## Data

Data ulasan berasal dari [PRDECT-ID](https://doi.org/10.17632/574v66hf2v.1) (Sutoyo dkk., 2022), lisensi [CC BY 4.0](http://creativecommons.org/licenses/by/4.0). Teksnya kami ubah menjadi huruf kecil, spasinya dirapikan, dan ulasan yang sama dibuang.
