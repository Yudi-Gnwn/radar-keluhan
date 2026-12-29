# Panduan Demo (2 menit)

## Sebelum presentasi

Tutup aplikasi berat, buka PowerShell di folder `proyek`, lalu nyalakan layanan:

```powershell
wsl docker run -d --name radar -p 8001:8000 -v radar-log:/logs radar-keluhan:1.0
```

Buka http://127.0.0.1:8001/docs di browser. Bila muncul pesan nama `radar` sudah dipakai, jalankan `wsl docker rm -f radar` lalu ulangi.

## Urutan demo

1. Cek layanan. Hasilnya `model_version` bernilai `kandidat`.

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
```

2. Kirim keluhan. Hasilnya label `keluhan`.

```powershell
Invoke-RestMethod http://127.0.0.1:8001/predict -Method Post -ContentType "application/json" -Body '{"text":"barang datang rusak, penjual tidak merespon"}'
```

3. Di halaman `/docs`, kirim teks yang hanya berisi spasi. Hasilnya status 422.

4. Tunjukkan kelemahan model. Kalimat ini pujian, tetapi labelnya `keluhan`.

```powershell
Invoke-RestMethod http://127.0.0.1:8001/predict -Method Post -ContentType "application/json" -Body '{"text":"tidak ada yang rusak, tidak mengecewakan"}'
```

5. Rollback ke versi stabil, tunggu sekitar 3 detik, lalu ulangi langkah 1. Hasilnya `stabil`.

```powershell
wsl docker rm -f radar; wsl docker run -d --name radar -p 8001:8000 -v radar-log:/logs -e MODEL_VERSION=stabil radar-keluhan:1.0
```

## Setelah selesai

```powershell
wsl docker rm -f radar
```

Kalau dosen ingin melihat alert drift, jalankan simulasinya dari folder `proyek` (sekitar 8 detik):

```powershell
..\.venv\Scripts\python src/monitor.py
```

Kalau demo gagal, pakai tangkapan layar di slide 7.
