# Protokol evaluasi Radar Keluhan

Ditulis dan di-commit sebelum model proyek dilatih.

- **Masalah:** menandai ulasan toko online yang bernada keluhan agar CS menanganinya lebih dulu.
- **Kelas positif:** keluhan (`Sentiment = Negative`).
- **Biaya:** FN (keluhan terlewat) = 5, FP (salah alarm) = 1. Ini asumsi kelompok. Rasio 3 dan 10 dipakai sebagai uji kepekaan.
- **Metrik utama:** biaya per 100 ulasan. Pendamping: recall, precision, F1, PR-AUC, ECE.
- **Baseline:** selalu menebak "keluhan", dan aturan kata kunci (`tidak, rusak, kecewa, lama, jelek, salah, kurang, cacat`).
- **Split:** data uji 20% menurut produk. Sisanya (dev) memakai 5 lipatan menurut produk.
- **Tuning:** `C` regresi logistik dari {0,5; 1; 2; 5; 10} dengan CV bersarang, dipilih dari log loss.
- **Threshold:** dipilih dari prediksi out-of-fold data dev, bukan dari data uji.
- **Kandidat:** kosakata dipangkas menjadi 25% fitur dengan |koefisien| terbesar, lalu regresi logistik dilatih ulang.
- **Aturan pemilihan:** kandidat menggantikan versi stabil hanya bila (1) batas atas selang 95% selisih biaya out-of-fold (kandidat - stabil) < 1 per 100 ulasan, dan (2) p95 latency < 200 ms.
- **Data uji:** dibuka satu kali setelah semua di atas dikunci.
- **Bukan fitur:** `Customer Rating`, `Overall Rating`, `Emotion`.

Catatan kejujuran: uji kelayakan awal pernah menjalankan TF-IDF + regresi logistik (C = 5) dengan CV pada seluruh data, termasuk baris yang kini menjadi data uji. Tidak ada pilihan yang diambil dari baris data uji secara khusus, tetapi data uji tidak sepenuhnya "belum pernah tersentuh".
