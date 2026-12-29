# Praktikum 4: build dua image, bandingkan ukuran, jalankan container, panggil dari luar.
# Jalankan dari folder praktikum; Docker berjalan di Ubuntu (WSL).
$ErrorActionPreference = "Stop"
function Assert-Ok($langkah) { if ($LASTEXITCODE -ne 0) { throw "$langkah gagal" } }

wsl docker build -t layanan-prediksi:besar -f Dockerfile.besar . ; Assert-Ok "Build image besar"
wsl docker build -t layanan-prediksi:1.0 . ; Assert-Ok "Build image slim"
wsl docker images layanan-prediksi | Tee-Object hasil\docker_images.txt

wsl docker run -d --name praktikum4 -p 8001:8000 layanan-prediksi:1.0 ; Assert-Ok "Menjalankan container"
try {
    Start-Sleep -Seconds 8
    wsl docker ps --filter name=praktikum4 | Tee-Object hasil\docker_ps.txt
    ..\.venv\Scripts\python panggil_api.py http://127.0.0.1:8001 | Tee-Object hasil\docker_panggilan.txt
    Assert-Ok "Panggilan /predict"
} finally {
    wsl docker rm -f praktikum4 | Out-Null
}
