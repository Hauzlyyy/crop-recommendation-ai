# Crop Recommendation AI

Latihan memprediksi jenis tanaman dari kandungan N, P, K, suhu, kelembapan, pH, dan curah hujan.

## Modul 1 · Menyiapkan proyek

Di PowerShell, cek Ubuntu dan pastikan kolom VERSION menunjukkan 2.

```powershell
wsl --list --verbose
wsl -d Ubuntu
```

Di Ubuntu, buka folder proyek. Jalankan perintah berikut untuk menyiapkan Python khusus proyek ini.

```bash
sudo apt update
sudo apt install -y python3 python3-venv git curl
python3 -m venv .venv
source .venv/bin/activate
python hello.py
git status
code .
```

Di VS Code, pilih Python dari `.venv/bin/python`. Saat membuka terminal baru, jalankan lagi `source .venv/bin/activate`.

Untuk memeriksa Windows dan Ubuntu, jalankan `.\scripts\cek_windows.ps1` di PowerShell dan `bash scripts/cek_lingkungan.sh` di Ubuntu.

