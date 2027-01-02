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

## Menyiapkan dataset

Simpan CSV dari pengajar sebagai `data/raw/crop_recommendation.csv`. Buat foldernya dengan `mkdir -p data/raw` bila belum ada.

Modul 3 dan 4 memeriksa urutan serta huruf besar dan kecil pada nama kolom. Baris pertama CSV harus seperti ini.

```csv
N,P,K,temperature,humidity,ph,rainfall,label
```

Tujuh kolom pertama harus berisi angka berhingga. Kolom `label` memuat nama tanaman dari 22 kelas. Periksa juga sel kosong dan baris duplikat sebelum menjalankan latihan.

## Modul 2a · Melatih model dengan CPU

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/baseline_cpu.py
```

Random Forest belajar dari 80% data. Sisa 20% dipakai untuk menguji prediksi. Dataset dan hasil latihan tetap di komputer.

Untuk mencoba PyTorch di CPU, jalankan langkah tambahan ini.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python scripts/check_torch_cpu.py
```

## Latihan berikutnya

Buka notebook di VS Code dan pilih Python dari `.venv`. Jalankan semua sel dari atas ke bawah. Untuk memakai berkas Python, jalankan dari folder utama proyek.

| Tahap | Masukan | Hasil lokal yang dipakai berikutnya |
| --- | --- | --- |
| [Baseline CPU](scripts/baseline_cpu.py) | CSV asli | `reports/modul_2a_predictions.csv` untuk pembanding di Modul 3 |
| [Modul 3](scripts/modul_3.py) | CSV asli | `data/processed/train.csv`, `data/processed/test.csv`, `reports/baseline_metrics.csv` dan `reports/baseline_predictions.csv` |
| [Modul 4](scripts/modul_4.py) | CSV asli dan hasil Modul 3 | `reports/model_comparison_cv.csv` dan `reports/cv_folds.csv` |

Jika isi atau urutan baris CSV berubah, jalankan ulang dari baseline CPU agar prediksi pembanding dan pembagian data memakai baris yang sama. Git mengabaikan folder `data/` dan `reports/`.

### [Modul 3](notebooks/03_Loading_Data_EDA_Preprocessing.ipynb)

Memeriksa data, membuat grafik, lalu melatih model awal.

`python scripts/modul_3.py`

### [Modul 4](notebooks/04_Model_Development_Comparison_Evaluation.ipynb)

Membandingkan empat model dan memilih satu dari data latihan. Jalankan Modul 3 lebih dulu.

`python scripts/modul_4.py`

### [Modul 5](notebooks/Modul_5_Hyperparameter_Tuning_Optimization.ipynb)

Mencoba beberapa pengaturan model dan membandingkan prediksinya. Jalankan Modul 4 lebih dulu.

`python scripts/modul_5.py`

### [Modul 6](notebooks/Modul_6_Model_Finalization.ipynb)

Jalankan Modul 5 lebih dulu. Latih ulang model dengan semua data, simpan di folder `models/`, lalu buka kembali dan uji prediksinya. Gunakan hanya model dari sumber tepercaya.

`python scripts/modul_6.py`
