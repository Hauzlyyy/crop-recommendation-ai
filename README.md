# Crop Recommendation AI

Praktikum Data Science untuk memprediksi jenis tanaman dari N, P, K, suhu, kelembapan, pH dan curah hujan. Hasil hanya berlaku untuk dataset praktikum.

## Modul 1 · Persiapan

Dari folder proyek di Ubuntu 24.04 pada WSL2, jalankan perintah berikut setelah Python, venv, dan Git tersedia.

```bash
python3 -m venv .venv
source .venv/bin/activate
python hello.py
git status
code .
```

Di Windows, gunakan `py -m venv .venv` lalu `.venv\Scripts\python.exe hello.py`. Pilih interpreter .venv untuk notebook di VS Code. Hasil pemeriksaan mengikuti sistem yang benar-benar digunakan.

## Cara menjalankan praktikum

1. Siapkan salinan dataset dari pengajar di `data/raw/crop_recommendation.csv`. Jangan ubah urutan baris atau kolom.
2. Pasang dependensi Modul 2 dengan `python -m pip install -r requirements.txt` di environment aktif, lalu jalankan `python baseline_cpu.py`.
3. Jalankan notebook Modul 3, 4, lalu 5 dengan Run All. Notebook bisa berada di root atau di folder notebooks. Tiap modul menulis hasil ke reports. Modul 5 membaca tabel validasi Modul 4 sebelum tuning.

Gunakan split berstrata 80/20, seed 42. Pemilihan algoritma dan hyperparameter memakai F1 macro pada lima fold data latih. Dataset mentah, laporan PDF, dan environment lokal tidak disertakan.
