# Perbandingan Kinerja KNN dan SVM pada Klasifikasi Mutu Visual Tempe Berbasis HSV dan GLCM

Sistem prototype skripsi Program Studi Informatika, UIN Prof. K.H.
Saifuddin Zuhri Purwokerto. Sistem mengklasifikasikan mutu visual tempe
dari citra digital memakai fitur warna HSV dan fitur tekstur GLCM,
lalu membandingkan kinerja algoritma K-Nearest Neighbor (KNN) dan
Support Vector Machine (SVM), sesuai proposal skripsi.

## Status dataset (penting, dibaca dulu)

Proposal merancang tiga kelas: **belum matang, matang, dan busuk**.
Untuk sementara sistem dijalankan dengan **dua kelas**:

| Kelas | Jumlah citra | Sumber sementara |
|---|---|---|
| Belum matang | 100 | Dataset Riccosan dkk. (2025), folder Day-1 |
| Matang | 100 | Dataset Riccosan dkk. (2025), folder Day-2 |
| Busuk | 0 (belum dipakai) | Menunggu keputusan pembimbing |

Dataset publik tempe busuk yang dapat diunduh tidak ditemukan, sehingga
kelas busuk **tidak dikarang** dan sementara tidak dipakai. Peneliti
akan berkonsultasi dengan pembimbing mengenai sumber data kelas busuk
(misalnya pengambilan foto sendiri). Kode sudah siap menerima kelas
ketiga: cukup isi folder `dataset/busuk/` dengan foto, lalu jalankan
ulang pipeline, tanpa mengubah kode.

Dataset sementara: Riccosan, Soni Yora, Nur Azmi Karim, & Ezrela
Fidelyn Surya Wibisana (2025), "Soybeans tempeh image dataset for
tempeh maturity detection", *Data in Brief*, Universitas Bina
Nusantara. DOI: https://doi.org/10.5281/zenodo.14064868, lisensi
CC BY-NC-ND 4.0. Foto tidak disertakan di repo ini; yang disertakan
adalah tabel fitur hasil ekstraksi (`fitur/fitur.csv`) dan hasil
evaluasi (`hasil/`). Hasil angka saat ini adalah hasil sementara dua
kelas, **bukan hasil akhir penelitian tiga kelas**.

## Metode (sesuai Bab III proposal)

1. **Preprocessing**: crop persegi di tengah citra, resize 256x256.
2. **Ekstraksi fitur** (10 fitur per citra):
   - HSV: rata-rata dan simpangan baku kanal H, S, V (6 fitur).
   - GLCM citra grayscale (jarak 1, arah 0/45/90/135 derajat,
     dirata-ratakan): contrast, correlation, energy, homogeneity
     (4 fitur).
3. **Klasifikasi**: KNN (k = 5, jarak Euclidean) dan SVM (kernel RBF,
   C = 1,0, gamma = scale), keduanya dengan StandardScaler yang
   dihitung hanya dari data latih.
4. **Skenario pengujian**: pembagian latih:uji 70:30, 80:20, 90:10,
   stratifikasi per kelas dan group-aware (foto satu sesi pemotretan
   tidak dipisah antara latih dan uji, berdasarkan stempel waktu nama
   berkas asli pada manifest dataset).
5. **Evaluasi**: confusion matrix, accuracy, precision, recall, dan
   F1-score (macro dan per kelas).

## Cara menjalankan

Prasyarat: Python 3.10+ (diuji pada Python 3.12).

```bash
git clone https://github.com/Cipulll/tempeh-quality-knn-vs-svm.git
cd tempeh-quality-knn-vs-svm
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di http://localhost:8501. Berkas `model/*.joblib`
tidak disimpan di repo; bila belum ada, `app.py` melatih model ulang
secara otomatis dari `fitur/fitur.csv` (logika yang sama dengan
`simpan_model.py`), jadi aplikasi bisa berjalan tanpa foto dataset
dan siap deploy ke Streamlit Community Cloud (main file `app.py`).
`simpan_model.py` tetap bisa dijalankan manual bila ingin berkas
model tersimpan di lokal.

## Menjalankan ulang pipeline dari foto

Siapkan folder dataset dengan subfolder per kelas, misalnya
`dataset/belum_matang/`, `dataset/matang/`, dan kelak
`dataset/busuk/`, lalu:

```bash
python pipeline.py --dataset dataset
```

Pipeline memperbarui `fitur/fitur.csv`, seluruh tabel dan grafik di
`hasil/` (bahan Bab IV), dan model di `model/`. Lokasi dataset juga
bisa diatur lewat variabel lingkungan `DATASET_TEMPE`. Tidak ada path
absolut yang dikunci di kode.

## Struktur repo

```
app.py                       aplikasi Streamlit (klasifikasi)
pages/2_Hasil_Evaluasi.py    halaman metrik dan confusion matrix
config.py                    kelas, skenario, dan lokasi berkas
fitur.py                     preprocessing + ekstraksi HSV dan GLCM
model.py                     definisi KNN/SVM dan pembagian data
pipeline.py                  ekstraksi, pelatihan, evaluasi tiga skenario
simpan_model.py              buat ulang model dari fitur/fitur.csv
fitur/fitur.csv              200 citra x 10 fitur (hasil ekstraksi)
hasil/                       perbandingan, metrik per kelas,
                             confusion matrix, grafik, laporan
dataset/                     foto (tidak disimpan di repo)
model/                       model terlatih (dibuat ulang, tidak di repo)
```

Catatan: repo masih memuat skrip uji coba lama dari tahap eksplorasi
dataset berlabel hari fermentasi (misalnya `buat_indeks.py`,
`ekstraksi_semua.py`, `tuning.py`, `kestabilan.py`, dan berkas lama di
`fitur/` serta `hasil/`). Skrip dan berkas lama itu tidak lagi dipakai
sistem di atas dan jangan dijadikan acuan hasil; acuan resmi adalah
`pipeline.py`, `fitur/fitur.csv`, dan berkas `hasil/` yang disebut di
struktur repo. Penghapusan berkas lama menyusul.

## Keterbatasan yang diketahui

- Baru dua kelas; kelas busuk menunggu keputusan pembimbing, sehingga
  aplikasi belum dapat mengenali tempe busuk dan tetap memberi tebakan
  salah satu dari dua kelas untuk foto apa pun, termasuk bukan tempe.
- Dataset sementara berasal dari dataset publik berlabel hari
  fermentasi (Day-1 dipetakan ke belum matang, Day-2 ke matang),
  sedangkan proposal merancang pengambilan citra langsung dengan
  pencahayaan terkontrol dan latar seragam. Penyesuaian akhir mengikuti
  arahan pembimbing.
- Parameter model memakai nilai baku yang ditetapkan di muka
  (KNN k = 5; SVM RBF C = 1,0 gamma = scale), belum di-tuning.
