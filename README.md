# Klasifikasi Mutu Visual Tempe: KNN vs SVM

Sistem klasifikasi citra tempe berbasis fitur warna HSV dan tekstur GLCM,
yang membandingkan algoritma KNN dan SVM. Antarmukanya berupa aplikasi web
Streamlit.

## Status

Ini **versi sementara**. Sistem dibangun dan diuji memakai dataset
sementara dari GitHub (Ricco48/Soybeans-Tempeh-Image-Dataset-for-Tempeh-Maturity-Detection)
yang berlabel hari fermentasi (Day-0, Day-1, Day-2), bukan kategori
belum matang / matang / busuk. Angka hasil di repo ini hanya menunjukkan
bahwa sistem berjalan dari ujung ke ujung, **bukan hasil akhir penelitian**.
Dataset sendiri dengan tiga kategori sesungguhnya akan menyusul.

## Isi sistem

- 10 fitur per foto: rata-rata dan simpangan baku kanal H, S, V (6 fitur),
  serta contrast, correlation, energy, homogeneity dari GLCM (4 fitur).
- Foto dipotong kotak di tengah lalu diperkecil ke 256 x 256 sebelum
  fiturnya dihitung (`fitur.py`).
- Model: KNN (k = 5, jarak Euclidean) dan SVM (kernel RBF, C = 1,0,
  gamma = scale), keduanya dengan normalisasi StandardScaler.
- Tiga skenario pembagian data latih:uji (70:30, 80:20, 90:10). Foto yang
  diduga berasal dari sampel yang sama dikelompokkan dan tidak dipisah
  antara data latih dan data uji.
- Aplikasi: halaman klasifikasi (tebakan KNN dan SVM berdampingan) dan
  halaman Hasil Evaluasi (tabel metrik, confusion matrix, grafik).

## Cara menjalankan (Windows)

Prasyarat: Python 3.13 dan Git.

```
git clone https://github.com/Cipulll/tempeh-quality-knn-vs-svm.git
cd tempeh-quality-knn-vs-svm
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python simpan_model.py
streamlit run app.py
```

Penjelasan:

- Model (`model/*.joblib`) tidak disimpan di repo. `simpan_model.py`
  membuatnya kembali dari `fitur/fitur_split.csv`.
- Foto tidak disertakan di repo, tetapi aplikasi tidak membutuhkannya
  untuk berjalan. Fitur yang sudah dihitung ada di folder `fitur`.
- Aplikasi terbuka di http://localhost:8501.

## Alur dari foto sampai model (opsional, butuh dataset)

Butuh foto dataset di komputer. Ubah baris `root` di `buat_indeks.py`
ke lokasi dataset, lalu jalankan berurutan:

1. `buat_indeks.py` menghasilkan `data_index.csv`
2. `ekstraksi_semua.py` menghasilkan `fitur/fitur_semua.csv`
3. `buat_grup.py` menghasilkan `fitur/fitur_grup.csv`
4. `bagi_data.py` menghasilkan `fitur/fitur_split.csv`
5. `knn.py`, `svm.py`, `evaluasi.py`, `tuning.py`, `kestabilan.py`,
   dan `uji_fitur.py` menghasilkan file di folder `hasil`
6. `simpan_model.py` menghasilkan `model/*.joblib`

Skrip lain (`count_dataset.py`, `lihat_dataset.py`, `baca_excel.py`,
`cek_duplikat.py`, `cek_kelompok.py`, `lihat_preprocessing.py`,
`ekstraksi_contoh.py`, `bandingkan_gaya.py`, `tambah_busuk.py`,
`pilih_foto_uji.py`, `check_setup.py`) adalah skrip pemeriksaan dan uji coba.

## Struktur folder

```
app.py            aplikasi Streamlit (halaman klasifikasi)
pages/            halaman Hasil Evaluasi
fitur.py          fungsi ekstraksi fitur HSV dan GLCM
fitur/            fitur yang sudah dihitung (CSV)
hasil/            tabel, grafik, dan confusion matrix
model/            dibuat oleh simpan_model.py (tidak ada di repo)
```

## Dataset

Sumber: https://github.com/Ricco48/Soybeans-Tempeh-Image-Dataset-for-Tempeh-Maturity-Detection
Lisensi dan cara pelabelannya belum dipastikan, sehingga foto tidak
disertakan di repo ini.

## Keterbatasan yang diketahui

- Label masih hari fermentasi, kelas busuk belum ada, dan isi Day-1
  tampak campuran.
- Resolusi foto berbeda antar kelas. Pengaruhnya terhadap fitur tekstur
  belum diperiksa.
- Pengelompokan foto bersaudara memakai asumsi (nama file dan selisih
  waktu pemotretan), jadi tidak ada jaminan penuh bahwa tidak ada foto
  mirip yang terpisah antara data latih dan data uji.
- Aplikasi tidak bisa menolak foto yang bukan tempe, dan tetap memberi
  tebakan.
- Parameter model yang disimpan belum di-tuning. Tuning sudah dicoba
  (`tuning.py`) tetapi tidak konsisten memperbaiki hasil.
