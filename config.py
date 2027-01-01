"""Konfigurasi bersama sistem klasifikasi mutu visual tempe.

Sesuai proposal skripsi: perbandingan KNN dan SVM berbasis fitur warna
HSV dan tekstur GLCM, skenario pembagian data 70:30, 80:20, dan 90:10.

Kelas busuk belum dipakai (menunggu keputusan pembimbing). Kode sudah
siap: bila folder ``dataset/busuk/`` nanti berisi foto, kelas itu otomatis
ikut tanpa mengubah kode.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Folder dataset dapat diganti lewat argumen --dataset pada pipeline,
# atau variabel lingkungan DATASET_TEMPE. Tidak ada path absolut yang
# dikunci di kode.
DATASET_DIR = BASE_DIR / "dataset"
FITUR_CSV = BASE_DIR / "fitur" / "fitur.csv"
HASIL_DIR = BASE_DIR / "hasil"
MODEL_DIR = BASE_DIR / "model"

# Urutan kelas mengikuti proposal: belum matang, matang, busuk.
KELAS = ["belum_matang", "matang", "busuk"]
LABEL_TAMPIL = {
    "belum_matang": "Belum Matang",
    "matang": "Matang",
    "busuk": "Busuk",
}

UKURAN_CITRA = 256  # resize persegi setelah crop tengah
SEED = 42
SKENARIO = {"70:30": 0.30, "80:20": 0.20, "90:10": 0.10}  # nama: proporsi uji

KOLOM_FITUR = [
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "contrast", "correlation", "energy", "homogeneity",
]
EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
