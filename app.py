"""Aplikasi Streamlit klasifikasi mutu visual tempe (KNN vs SVM).

Sesuai proposal skripsi: fitur warna HSV + tekstur GLCM, dua algoritma
dibandingkan pada tiga skenario pembagian data 70:30, 80:20, 90:10.

Siap deploy cloud: berkas model/*.joblib tidak disimpan di repo, jadi
bila model belum ada aplikasi melatihnya ulang secara otomatis dari
fitur/fitur.csv (logika yang sama dengan simpan_model.py) lalu
menyimpannya di cache. Kelas busuk belum dipakai, menunggu keputusan
pembimbing; untuk sementara dua kelas: belum matang dan matang.
"""

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import (
    FITUR_CSV,
    HASIL_DIR,
    KOLOM_FITUR,
    LABEL_TAMPIL,
    MODEL_DIR,
    SKENARIO,
)
from fitur import ekstrak_fitur
from model import bagi_data, buat_model, xy

st.set_page_config(
    page_title="Klasifikasi Mutu Visual Tempe — KNN vs SVM",
    page_icon="🌱",
    layout="centered",
)

# ---------- Kepala halaman ----------
st.title("🌱 Klasifikasi Mutu Visual Tempe")
st.markdown(
    "**Perbandingan Kinerja Algoritma K-Nearest Neighbor (KNN) dan "
    "Support Vector Machine (SVM) pada Klasifikasi Mutu Visual Tempe "
    "Berbasis HSV dan GLCM**"
)
st.caption(
    "Sistem pendukung skripsi — Program Studi Informatika, "
    "UIN Prof. K.H. Saifuddin Zuhri Purwokerto"
)
st.warning(
    "⚠️ **Status sementara:** baru dua kelas (Belum Matang dan Matang, "
    "masing-masing 100 citra). Kelas Busuk belum dipakai, menunggu "
    "keputusan pembimbing, jadi foto apa pun akan ditebak salah satu "
    "dari dua kelas ini."
)

with st.expander("ℹ️ Tentang metode & cara pakai", expanded=False):
    st.markdown(
        """
**Alur sistem**

1. Foto tempe diunggah, lalu di-*crop* tengah dan di-*resize* 256×256 piksel.
2. **Fitur warna HSV** — rata-rata dan simpangan baku *Hue, Saturation, Value* (6 fitur).
3. **Fitur tekstur GLCM** — *contrast, correlation, energy, homogeneity* (4 fitur).
4. Sepuluh fitur dinormalisasi (*StandardScaler*), lalu diklasifikasikan dua algoritma:
   - **KNN** — k=5, jarak Euclidean (kelas mayoritas 5 tetangga terdekat).
   - **SVM** — kernel RBF, C=1,0, gamma=scale (hyperplane margin maksimum).
5. Kinerja keduanya dibandingkan pada skenario pembagian data latih:uji
   **70:30, 80:20, dan 90:10** (detail di halaman *Hasil Evaluasi*).

**Cara demo**

1. Pilih skenario pembagian data di panel kiri.
2. (Opsional) pilih kelas asli foto untuk mengecek tebakan.
3. Unggah foto tempe (JPG/PNG) — hasil tebakan KNN vs SVM langsung tampil.
        """
    )

st.markdown("#### Contoh ciri tiap kelas")
kolom_kelas = st.columns(2)
with kolom_kelas[0]:
    st.info(
        "**🟡 Belum Matang**\n\n"
        "Permukaan masih didominasi warna kuning kedelai, miselium "
        "jamur (*Rhizopus*) baru tumbuh sedikit dan belum merata, "
        "tekstur masih rapuh."
    )
with kolom_kelas[1]:
    st.success(
        "**⚪ Matang**\n\n"
        "Permukaan tertutup miselium putih bersih secara merata, "
        "tekstur kompak dan padat, butiran kedelai tertutup rapat."
    )
st.caption(
    "Kelas ketiga pada proposal, Busuk (kusam kecokelatan/bercak hitam, "
    "lembek), belum dipakai — menunggu keputusan pembimbing."
)


def latih_dari_fitur_csv(skenario: str) -> dict:
    """Latih KNN dan SVM dari fitur/fitur.csv untuk satu skenario.

    Memakai pembagian data yang sama dengan pipeline/simpan_model.py:
    data latih skenario tersebut, StandardScaler di dalam Pipeline,
    KNN k=5 Euclidean, SVM RBF C=1,0 gamma=scale.
    """
    df = pd.read_csv(FITUR_CSV)
    latih, _uji = bagi_data(df, SKENARIO[skenario])
    x_latih, y_latih = xy(latih)
    hasil = {}
    for nama_model, model in buat_model().items():
        model.fit(x_latih, y_latih)
        hasil[nama_model] = {
            "pipeline": model,
            "fitur": KOLOM_FITUR,
            "kelas": sorted(y_latih.unique()),
        }
    return hasil


@st.cache_resource(show_spinner="Menyiapkan model KNN dan SVM...")
def muat_model(skenario: str) -> dict:
    """Ambil model skenario; latih ulang otomatis bila belum ada.

    Di lokal, model/*.joblib hasil simpan_model.py dipakai bila ada.
    Di cloud berkas itu tidak ada di repo, jadi model dilatih ulang
    dari fitur/fitur.csv dan disimpan di cache selama aplikasi hidup.
    """
    akhiran = skenario.replace(":", "_")
    paths = {nama: MODEL_DIR / f"{nama}_{akhiran}.joblib"
             for nama in ("KNN", "SVM")}
    if all(path.exists() for path in paths.values()):
        return {nama: joblib.load(path) for nama, path in paths.items()}
    return latih_dari_fitur_csv(skenario)


@st.cache_data
def muat_perbandingan():
    path = HASIL_DIR / "perbandingan.csv"
    return pd.read_csv(path) if path.exists() else None


# ---------- Panel samping ----------
st.sidebar.header("Pengaturan Demo")
skenario = st.sidebar.selectbox(
    "Skenario pembagian data (latih:uji)", list(SKENARIO),
    help="Proporsi data latih dan data uji sesuai proposal Bab III.")
kelas_pilihan = ["Tidak diketahui", "Belum Matang", "Matang"]
kelas_asli = st.sidebar.selectbox("Kelas asli foto (opsional)",
                                  kelas_pilihan)
st.sidebar.caption(
    "Model dilatih dari fitur HSV+GLCM 200 citra sementara "
    "(100 Belum Matang + 100 Matang)."
)
model_semua = muat_model(skenario)

# ---------- Unggah & hasil ----------
st.divider()
st.subheader("📷 Uji Foto Tempe")
berkas = st.file_uploader(
    "Unggah foto tempe", type=["jpg", "jpeg", "png", "bmp", "webp"],
    help="Foto permukaan tempe dari atas, pencahayaan cukup, latar sederhana.")
if berkas is None:
    st.info("Unggah foto tempe untuk memulai klasifikasi. "
            "Hasil tebakan KNN dan SVM akan tampil berdampingan di sini.")
else:
    data = np.frombuffer(berkas.getvalue(), np.uint8)
    try:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except cv2.error:
        bgr = None
    if bgr is None:
        st.error("Berkas tidak bisa dibaca sebagai gambar.")
    else:
        kolom_foto, kolom_hasil = st.columns([1, 1])
        with kolom_foto:
            st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                     caption=f"{berkas.name} "
                             f"({bgr.shape[1]}×{bgr.shape[0]} piksel)",
                     width='stretch')
        nilai = pd.DataFrame([ekstrak_fitur(bgr)])[KOLOM_FITUR]
        tebakan = {}
        for nama, paket in model_semua.items():
            prediksi = paket["pipeline"].predict(nilai)[0]
            tebakan[nama] = LABEL_TAMPIL.get(prediksi, prediksi)
        with kolom_hasil:
            st.markdown(f"**Hasil klasifikasi (skenario {skenario})**")
            for nama in ("KNN", "SVM"):
                ikon = "🟡" if tebakan[nama] == "Belum Matang" else "⚪"
                st.metric(label=f"Tebakan {nama}",
                          value=f"{ikon} {tebakan[nama]}")
                if kelas_asli != "Tidak diketahui":
                    if tebakan[nama] == kelas_asli:
                        st.caption(f"✅ {nama} sesuai kelas asli.")
                    else:
                        st.caption(
                            f"❌ {nama} tidak sesuai kelas asli "
                            f"({kelas_asli}).")
            if tebakan["KNN"] == tebakan["SVM"]:
                st.success("🤝 KNN dan SVM menebak kelas yang sama.")
            else:
                st.warning("⚖️ KNN dan SVM menebak kelas yang berbeda.")
        with st.expander("🔢 Nilai fitur HSV dan GLCM foto ini"):
            st.dataframe(nilai.round(4).T.rename(columns={0: "nilai"}),
                         width='stretch')
            st.caption(
                "6 fitur warna HSV (mean & std H/S/V) + 4 fitur tekstur "
                "GLCM (contrast, correlation, energy, homogeneity) — "
                "inilah masukan kedua algoritma.")

# ---------- Perbandingan kinerja ----------
st.divider()
st.subheader(f"📊 Perbandingan Kinerja KNN vs SVM (skenario {skenario})")
tabel = muat_perbandingan()
if tabel is None:
    st.warning("hasil/perbandingan.csv belum ada. Jalankan python pipeline.py")
else:
    tampil = tabel[tabel["skenario"] == skenario].drop(columns=["skenario"])
    kolom_metrik = st.columns(2)
    for kolom, (_, baris) in zip(kolom_metrik, tampil.iterrows()):
        with kolom:
            st.metric(
                label=f"Accuracy {baris['model']}",
                value=f"{baris['accuracy'] * 100:.2f}%",
                help=f"Data latih {int(baris['jumlah_latih'])}, "
                     f"data uji {int(baris['jumlah_uji'])}.")
            st.caption(
                f"F1-macro {baris['f1_macro']:.4f} · "
                f"Precision {baris['precision_macro']:.4f} · "
                f"Recall {baris['recall_macro']:.4f}")
    st.dataframe(tampil, hide_index=True, width='stretch')
    st.caption(
        "Dihitung dari data uji skenario terpilih (KNN k=5 Euclidean; "
        "SVM kernel RBF C=1,0 gamma=scale; keduanya StandardScaler). "
        "Hasil sementara dua kelas — detail confusion matrix dan metrik "
        "per kelas ada di halaman Hasil Evaluasi.")

st.divider()
st.caption(
    "Klasifikasi mutu visual tempe berbasis HSV + GLCM — KNN vs SVM · "
    "Dataset sementara dua kelas, kelas Busuk menunggu keputusan pembimbing."
)
