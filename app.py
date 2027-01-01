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

st.set_page_config(page_title="Klasifikasi Mutu Visual Tempe",
                   layout="centered")
st.title("Klasifikasi Mutu Visual Tempe")
st.caption("Perbandingan KNN dan SVM berbasis fitur HSV dan GLCM")
st.warning(
    "Status sementara: baru dua kelas (Belum Matang dan Matang, "
    "masing-masing 100 citra). Kelas Busuk belum dipakai, menunggu "
    "keputusan pembimbing, jadi foto apa pun akan ditebak salah satu "
    "dari dua kelas ini.")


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


skenario = st.sidebar.selectbox("Skenario pembagian data (latih:uji)",
                                list(SKENARIO))
kelas_pilihan = ["Tidak diketahui", "Belum Matang", "Matang"]
kelas_asli = st.sidebar.selectbox("Kelas asli foto (opsional)",
                                  kelas_pilihan)
model_semua = muat_model(skenario)

berkas = st.file_uploader("Unggah foto tempe",
                          type=["jpg", "jpeg", "png", "bmp", "webp"])
if berkas is None:
    st.write("Unggah foto tempe untuk memulai klasifikasi.")
else:
    data = np.frombuffer(berkas.getvalue(), np.uint8)
    try:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except cv2.error:
        bgr = None
    if bgr is None:
        st.error("Berkas tidak bisa dibaca sebagai gambar.")
    else:
        st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                 caption=f"{berkas.name} ({bgr.shape[1]}x{bgr.shape[0]} piksel)",
                 width=400)
        nilai = pd.DataFrame([ekstrak_fitur(bgr)])[KOLOM_FITUR]
        tebakan = {}
        for nama, paket in model_semua.items():
            prediksi = paket["pipeline"].predict(nilai)[0]
            tebakan[nama] = LABEL_TAMPIL.get(prediksi, prediksi)
        st.subheader(f"Hasil klasifikasi (skenario {skenario})")
        for kolom, nama in zip(st.columns(2), ("KNN", "SVM")):
            with kolom:
                st.markdown(f"**{nama}**")
                st.success(f"Kelas tebakan: {tebakan[nama]}")
                if kelas_asli != "Tidak diketahui":
                    st.caption(
                        "Sesuai kelas asli." if tebakan[nama] == kelas_asli
                        else f"Tidak sesuai kelas asli ({kelas_asli}).")
        st.write("KNN dan SVM menebak kelas yang sama."
                 if tebakan["KNN"] == tebakan["SVM"]
                 else "KNN dan SVM menebak kelas yang berbeda.")
        st.subheader("Nilai fitur HSV dan GLCM")
        st.dataframe(nilai.round(4).T.rename(columns={0: "nilai"}))

st.divider()
st.subheader(f"Perbandingan kinerja KNN vs SVM (skenario {skenario})")
tabel = muat_perbandingan()
if tabel is None:
    st.warning("hasil/perbandingan.csv belum ada. Jalankan python pipeline.py")
else:
    tampil = tabel[tabel["skenario"] == skenario].drop(columns=["skenario"])
    st.dataframe(tampil, hide_index=True)
    st.caption(
        "Dihitung dari data uji skenario terpilih (KNN k=5 Euclidean; "
        "SVM kernel RBF C=1,0 gamma=scale; keduanya StandardScaler). "
        "Detail confusion matrix dan metrik per kelas ada di halaman "
        "Hasil Evaluasi.")
