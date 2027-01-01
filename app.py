"""Aplikasi Streamlit klasifikasi mutu visual tempe (KNN vs SVM)."""

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import HASIL_DIR, LABEL_TAMPIL, MODEL_DIR, SKENARIO
from fitur import ekstrak_fitur

st.set_page_config(page_title="Klasifikasi Mutu Tempe", layout="centered")
st.title("Klasifikasi Mutu Visual Tempe")
st.caption("Perbandingan KNN dan SVM berbasis fitur warna HSV dan tekstur GLCM")
st.info(
    "Status sementara: sistem dilatih pada dua kelas (Belum Matang dan "
    "Matang, masing-masing 100 citra). Kelas Busuk menunggu keputusan "
    "pembimbing, jadi aplikasi belum bisa mengenali tempe busuk."
)


@st.cache_resource
def muat_model(nama: str, skenario: str):
    path = MODEL_DIR / f"{nama}_{skenario.replace(':', '_')}.joblib"
    return joblib.load(path) if path.exists() else None


@st.cache_data
def muat_perbandingan():
    path = HASIL_DIR / "perbandingan.csv"
    return pd.read_csv(path) if path.exists() else None


skenario = st.sidebar.selectbox("Skenario pembagian data (latih:uji)",
                                list(SKENARIO))
kelas_pilihan = ["Tidak diketahui", "Belum Matang", "Matang"]
kelas_asli = st.sidebar.selectbox("Kelas asli foto (opsional)", kelas_pilihan)

berkas = st.file_uploader("Unggah foto tempe", type=["jpg", "jpeg", "png"])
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
        paket = {n: muat_model(n, skenario) for n in ("KNN", "SVM")}
        if any(p is None for p in paket.values()):
            st.error("Model belum dibuat. Jalankan dulu: python simpan_model.py")
        else:
            nilai = pd.DataFrame([ekstrak_fitur(bgr)])[paket["KNN"]["fitur"]]
            tebakan = {
                n: LABEL_TAMPIL.get(p["pipeline"].predict(nilai)[0],
                                    p["pipeline"].predict(nilai)[0])
                for n, p in paket.items()
            }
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
