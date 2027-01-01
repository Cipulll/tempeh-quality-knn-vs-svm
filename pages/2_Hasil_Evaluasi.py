"""Halaman Hasil Evaluasi: metrik, confusion matrix, dan grafik."""

import pandas as pd
import streamlit as st

from config import HASIL_DIR, SKENARIO

st.set_page_config(page_title="Hasil Evaluasi", layout="centered")
st.title("Hasil Evaluasi KNN vs SVM")
st.caption("Bahan Bab IV: tiga skenario pembagian data 70:30, 80:20, 90:10")


def baca_csv(nama):
    path = HASIL_DIR / nama
    return pd.read_csv(path) if path.exists() else None


ringkasan = baca_csv("ringkasan_dataset.csv")
if ringkasan is not None:
    st.subheader("Dataset yang dipakai (sementara, dua kelas)")
    st.dataframe(ringkasan, hide_index=True)
    st.caption("Kelas Busuk belum dipakai, menunggu keputusan pembimbing.")

perbandingan = baca_csv("perbandingan.csv")
if perbandingan is None:
    st.warning("Hasil belum ada. Jalankan dulu: python pipeline.py")
    st.stop()

st.subheader("Perbandingan metrik utama")
st.dataframe(perbandingan, hide_index=True)

grafik = HASIL_DIR / "grafik_perbandingan.png"
if grafik.exists():
    st.image(str(grafik), caption="Accuracy KNN vs SVM per skenario")

per_kelas = baca_csv("metrik_per_kelas.csv")
if per_kelas is not None:
    st.subheader("Precision, recall, dan F1-score per kelas")
    st.dataframe(per_kelas, hide_index=True)

st.subheader("Confusion matrix")
skenario = st.selectbox("Skenario", list(SKENARIO))
for nama_model in ("KNN", "SVM"):
    st.markdown(f"**{nama_model} — skenario {skenario}**")
    cm = baca_csv(
        f"confusion_matrix_{nama_model}_{skenario.replace(':', '_')}.csv")
    if cm is not None:
        st.dataframe(cm, hide_index=True)
    gambar = HASIL_DIR / (
        f"confusion_matrix_{nama_model}_{skenario.replace(':', '_')}.png")
    if gambar.exists():
        st.image(str(gambar), width=420)
