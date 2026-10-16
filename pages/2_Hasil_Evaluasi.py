import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hasil Evaluasi", layout="centered")
st.title("Hasil Evaluasi KNN dan SVM")
st.caption("Metrik pada data uji untuk tiga skenario pembagian data.")

st.warning("Hasil di halaman ini berasal dari dataset sementara (label hari fermentasi "
           "Day-0, Day-1, Day-2). Fungsinya menunjukkan bahwa sistem berjalan, "
           "bukan hasil akhir penelitian.")

try:
    t = pd.read_csv("hasil/perbandingan.csv")
except FileNotFoundError:
    st.error("File hasil/perbandingan.csv tidak ditemukan. Jalankan evaluasi.py dulu.")
    st.stop()

# 1. Tabel metrik
st.subheader("Metrik per skenario dan algoritma")
tabel = pd.DataFrame({
    "Skenario": t["skenario"],
    "Algoritma": t["model"],
    "Data uji": t["jumlah_uji"],
    "Foto benar": t["benar"],
    "Akurasi (%)": (t["akurasi"] * 100).round(1),
    "Precision (%)": (t["precision_macro"] * 100).round(1),
    "Recall (%)": (t["recall_macro"] * 100).round(1),
    "F1-score (%)": (t["f1_macro"] * 100).round(1),
})
st.dataframe(tabel, hide_index=True)
st.caption("Precision, recall, dan F1 adalah rata-rata sederhana antar kelas (macro). "
           "Semua angka berasal dari satu pembagian data (seed 42). "
           "Sebaran dari 10 pembagian data ada di halaman utama.")

# 2. Confusion matrix
st.subheader("Confusion matrix")
skenario = st.selectbox("Skenario (latih:uji)", ["70:30", "80:20", "90:10"])
kode = skenario.replace(":", "_")
kolom = st.columns(2)
for k, nama in zip(kolom, ["KNN", "SVM"]):
    with k:
        path = f"hasil/cm_{nama}_{kode}.png"
        if os.path.exists(path):
            st.image(path)
        else:
            st.warning(f"{path} tidak ditemukan.")
st.caption("Baris adalah kelas asli, kolom adalah kelas tebakan.")

# 3. Grafik perbandingan
st.subheader("Grafik perbandingan")
if os.path.exists("hasil/perbandingan.png"):
    st.image("hasil/perbandingan.png", width=600)
else:
    st.warning("hasil/perbandingan.png tidak ditemukan.")