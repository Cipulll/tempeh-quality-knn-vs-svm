import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from fitur import ekstrak

st.set_page_config(page_title="Klasifikasi Mutu Tempe", layout="centered")
st.title("Klasifikasi Mutu Visual Tempe")
st.caption("Perbandingan KNN dan SVM berbasis fitur warna HSV dan tekstur GLCM")

KELAS = ["Day-0", "Day-1", "Day-2"]

@st.cache_resource
def muat_model(nama, skenario):
    return joblib.load(f"model/{nama}_{skenario}.joblib")

@st.cache_data
def muat_kestabilan():
    return pd.read_csv("hasil/kestabilan.csv")

st.sidebar.header("Pengaturan")
skenario = st.sidebar.selectbox("Skenario pembagian data (latih:uji)",
                                ["70:30", "80:20", "90:10"])
kelas_asli = st.sidebar.selectbox("Kelas asli foto (opsional)",
                                  ["Tidak diketahui"] + KELAS)

berkas = st.file_uploader("Unggah foto tempe", type=["jpg", "jpeg", "png"])

if berkas is None:
    st.info("Unggah foto tempe untuk memulai.")
else:
    data_byte = np.frombuffer(berkas.getvalue(), np.uint8)
    try:
        bgr = cv2.imdecode(data_byte, cv2.IMREAD_COLOR) if data_byte.size > 0 else None
    except cv2.error:
        bgr = None
    if bgr is None:
        st.error("File tidak bisa dibaca sebagai gambar.")
    else:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        st.image(rgb, caption=f"{berkas.name} ({bgr.shape[1]}x{bgr.shape[0]} piksel)",
                 width=400)

        kode = skenario.replace(":", "_")
        paket = {n: muat_model(n, kode) for n in ["KNN", "SVM"]}
        fitur = paket["KNN"]["fitur"]
        nilai_fitur = pd.DataFrame([ekstrak(bgr)])[fitur]

        tebakan = {n: p["pipeline"].predict(nilai_fitur)[0] for n, p in paket.items()}

        st.subheader(f"Hasil klasifikasi (skenario {skenario})")
        kolom = st.columns(2)
        for k, nama in zip(kolom, ["KNN", "SVM"]):
            with k:
                st.markdown(f"**{nama}**")
                st.success(f"Kelas tebakan: {tebakan[nama]}")
                if kelas_asli != "Tidak diketahui":
                    if tebakan[nama] == kelas_asli:
                        st.caption(f"Sesuai kelas asli ({kelas_asli})")
                    else:
                        st.caption(f"Tidak sesuai kelas asli ({kelas_asli})")

        if tebakan["KNN"] == tebakan["SVM"]:
            st.write("KNN dan SVM menebak kelas yang sama.")
        else:
            st.write("KNN dan SVM menebak kelas yang berbeda.")
        st.caption("Tebakan pada satu foto tidak cukup untuk menilai algoritma mana "
                   "yang lebih baik. Lihat perbandingan kinerja di bawah. "
                   "Label masih berupa nama folder hari fermentasi dari dataset.")

        st.subheader("Nilai fitur")
        st.dataframe(nilai_fitur.round(3).T.rename(columns={0: "nilai"}))

st.divider()
st.subheader(f"Perbandingan kinerja KNN vs SVM (skenario {skenario})")
try:
    t = muat_kestabilan()
    t = t[t["skenario"] == skenario]
    ringkas = (t.groupby("model")["akurasi"].agg(["mean", "std", "min", "max"]) * 100).round(1)
    ringkas.columns = ["rata-rata (%)", "std (poin)", "min (%)", "maks (%)"]
    st.dataframe(ringkas)

    p = t.pivot_table(index="seed", columns="model", values="akurasi")
    d = (p["SVM"] - p["KNN"]) * 100
    st.write(f"Dari {len(p)} pembagian data: KNN lebih tinggi {int((d < 0).sum())} kali, "
             f"SVM lebih tinggi {int((d > 0).sum())} kali, seri {int((d == 0).sum())} kali.")
    if abs(d.mean()) < d.std():
        st.info(f"Selisih rata-rata ({abs(d.mean()):.1f} poin) lebih kecil dari sebarannya "
                f"({d.std():.1f} poin): belum ada algoritma yang jelas lebih baik.")
    else:
        unggul = "SVM" if d.mean() > 0 else "KNN"
        st.success(f"Rata-rata {unggul} lebih tinggi {abs(d.mean()):.1f} poin, "
                   f"melebihi sebaran selisihnya ({d.std():.1f} poin).")
    st.caption("Dihitung dari data uji pada 10 pembagian data berbeda, bukan dari foto di atas. "
               "Parameter belum di-tuning (KNN k = 5; SVM RBF, C = 1,0, gamma = scale).")
except FileNotFoundError:
    st.warning("File hasil/kestabilan.csv tidak ditemukan.")