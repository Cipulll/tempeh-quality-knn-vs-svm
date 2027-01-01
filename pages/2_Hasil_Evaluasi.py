"""Halaman Hasil Evaluasi: metrik, confusion matrix, dan grafik."""

import pandas as pd
import streamlit as st

from config import HASIL_DIR, SKENARIO

st.set_page_config(
    page_title="Hasil Evaluasi — KNN vs SVM",
    page_icon="📊",
    layout="centered",
)
st.title("📊 Hasil Evaluasi KNN vs SVM")
st.markdown(
    "**Bahan Bab IV** — perbandingan kinerja pada tiga skenario "
    "pembagian data latih:uji **70:30, 80:20, dan 90:10**, "
    "dievaluasi dengan confusion matrix, accuracy, precision, "
    "recall, dan F1-score."
)
st.warning(
    "⚠️ Hasil sementara dua kelas (Belum Matang dan Matang). "
    "Kelas Busuk belum dipakai, menunggu keputusan pembimbing, "
    "jadi angka ini bukan hasil akhir tiga kelas."
)


def baca_csv(nama):
    path = HASIL_DIR / nama
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        st.warning(f"hasil/{nama} tidak terbaca; jalankan ulang "
                   "python pipeline.py.")
        return None


ringkasan = baca_csv("ringkasan_dataset.csv")
if ringkasan is not None:
    st.subheader("🗂️ Dataset yang dipakai (sementara, dua kelas)")
    st.dataframe(ringkasan, hide_index=True, width='stretch')
    st.caption("Kelas Busuk belum dipakai, menunggu keputusan pembimbing.")

perbandingan = baca_csv("perbandingan.csv")
if perbandingan is None:
    st.warning("Hasil belum ada. Jalankan dulu: python pipeline.py")
    st.stop()

st.subheader("🏆 Perbandingan metrik utama")
# Sorotan accuracy per skenario, biar gampang dibaca saat demo/sidang.
for nama_skenario in SKENARIO:
    bagian = perbandingan[perbandingan["skenario"] == nama_skenario]
    if bagian.empty:
        continue
    kolom = st.columns(2)
    for wadah, (_, baris) in zip(kolom, bagian.iterrows()):
        with wadah:
            st.metric(
                label=f"{baris['model']} · skenario {nama_skenario}",
                value=f"{baris['accuracy'] * 100:.2f}%",
                help=f"Accuracy — latih {int(baris['jumlah_latih'])}, "
                     f"uji {int(baris['jumlah_uji'])}.")
st.dataframe(perbandingan, hide_index=True, width='stretch')
st.caption(
    "Accuracy, precision, recall, dan F1-macro dihitung dari data uji "
    "tiap skenario. KNN k=5 Euclidean; SVM kernel RBF C=1,0 "
    "gamma=scale; keduanya dengan StandardScaler."
)

grafik = HASIL_DIR / "grafik_perbandingan.png"
if grafik.exists():
    st.image(str(grafik), caption="Accuracy KNN vs SVM per skenario",
             width='stretch')
else:
    st.caption(
        "Grafik perbandingan (PNG) dibuat pipeline di lokal dan tidak "
        "disimpan di repo; tabel di atas adalah acuan angkanya.")

per_kelas = baca_csv("metrik_per_kelas.csv")
if per_kelas is not None:
    st.subheader("🎯 Precision, recall, dan F1-score per kelas")
    st.dataframe(per_kelas, hide_index=True, width='stretch')
    st.caption(
        "Metrik per kelas menunjukkan kelas mana yang paling sering "
        "tertukar — bahan pembahasan Bab IV."
    )

st.subheader("🧩 Confusion matrix")
st.caption(
    "Baris = kelas asli, kolom = kelas tebakan. Angka pada diagonal "
    "adalah tebakan yang benar."
)
skenario = st.selectbox("Skenario", list(SKENARIO))
kolom_cm = st.columns(2)
for wadah, nama_model in zip(kolom_cm, ("KNN", "SVM")):
    with wadah:
        st.markdown(f"**{nama_model} — skenario {skenario}**")
        cm = baca_csv(
            f"confusion_matrix_{nama_model}_{skenario.replace(':', '_')}.csv")
        if cm is not None:
            st.dataframe(cm, hide_index=True, width='stretch')
        gambar = HASIL_DIR / (
            f"confusion_matrix_{nama_model}_{skenario.replace(':', '_')}.png")
        if gambar.exists():
            st.image(str(gambar), width='stretch')
        elif cm is None:
            st.warning(
                f"Confusion matrix {nama_model} skenario {skenario} "
                "belum ada. Jalankan python pipeline.py.")

st.divider()
st.caption(
    "Kembali ke halaman utama untuk demo unggah foto. "
    "Hasil sementara dua kelas — kelas Busuk menunggu keputusan pembimbing."
)
