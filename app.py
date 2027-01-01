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
    MAKS_UKURAN_BERKAS,
    MIN_SISI_DISARANKAN,
    MODEL_DIR,
    SKENARIO,
)
from fitur import CitraTidakValid, dekode_citra_bytes, ekstrak_fitur
from model import bagi_data, buat_model, kelas_terurut, xy

st.set_page_config(
    page_title="Klasifikasi Mutu Visual Tempe — KNN vs SVM",
    page_icon="🌱",
    layout="centered",
)

def info_kelas() -> tuple[list, dict]:
    """Kelas yang benar-benar ada di fitur.csv beserta jumlah citranya.

    Membuat tampilan mengikuti data: selama busuk belum ada, aplikasi
    jujur dua kelas; bila fitur.csv kelak berisi tiga kelas, pilihan
    kelas asli dan peringatan ikut berubah tanpa mengubah kode.
    """
    if not FITUR_CSV.exists():
        return [], {}
    try:
        kolom_kelas = pd.read_csv(FITUR_CSV, usecols=["kelas"])["kelas"]
    except Exception:
        return [], {}
    jumlah = kolom_kelas.value_counts().to_dict()
    return kelas_terurut(jumlah), jumlah


KELAS_ADA, JUMLAH_KELAS = info_kelas()
LABEL_ADA = [LABEL_TAMPIL.get(k, k) for k in KELAS_ADA]
IKON_KELAS = {"Belum Matang": "🟡", "Matang": "⚪", "Busuk": "🟤"}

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
if "busuk" not in KELAS_ADA:
    rincian = ", ".join(
        f"{LABEL_TAMPIL.get(k, k)} {JUMLAH_KELAS.get(k, 0)} citra"
        for k in KELAS_ADA) or "belum ada data fitur"
    st.warning(
        f"⚠️ **Status sementara:** baru {len(KELAS_ADA)} kelas "
        f"({rincian}). Kelas Busuk belum dipakai, menunggu keputusan "
        "pembimbing, jadi foto apa pun — termasuk bukan tempe — akan "
        "ditebak salah satu dari kelas yang ada ini."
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
if "busuk" not in KELAS_ADA:
    st.caption(
        "Kelas ketiga pada proposal, Busuk (kusam kecokelatan/bercak "
        "hitam, lembek), belum dipakai — menunggu keputusan pembimbing."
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
            "kelas": kelas_terurut(y_latih.unique()),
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
    # Model tersimpan hanya dipakai bila tidak lebih lama dari
    # fitur.csv; bila fitur diperbarui, model lama bisa tidak lagi
    # cocok dengan tabel hasil evaluasi.
    fitur_mtime = FITUR_CSV.stat().st_mtime if FITUR_CSV.exists() else 0
    if all(path.exists() and path.stat().st_mtime >= fitur_mtime
           for path in paths.values()):
        try:
            paket = {nama: joblib.load(path)
                     for nama, path in paths.items()}
            if all(p.get("fitur") == KOLOM_FITUR
                   and p.get("kelas") == KELAS_ADA
                   for p in paket.values()):
                return paket
        except Exception:
            pass  # berkas model rusak/tidak cocok -> latih ulang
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
kelas_pilihan = ["Tidak diketahui", *LABEL_ADA]
kelas_asli = st.sidebar.selectbox("Kelas asli foto (opsional)",
                                  kelas_pilihan)
st.sidebar.caption(
    "Model dilatih dari fitur HSV+GLCM "
    f"{sum(JUMLAH_KELAS.values())} citra sementara ("
    + " + ".join(f"{JUMLAH_KELAS[k]} {LABEL_TAMPIL.get(k, k)}"
                 for k in KELAS_ADA) + ")."
)
if not KELAS_ADA:
    st.error(
        "fitur/fitur.csv belum ada atau tidak terbaca. Jalankan "
        "python pipeline.py dulu untuk membuat tabel fitur.")
    st.stop()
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
    isi = berkas.getvalue()
    bgr, pesan_error = None, None
    if len(isi) > MAKS_UKURAN_BERKAS:
        pesan_error = (
            f"Berkas terlalu besar ({len(isi) / 1_048_576:.1f} MB). "
            f"Maksimal {MAKS_UKURAN_BERKAS // 1_048_576} MB; "
            "kecilkan dulu fotonya.")
    else:
        try:
            bgr = dekode_citra_bytes(isi)
        except CitraTidakValid as galat:
            pesan_error = str(galat)
    if bgr is None:
        st.error(pesan_error or "Berkas tidak bisa dibaca sebagai gambar.")
    else:
        if min(bgr.shape[:2]) < MIN_SISI_DISARANKAN:
            st.warning(
                f"Gambar sangat kecil ({bgr.shape[1]}×{bgr.shape[0]} "
                "piksel), hasil tebakan di bawah sangat tidak andal. "
                "Unggah foto yang lebih besar dan jelas.")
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
                ikon = IKON_KELAS.get(tebakan[nama], "🌱")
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
            st.caption(
                "Sistem selalu memilih salah satu kelas yang ada dan "
                "tidak dapat menolak foto bukan tempe"
                + ("" if "busuk" in KELAS_ADA else
                   " atau tempe busuk")
                + "; tebakan ini bukan kepastian mutu.")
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
    if tampil.empty:
        st.warning(
            f"hasil/perbandingan.csv tidak memuat skenario {skenario}. "
            "Jalankan ulang python pipeline.py.")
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
