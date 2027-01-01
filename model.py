"""Definisi model KNN dan SVM serta pembagian data group-aware."""

import re

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import KELAS, KOLOM_FITUR, SEED


def buat_model() -> dict:
    """KNN (k=5, Euclidean) dan SVM (RBF, C=1,0, gamma=scale).

    Keduanya memakai StandardScaler karena skala fitur HSV dan GLCM
    sangat berbeda; scaler dipasang di dalam Pipeline agar hanya
    dihitung dari data latih (tidak bocor dari data uji).
    """
    return {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale")),
        ]),
    }


def grup_dari_nama(nama_asli: str, kelas: str) -> str:
    """Kelompok foto yang diduga satu sesi pemotretan.

    Bila nama asli memuat stempel waktu (mis. IMG20240620111318.jpg),
    grupnya adalah kelas + tanggal + jam + puluhan menit pemotretan
    (jendela 10 menit), sehingga foto-foto berurutan dari sesi yang
    sama tidak terpisah antara latih dan uji. Bila tidak ada stempel
    waktu, setiap foto menjadi grupnya sendiri.
    """
    cocok = re.search(r"(20\d{2})(\d{2})(\d{2})(\d{2})(\d)\d{3}", nama_asli or "")
    if cocok:
        return f"{kelas}_{''.join(cocok.groups())}"
    return f"{kelas}_{nama_asli}"


def bagi_data(df: pd.DataFrame, proporsi_uji: float, seed: int = SEED):
    """Split stratifikasi per kelas yang menghormati grup foto.

    Mengembalikan (df_latih, df_uji). Bila grup terlalu sedikit untuk
    split group-aware, jatuh ke split stratifikasi biasa per foto.
    """
    if df["grup"].nunique() < 10:
        from sklearn.model_selection import train_test_split

        latih, uji = train_test_split(
            df, test_size=proporsi_uji, random_state=seed,
            stratify=df["kelas"],
        )
        return latih, uji
    # Grup bersifat per kelas (awalan nama grup adalah kelasnya), jadi
    # grup diacak di dalam tiap kelas lalu diambil sampai proporsi uji
    # kelas itu tercapai. Hasilnya stratifikasi sekaligus group-aware.
    rng = np.random.default_rng(seed)
    indeks_uji = []
    for _kelas, sub in df.groupby("kelas"):
        ukuran = sub.groupby("grup").size()
        grup_unik = list(ukuran.index)
        rng.shuffle(grup_unik)
        target = round(len(sub) * proporsi_uji)
        terpilih, jumlah = [], 0
        # Ambil grup acak selama tidak melewati target terlalu jauh,
        # agar rasio skenario tetap dekat dengan yang dirancang.
        for grup in grup_unik:
            if jumlah >= target:
                break
            if jumlah + ukuran[grup] <= target + 2:
                terpilih.extend(sub.index[sub["grup"] == grup])
                jumlah += int(ukuran[grup])
        indeks_uji.extend(terpilih)
    uji = df.loc[indeks_uji]
    latih = df.drop(index=indeks_uji)
    return latih, uji


def xy(df: pd.DataFrame):
    return df[KOLOM_FITUR], df["kelas"]


def kelas_terurut(kelas_ada) -> list:
    """Kelas yang ada, diurutkan mengikuti urutan proposal (config.KELAS).

    Dipakai pipeline, simpan_model, dan aplikasi agar metadata kelas
    pada model konsisten (bukan urutan alfabet).
    """
    ada = set(kelas_ada)
    return [k for k in KELAS if k in ada] + sorted(ada - set(KELAS))
