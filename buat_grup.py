import re
import pandas as pd

fitur = pd.read_csv("fitur/fitur_semua.csv")
idx = pd.read_csv("data_index.csv", dtype={"waktu_foto": str})
df = fitur.merge(idx[["path", "waktu_foto"]], on="path", how="left")
assert len(df) == 1155, "Jumlah baris berubah setelah digabung!"

FORMAT = "%Y%m%d %H%M%S"

# Pemeriksaan: waktu foto yang bentuknya tidak biasa (seharusnya 15 karakter)
ada = df["waktu_foto"].notna()
aneh = df.loc[ada & (df["waktu_foto"].str.len() != 15)]
print("Foto berpola kamera:", ada.sum(), "| waktu bukan 15 karakter:", len(aneh))
if len(aneh):
    print(aneh[["nama_file", "waktu_foto"]].head(10).to_string())
tes = pd.to_datetime(df.loc[ada, "waktu_foto"].str[:15], format=FORMAT, errors="coerce")
print("Waktu yang tetap tidak terbaca:", tes.isna().sum(), "\n")

def buat_grup(df, gap_detik):
    df = df.copy()
    df["grup"] = ""

    # Foto non-kamera: grup = kelas + nama induk (img101-3.jpg -> img101)
    nk = df["waktu_foto"].isna()
    induk = df.loc[nk, "nama_file"].str.extract(r"^(img\d+)", flags=re.I)[0].str.lower()
    df.loc[nk, "grup"] = df.loc[nk, "kelas"] + "_" + induk

    # Foto kamera: urutkan menurut waktu, mulai grup baru kalau jedanya > gap_detik
    k = df[~nk].copy()
    k["waktu"] = pd.to_datetime(k["waktu_foto"].str[:15], format=FORMAT, errors="coerce")
    rusak = k["waktu"].isna()
    # Foto yang waktunya tidak terbaca: jadi grup sendiri-sendiri
    df.loc[k.index[rusak], "grup"] = k.loc[rusak, "kelas"] + "_x_" + k.loc[rusak, "nama_file"]
    k = k[~rusak].sort_values(["kelas", "waktu"])
    baru = (k["kelas"] != k["kelas"].shift()) | (k["waktu"].diff().dt.total_seconds() > gap_detik)
    nomor = baru.cumsum()
    df.loc[k.index, "grup"] = k["kelas"] + "_t" + nomor.astype(str)
    return df

for gap in [60, 300, 1800]:
    g = buat_grup(df, gap)
    ukuran = g["grup"].value_counts()
    kamera = g[g["waktu_foto"].notna()]["grup"].nunique()
    print(f"gap {gap:>5} detik: total grup {g['grup'].nunique()} (kamera {kamera}), "
          f"terbesar {ukuran.max()} foto, rata-rata {ukuran.mean():.1f} foto")

# Simpan dengan gap sementara 300 detik (5 menit)
hasil = buat_grup(df, 300)
hasil.drop(columns=["waktu_foto"]).to_csv("fitur/fitur_grup.csv", index=False)
print("\nGrup per kelas (gap 300 detik):")
print(hasil.groupby("kelas")["grup"].nunique())
print("Disimpan di fitur\\fitur_grup.csv")