import numpy as np
import pandas as pd

df = pd.read_csv("fitur/fitur_grup.csv")

# Foto yang waktunya tidak terbaca (jadi grup sendiri)
x = df[df["grup"].str.contains("_x_")]
print("Foto dengan waktu tidak terbaca:", len(x))
print(x["nama_file"].tolist(), "\n")

def bagi(df, frac_uji, seed):
    rng = np.random.default_rng(seed)
    uji = pd.Series(False, index=df.index)
    for kelas, d in df.groupby("kelas"):
        ukuran = d.groupby("grup").size()
        urutan = rng.permutation(ukuran.index.to_numpy())
        target = frac_uji * len(d)
        terkumpul = 0
        for g in urutan:
            n = ukuran[g]
            # masukkan grup ke data uji bila jumlahnya jadi lebih dekat ke target
            if abs(terkumpul + n - target) < abs(terkumpul - target):
                uji.loc[d.index[d["grup"] == g]] = True
                terkumpul += n
    return uji

skenario = {"70_30": 0.30, "80_20": 0.20, "90_10": 0.10}
for nama, frac in skenario.items():
    kol = "split_" + nama
    df[kol] = np.where(bagi(df, frac, seed=42), "uji", "latih")
    print(f"=== Skenario {nama.replace('_', ':')} ===")
    print(pd.crosstab(df["kelas"], df[kol]))
    print(f"  Persentase data uji: {(df[kol] == 'uji').mean() * 100:.1f}%")
    terbelah = (df.groupby("grup")[kol].nunique() > 1).sum()
    print(f"  Grup yang terbelah antara latih dan uji: {terbelah}\n")

df.to_csv("fitur/fitur_split.csv", index=False)
print("Disimpan di fitur\\fitur_split.csv")