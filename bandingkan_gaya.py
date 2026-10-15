import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from fitur import persegi

idx = pd.read_csv("data_index.csv")
busuk = pd.read_csv("fitur/fitur_busuk.csv")

# Ukuran foto busuk dibaca dari file
lebar, tinggi = [], []
for p in busuk["path"]:
    with Image.open(p) as im:
        w, h = im.size
    lebar.append(w)
    tinggi.append(h)
busuk["lebar"], busuk["tinggi"] = lebar, tinggi

gab = pd.concat([
    idx[idx["kelas"].isin(["Day-0", "Day-2"])][["kelas", "path", "lebar", "tinggi"]],
    busuk[["kelas", "path", "lebar", "tinggi"]],
])
gab["sisi_pendek"] = gab[["lebar", "tinggi"]].min(axis=1)
gab["kb"] = gab["path"].map(lambda p: os.path.getsize(p) / 1024)

print("Ukuran foto (sisi pendek, piksel) dan ukuran file (KB):")
print(gab.groupby("kelas").agg(
    jumlah=("path", "size"),
    sisi_pendek_median=("sisi_pendek", "median"),
    sisi_pendek_min=("sisi_pendek", "min"),
    sisi_pendek_maks=("sisi_pendek", "max"),
    kb_median=("kb", "median")).round(0))

# Kolase: yang dilihat model (kotak tengah foto), 6 foto per kelas
rng = np.random.default_rng(0)
baris = []
for kelas in ["busuk", "Day-0", "Day-2"]:
    paths = gab[gab["kelas"] == kelas]["path"].to_numpy()
    pilih = rng.choice(paths, 6, replace=False)
    baris.append(np.hstack([persegi(cv2.imread(p), 200) for p in pilih]))
cv2.imwrite("hasil/gaya_foto.jpg", np.vstack(baris))
print("\nKolase disimpan di hasil\\gaya_foto.jpg")
print("Baris atas: busuk, tengah: Day-0, bawah: Day-2")