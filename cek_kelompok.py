import re
import cv2
import numpy as np
import pandas as pd

df = pd.read_csv("data_index.csv")
lain = df[df["waktu_foto"].fillna("") == ""].copy()

print("Foto non-IMG per kelas:")
print(lain["kelas"].value_counts())

print("\nUkuran foto non-IMG yang paling sering (lebar, tinggi):")
print(lain.groupby(["lebar", "tinggi"]).size().sort_values(ascending=False).head(5))

# Nama induk: img101-3.jpg -> img101
lain["induk"] = lain["nama_file"].str.extract(r"^(img\d+)", flags=re.I)[0].str.lower()
jml = lain["induk"].value_counts()
print("\nNama yang tidak cocok pola img<angka>:", lain["induk"].isna().sum())
print("Jumlah kelompok induk:", lain["induk"].nunique())
print("Rata-rata foto per kelompok:", round(jml.mean(), 1), "| terbanyak:", jml.max())

# Tampilkan satu kelompok: img101
contoh = lain[lain["induk"] == "img101"].sort_values("nama_file")
print("\nKelompok img101:")
print(contoh[["kelas", "nama_file", "lebar", "tinggi"]].to_string())

thumbs = [cv2.resize(cv2.imread(p), (200, 200)) for p in contoh["path"].head(12)]
while len(thumbs) % 4:
    thumbs.append(np.zeros((200, 200, 3), np.uint8))
baris = [np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]
cv2.imwrite("hasil/kelompok_img101.jpg", np.vstack(baris))
print("\nKolase disimpan di hasil\\kelompok_img101.jpg")