import os, time
import cv2
import pandas as pd
from fitur import ekstrak

df = pd.read_csv("data_index.csv")
os.makedirs("fitur", exist_ok=True)

total = len(df)
print(f"Mulai memproses {total} foto. Tunggu sampai selesai ya...", flush=True)

baris, gagal = [], []
mulai = time.time()
for n, (_, r) in enumerate(df.iterrows(), start=1):
    img = cv2.imread(r["path"])
    if img is None:
        gagal.append(r["path"])
        continue
    data = {"kelas": r["kelas"], "nama_file": r["nama_file"], "path": r["path"]}
    data.update(ekstrak(img))
    baris.append(data)
    if n % 10 == 0:
        lama = time.time() - mulai
        sisa = lama / n * (total - n)
        print(f"{n}/{total} selesai | {lama:.0f} detik berjalan | perkiraan sisa {sisa:.0f} detik", flush=True)

hasil = pd.DataFrame(baris)
hasil.to_csv("fitur/fitur_semua.csv", index=False)

print("\nSelesai. Baris tersimpan:", len(hasil), "| gagal dibaca:", len(gagal))
print(hasil["kelas"].value_counts())
print("Ada nilai kosong (NaN):", hasil.isna().sum().sum())
print(hasil.groupby("kelas")[["H_mean", "S_mean", "V_mean", "contrast", "homogeneity"]].mean().round(2))