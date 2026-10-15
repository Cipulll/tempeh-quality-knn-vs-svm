import os, re
import cv2
import pandas as pd
from fitur import ekstrak

folder = "dataset_busuk"
# busuk_001.jpg      -> grup sendiri (satu foto = satu tempe)
# busuk_P01_02.jpg   -> grup P01 (beberapa foto dari potong yang sama)
pola = re.compile(r"^busuk_(?:(P\d+)_)?(\d+)\.(jpg|jpeg|png)$", re.I)

os.makedirs(folder, exist_ok=True)
files = sorted(os.listdir(folder))
if not files:
    print(f"Folder {folder} masih kosong. Taruh foto lalu jalankan lagi.")
    raise SystemExit

baris, salah_nama, gagal = [], [], []
for f in files:
    m = pola.match(f)
    if not m:
        salah_nama.append(f)
        continue
    path = os.path.join(folder, f)
    img = cv2.imread(path)
    if img is None:
        gagal.append(f)
        continue
    if m.group(1):
        grup = "busuk_" + m.group(1).upper()
    else:
        grup = "busuk_" + m.group(2)
    data = {"kelas": "busuk", "nama_file": f, "path": path, "grup": grup}
    data.update(ekstrak(img))
    baris.append(data)

print("Nama tidak sesuai pola:", salah_nama)
print("Gagal dibaca:", gagal)
if not baris:
    raise SystemExit("Belum ada foto yang valid.")

hasil = pd.DataFrame(baris)
per = hasil.groupby("grup").size()
print(f"\nFoto valid: {len(hasil)} | jumlah grup: {len(per)}")
print(f"Foto per grup: min {per.min()}, maks {per.max()}")
if len(per) < 30:
    print("Catatan: jumlah grup masih di bawah 30 (minimum usulan saya).")

# Bandingkan rata-rata fitur dengan Day-0 dan Day-2
ref = pd.read_csv("fitur/fitur_grup.csv")
ref = ref[ref["kelas"].isin(["Day-0", "Day-2"])]
kol = ["H_mean", "S_mean", "V_mean", "contrast", "homogeneity"]
gab = pd.concat([ref[["kelas"] + kol], hasil[["kelas"] + kol]])
print("\nRata-rata fitur per kelas:")
print(gab.groupby("kelas")[kol].mean().round(2))

hasil.to_csv("fitur/fitur_busuk.csv", index=False)
print("\nDisimpan di fitur\\fitur_busuk.csv")