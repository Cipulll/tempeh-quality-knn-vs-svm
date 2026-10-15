import os, hashlib
from collections import defaultdict
import pandas as pd

root = r"C:\laragon\www\Dataset-tempe\Soybeans-Tempeh-Image-Dataset-for-Tempeh-Maturity-Detection\Tempeh-Image-Dataset"
xlsx = os.path.join(root, "Image Data Summary (Name, Width, Height, Class).xlsx")
hari_list = ["Day-0", "Day-1", "Day-2"]

# 1. Nama file yang muncul di lebih dari satu folder
lokasi = defaultdict(list)
for hari in hari_list:
    for f in os.listdir(os.path.join(root, hari)):
        lokasi[f].append(hari)

kembar = {f: h for f, h in lokasi.items() if len(h) > 1}
print("Total file di semua folder :", sum(len(v) for v in lokasi.values()))
print("Nama file unik             :", len(lokasi))
print("Nama muncul di >1 folder   :", len(kembar))

# 2. Untuk nama kembar: apakah isi fotonya sama persis?
def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()

sama, beda = 0, 0
for f, hs in kembar.items():
    isi = {md5(os.path.join(root, h, f)) for h in hs}
    if len(isi) == 1:
        sama += 1
    else:
        beda += 1
print("  isi sama persis:", sama, "| isi berbeda:", beda)
print("  contoh:", list(kembar.items())[:5])

# 3. Baris Excel yang tidak ditemukan di folder mana pun
df = pd.read_excel(xlsx)
nama = df.columns[0]
print("\nNama ganda di dalam Excel:", df[nama].duplicated().sum())
tidak_ada = df[~df[nama].astype(str).isin(lokasi.keys())]
print("Baris Excel yang tidak ada di folder:", len(tidak_ada))
print(tidak_ada.iloc[:, [0, 3]].to_string())