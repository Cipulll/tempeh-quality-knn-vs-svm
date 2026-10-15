import os, re
import pandas as pd
from PIL import Image

root = r"C:\laragon\www\Dataset-tempe\Soybeans-Tempeh-Image-Dataset-for-Tempeh-Maturity-Detection\Tempeh-Image-Dataset"
hari_list = ["Day-0", "Day-1", "Day-2"]

baris = []
for hari in hari_list:
    folder = os.path.join(root, hari)
    for f in sorted(os.listdir(folder)):
        path = os.path.join(folder, f)
        with Image.open(path) as im:
            w, h = im.size
        m = re.match(r"IMG(\d{8})(\d{6})", f)
        waktu = f"{m.group(1)} {m.group(2)}" if m else ""
        baris.append({"kelas": hari, "nama_file": f, "path": path,
                      "lebar": w, "tinggi": h, "waktu_foto": waktu})

df = pd.DataFrame(baris)
df["nama_kembar"] = df.duplicated("nama_file", keep=False)
df.to_csv("data_index.csv", index=False)

print("Total baris:", len(df))
print(df["kelas"].value_counts())
print("Foto bernama kembar:", df["nama_kembar"].sum())
print("Nama di luar pola IMG+tanggal+jam:", (df["waktu_foto"] == "").sum())
print(df[df["waktu_foto"] == ""]["nama_file"].head(20).to_string())