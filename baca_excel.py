import os
import pandas as pd

root = r"C:\laragon\www\Dataset-tempe\Soybeans-Tempeh-Image-Dataset-for-Tempeh-Maturity-Detection\Tempeh-Image-Dataset"
xlsx = os.path.join(root, "Image Data Summary (Name, Width, Height, Class).xlsx")

df = pd.read_excel(xlsx)
print("Kolom:", list(df.columns))
print("Jumlah baris:", len(df))
print(df.head())

kolom_nama = [c for c in df.columns if "name" in str(c).lower()][0]
kolom_kelas = [c for c in df.columns if "class" in str(c).lower()][0]

print("\nIsi kolom kelas:")
print(df[kolom_kelas].value_counts())

# Cocokkan nama file di Excel dengan folder Day-0/1/2
peta = {}
for hari in ["Day-0", "Day-1", "Day-2"]:
    for f in os.listdir(os.path.join(root, hari)):
        peta[f] = hari
        peta[os.path.splitext(f)[0]] = hari

df["folder"] = df[kolom_nama].astype(str).map(peta)
print("\nBaris yang cocok dengan folder:", df["folder"].notna().sum(), "dari", len(df))
print(pd.crosstab(df[kolom_kelas], df["folder"]))