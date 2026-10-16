import pandas as pd

df = pd.read_csv("fitur/fitur_split.csv")
uji = df[(df["split_70_30"] == "uji") & (df["split_80_20"] == "uji")
         & (df["split_90_10"] == "uji")]
print("Foto yang berstatus uji di ketiga skenario:", len(uji))
print(uji["kelas"].value_counts().to_string())

for kelas in ["Day-0", "Day-1", "Day-2"]:
    d = uji[uji["kelas"] == kelas]
    print(f"\n{kelas}:")
    for p in d.sample(min(2, len(d)), random_state=1)["path"]:
        print("  ", p)