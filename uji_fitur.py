import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

df = pd.read_csv("fitur/fitur_split.csv")
HSV = ["H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std"]
GLCM = ["contrast", "correlation", "energy", "homogeneity"]
SV = ["S_mean", "S_std", "V_mean", "V_std"]

# Kolam aman: foto yang berstatus "latih" di ketiga skenario
aman = ((df["split_70_30"] == "latih") & (df["split_80_20"] == "latih")
        & (df["split_90_10"] == "latih"))
kolam = df[aman]
kolam = kolam[kolam["kelas"] != "Day-1"]
print("Foto di kolam aman:", len(kolam), "| jumlah grup:", kolam["grup"].nunique())
print(kolam["kelas"].value_counts().to_string(), "\n")

kombinasi = {
    "HSV saja": HSV,
    "GLCM saja": GLCM,
    "HSV + GLCM (yang dipakai sekarang)": HSV + GLCM,
    "GLCM + S,V (tanpa Hue)": GLCM + SV,
}
model = {
    "KNN": KNeighborsClassifier(n_neighbors=5, metric="euclidean"),
    "SVM": SVC(kernel="rbf", C=1.0, gamma="scale"),
}

baris = []
for nama_f, kolom in kombinasi.items():
    for nama_m, clf in model.items():
        pipa = Pipeline([("scaler", StandardScaler()), ("model", clf)])
        skor = []
        for seed in [42, 1, 2, 3, 4]:
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            skor += list(cross_val_score(pipa, kolam[kolom], kolam["kelas"],
                                         groups=kolam["grup"], cv=cv,
                                         scoring="f1_macro"))
        baris.append({"fitur": nama_f, "model": nama_m,
                      "f1_macro_rata2": np.mean(skor), "std": np.std(skor)})
        print(f"{nama_f} | {nama_m}: {np.mean(skor):.3f} ± {np.std(skor):.3f}", flush=True)

pd.DataFrame(baris).to_csv("hasil/uji_fitur.csv", index=False)
print("\nDisimpan di hasil\\uji_fitur.csv")