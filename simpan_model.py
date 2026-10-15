import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

df = pd.read_csv("fitur/fitur_split.csv")
FITUR = ["H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
         "contrast", "correlation", "energy", "homogeneity"]
os.makedirs("model", exist_ok=True)

for skenario in ["70_30", "80_20", "90_10"]:
    kol = "split_" + skenario
    latih = df[df[kol] == "latih"]
    uji = df[df[kol] == "uji"]
    for nama in ["KNN", "SVM"]:
        if nama == "KNN":
            clf = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
        else:
            clf = SVC(kernel="rbf", C=1.0, gamma="scale")
        pipa = Pipeline([("scaler", StandardScaler()), ("model", clf)])
        pipa.fit(latih[FITUR], latih["kelas"])

        path = f"model/{nama}_{skenario}.joblib"
        joblib.dump({"pipeline": pipa, "fitur": FITUR}, path)

        # Cek: muat ulang dari file, lalu uji pada data uji
        muat = joblib.load(path)["pipeline"]
        akurasi = accuracy_score(uji["kelas"], muat.predict(uji[FITUR]))
        print(f"{path} tersimpan | akurasi uji setelah dimuat ulang: {akurasi:.3f}")