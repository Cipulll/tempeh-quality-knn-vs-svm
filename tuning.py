import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

df = pd.read_csv("fitur/fitur_split.csv")
awal = pd.read_csv("hasil/perbandingan.csv")
FITUR = ["H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
         "contrast", "correlation", "energy", "homogeneity"]
SKENARIO = ["70_30", "80_20", "90_10"]

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

pengaturan = {
    "KNN": (KNeighborsClassifier(metric="euclidean"),
            {"model__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21]}),
    "SVM": (SVC(kernel="rbf"),
            {"model__C": [0.1, 1, 10, 100],
             "model__gamma": ["scale", 0.01, 0.1, 1]}),
}

baris = []
for skenario in SKENARIO:
    nama_skenario = skenario.replace("_", ":")
    kol = "split_" + skenario
    latih = df[df[kol] == "latih"]
    uji = df[df[kol] == "uji"]

    for nama, (model, grid) in pengaturan.items():
        pipa = Pipeline([("scaler", StandardScaler()), ("model", model)])
        gs = GridSearchCV(pipa, grid, cv=cv, scoring="f1_macro")
        gs.fit(latih[FITUR], latih["kelas"], groups=latih["grup"])

        pred = gs.predict(uji[FITUR])
        akurasi = accuracy_score(uji["kelas"], pred)
        _, _, f1, _ = precision_recall_fscore_support(
            uji["kelas"], pred, average="macro", zero_division=0)
        sebelum = awal[(awal["skenario"] == nama_skenario) & (awal["model"] == nama)].iloc[0]

        param = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
        print(f"[{nama_skenario}] {nama}: parameter terpilih {param} | "
              f"F1 validasi {gs.best_score_:.3f}", flush=True)
        baris.append({"skenario": nama_skenario, "model": nama,
                      "parameter": str(param),
                      "f1_validasi": gs.best_score_,
                      "akurasi_uji_awal": sebelum["akurasi"],
                      "akurasi_uji_tuning": akurasi,
                      "f1_uji_awal": sebelum["f1_macro"],
                      "f1_uji_tuning": f1})

tabel = pd.DataFrame(baris)
tabel.to_csv("hasil/hasil_tuning.csv", index=False)
pd.set_option("display.width", 250)
print("\n", tabel.drop(columns="parameter").round(3).to_string(index=False))
print("\nDisimpan di hasil\\hasil_tuning.csv")