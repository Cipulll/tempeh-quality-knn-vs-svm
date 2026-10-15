import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

df = pd.read_csv("fitur/fitur_grup.csv")
FITUR = ["H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
         "contrast", "correlation", "energy", "homogeneity"]
SKENARIO = {"70:30": 0.30, "80:20": 0.20, "90:10": 0.10}
SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]   # seed 42 = pembagian yang kita pakai sejak awal

def bagi(df, frac_uji, seed):
    rng = np.random.default_rng(seed)
    uji = pd.Series(False, index=df.index)
    for kelas, d in df.groupby("kelas"):
        ukuran = d.groupby("grup").size()
        urutan = rng.permutation(ukuran.index.to_numpy())
        target = frac_uji * len(d)
        terkumpul = 0
        for g in urutan:
            n = ukuran[g]
            if abs(terkumpul + n - target) < abs(terkumpul - target):
                uji.loc[d.index[d["grup"] == g]] = True
                terkumpul += n
    return uji

baris = []
for nama_sk, frac in SKENARIO.items():
    for seed in SEEDS:
        mask = bagi(df, frac, seed)
        latih, uji = df[~mask], df[mask]
        scaler = StandardScaler().fit(latih[FITUR])
        Xl, Xu = scaler.transform(latih[FITUR]), scaler.transform(uji[FITUR])
        for nama, model in [("KNN", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
                            ("SVM", SVC(kernel="rbf", C=1.0, gamma="scale"))]:
            pred = model.fit(Xl, latih["kelas"]).predict(Xu)
            _, _, f1, _ = precision_recall_fscore_support(
                uji["kelas"], pred, average="macro", zero_division=0)
            baris.append({"skenario": nama_sk, "seed": seed, "model": nama,
                          "n_uji": len(uji),
                          "akurasi": accuracy_score(uji["kelas"], pred),
                          "f1_macro": f1})

t = pd.DataFrame(baris)
t.to_csv("hasil/kestabilan.csv", index=False)
pd.set_option("display.width", 200)

print("Cek konsistensi (seed 42, harus sama dengan hasil sebelumnya):")
print(t[t["seed"] == 42][["skenario", "model", "n_uji", "akurasi"]].round(3).to_string(index=False))

print("\nSebaran akurasi dari 10 pembagian data:")
print(t.groupby(["skenario", "model"])["akurasi"].agg(["mean", "std", "min", "max"]).round(3))

p = t.pivot_table(index=["skenario", "seed"], columns="model", values="akurasi")
p["selisih_SVM_minus_KNN"] = p["SVM"] - p["KNN"]
p["SVM_lebih_tinggi"] = p["selisih_SVM_minus_KNN"] > 0
p["KNN_lebih_tinggi"] = p["selisih_SVM_minus_KNN"] < 0
print("\nSelisih akurasi SVM - KNN dan berapa kali masing-masing lebih tinggi (dari 10):")
print(p.groupby("skenario").agg(rata_selisih=("selisih_SVM_minus_KNN", "mean"),
                                std_selisih=("selisih_SVM_minus_KNN", "std"),
                                SVM_lebih_tinggi=("SVM_lebih_tinggi", "sum"),
                                KNN_lebih_tinggi=("KNN_lebih_tinggi", "sum")).round(3))
print("\nDisimpan di hasil\\kestabilan.csv")