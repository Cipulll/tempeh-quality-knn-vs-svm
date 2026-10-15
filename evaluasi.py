import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             ConfusionMatrixDisplay)

df = pd.read_csv("fitur/fitur_split.csv")
FITUR = ["H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
         "contrast", "correlation", "energy", "homogeneity"]
KELAS = ["Day-0", "Day-1", "Day-2"]
SKENARIO = ["70_30", "80_20", "90_10"]
os.makedirs("hasil", exist_ok=True)

def buat_model(nama):
    if nama == "KNN":
        return KNeighborsClassifier(n_neighbors=5, metric="euclidean")
    return SVC(kernel="rbf", C=1.0, gamma="scale")

baris = []
for skenario in SKENARIO:
    kol = "split_" + skenario
    latih = df[df[kol] == "latih"]
    uji = df[df[kol] == "uji"]

    scaler = StandardScaler().fit(latih[FITUR])
    X_latih = scaler.transform(latih[FITUR])
    X_uji = scaler.transform(uji[FITUR])

    for nama in ["KNN", "SVM"]:
        model = buat_model(nama).fit(X_latih, latih["kelas"])
        pred = model.predict(X_uji)
        benar = int((pred == uji["kelas"].to_numpy()).sum())
        p, r, f, _ = precision_recall_fscore_support(
            uji["kelas"], pred, average="macro", zero_division=0)
        baris.append({"skenario": skenario.replace("_", ":"), "model": nama,
                      "jumlah_uji": len(uji), "benar": benar,
                      "akurasi": accuracy_score(uji["kelas"], pred),
                      "precision_macro": p, "recall_macro": r, "f1_macro": f})

        fig, ax = plt.subplots(figsize=(5, 4.5))
        ConfusionMatrixDisplay.from_predictions(
            uji["kelas"], pred, labels=KELAS, ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{nama} - skenario {skenario.replace('_', ':')}")
        plt.tight_layout()
        plt.savefig(f"hasil/cm_{nama}_{skenario}.png", dpi=100)
        plt.close(fig)

tabel = pd.DataFrame(baris)
tabel.to_csv("hasil/perbandingan.csv", index=False)
print(tabel.round(3).to_string(index=False))

# Selisih jumlah foto benar (SVM dikurangi KNN)
pivot = tabel.pivot(index="skenario", columns="model", values="benar")
pivot["selisih_SVM_minus_KNN"] = pivot["SVM"] - pivot["KNN"]
pivot["jumlah_uji"] = tabel.groupby("skenario")["jumlah_uji"].first()
print("\nJumlah foto benar per model:")
print(pivot)

# Grafik batang perbandingan
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metrik, judul in zip(axes, ["akurasi", "f1_macro"],
                             ["Akurasi", "F1-score (macro)"]):
    pv = tabel.pivot(index="skenario", columns="model", values=metrik)
    pv.plot.bar(ax=ax, rot=0)
    ax.set_title(judul)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Skenario latih:uji")
plt.tight_layout()
plt.savefig("hasil/perbandingan.png", dpi=100)
print("\nFile tersimpan di folder hasil: perbandingan.csv, perbandingan.png, dan 6 file cm_*.png")