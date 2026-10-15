import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, precision_recall_fscore_support)

df = pd.read_csv("fitur/fitur_split.csv")
FITUR = ["H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
         "contrast", "correlation", "energy", "homogeneity"]
KELAS = ["Day-0", "Day-1", "Day-2"]
KERNEL = "rbf"
C = 1.0
GAMMA = "scale"

ringkasan = []
for skenario in ["70_30", "80_20", "90_10"]:
    kol = "split_" + skenario
    latih = df[df[kol] == "latih"]
    uji = df[df[kol] == "uji"]

    scaler = StandardScaler().fit(latih[FITUR])
    X_latih = scaler.transform(latih[FITUR])
    X_uji = scaler.transform(uji[FITUR])

    model = SVC(kernel=KERNEL, C=C, gamma=GAMMA)
    model.fit(X_latih, latih["kelas"])
    pred = model.predict(X_uji)

    dasar = DummyClassifier(strategy="most_frequent").fit(X_latih, latih["kelas"])
    akurasi_dasar = accuracy_score(uji["kelas"], dasar.predict(X_uji))
    akurasi = accuracy_score(uji["kelas"], pred)
    p, r, f, _ = precision_recall_fscore_support(uji["kelas"], pred,
                                                 average="macro", zero_division=0)

    print(f"===== Skenario {skenario.replace('_', ':')} | kernel {KERNEL}, C = {C}, gamma = {GAMMA} =====")
    print(f"Data latih: {len(latih)} | data uji: {len(uji)}")
    print(f"Akurasi SVM                  : {akurasi * 100:.1f}%")
    print(f"Akurasi tebakan kelas terbanyak: {akurasi_dasar * 100:.1f}%  (pembanding)")
    cm = confusion_matrix(uji["kelas"], pred, labels=KELAS)
    print(pd.DataFrame(cm, index=["asli " + k for k in KELAS],
                       columns=["tebak " + k for k in KELAS]))
    print(classification_report(uji["kelas"], pred, labels=KELAS, zero_division=0))
    ringkasan.append({"skenario": skenario, "kernel": KERNEL, "C": C,
                      "akurasi": akurasi, "precision_macro": p,
                      "recall_macro": r, "f1_macro": f})

pd.DataFrame(ringkasan).to_csv("hasil/hasil_svm.csv", index=False)
print("Ringkasan disimpan di hasil\\hasil_svm.csv")