
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_FILE = BASE_DIR / "fitur" / "fitur_dataset.csv"
OUTPUT_DIR = BASE_DIR / "hasil"
MODEL_FILE = OUTPUT_DIR / "model_svm.pkl"


def main():
    if not FEATURE_FILE.exists():
        print("File fitur belum ada. Jalankan src/extract_dataset.py terlebih dahulu.")
        return

    data = pd.read_csv(FEATURE_FILE)

    if data.empty or "label" not in data.columns:
        print("Data fitur kosong atau kolom label tidak ditemukan.")
        return

    X = data.drop(columns=["label"])
    y = data["label"]

    if y.nunique() < 2:
        print("Diperlukan minimal dua kelas untuk melatih model.")
        return

    if y.value_counts().min() < 2:
        print("Setiap kelas harus memiliki minimal dua gambar.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced")
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Akurasi pengujian: {accuracy_score(y_test, predictions):.2%}")
    print("\nLaporan klasifikasi:")
    print(classification_report(y_test, predictions, zero_division=0))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)
    print(f"Model disimpan di: {MODEL_FILE}")


if __name__ == "__main__":
    main()
