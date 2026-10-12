
import sys
from pathlib import Path

import cv2
import joblib
import pandas as pd

from feature_extractor import extract_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "hasil" / "model_svm.pkl"


def predict_image(image_path):
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            "Model belum tersedia. Isi dataset, ekstrak fitur, lalu latih model."
        )

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("File ditemukan, tetapi gambar tidak bisa dibaca.")

    model = joblib.load(MODEL_FILE)
    features = extract_features(image)

    # Gunakan nama kolom yang sama seperti data latih
    feature_columns = [f"fitur_{i + 1}" for i in range(len(features))]
    input_data = pd.DataFrame([features], columns=feature_columns)

    prediction = model.predict(input_data)[0]
    return prediction


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    if len(sys.argv) < 2:
        print("Cara pakai: python src/predict.py path\\ke\\gambar.jpg")
        raise SystemExit(1)

    try:
        result = predict_image(sys.argv[1])
        print(f"Hasil prediksi: {result}")
    except (FileNotFoundError, ValueError) as error:
        print(f"Gagal: {error}")
        raise SystemExit(1)
