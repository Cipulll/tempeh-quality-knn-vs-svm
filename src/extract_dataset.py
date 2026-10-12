
import sys
from pathlib import Path

import pandas as pd

from dataset_loader import load_dataset
from feature_extractor import extract_features

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "fitur"
OUTPUT_FILE = OUTPUT_DIR / "fitur_dataset.csv"


def main():
    images, labels = load_dataset()

    if not images:
        print("Dataset kosong. Masukkan gambar sebelum ekstraksi fitur.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, (image, label) in enumerate(zip(images, labels), start=1):
        try:
            features = extract_features(image)
            row = {f"fitur_{i + 1}": value for i, value in enumerate(features)}
            row["label"] = label
            rows.append(row)
        except Exception as error:
            print(f"Gagal memproses gambar ke-{index}: {error}")

    if not rows:
        print("Tidak ada fitur yang berhasil diekstrak.")
        return

    pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False)
    print(f"Ekstraksi selesai: {len(rows)} gambar.")
    print(f"File CSV: {OUTPUT_FILE}")


if __name__ == "__main__":
    # Mendukung eksekusi: python src/extract_dataset.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
