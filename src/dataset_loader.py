
from pathlib import Path

import cv2

# Lokasi folder dataset, dihitung dari folder proyek
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

CLASSES = ["belum_matang", "matang", "busuk"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_dataset():
    images = []
    labels = []

    for class_name in CLASSES:
        class_dir = DATASET_DIR / class_name

        if not class_dir.is_dir():
            print(f"Folder tidak ditemukan: {class_dir}")
            continue

        for image_path in class_dir.rglob("*"):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Gambar tidak bisa dibaca: {image_path}")
                continue

            images.append(image)
            labels.append(class_name)

    return images, labels


if __name__ == "__main__":
    images, labels = load_dataset()

    print(f"Total gambar terbaca: {len(images)}")
    for class_name in CLASSES:
        print(f"{class_name}: {labels.count(class_name)} gambar")

    if not images:
        print("Dataset masih kosong. Masukkan gambar ke folder kelas masing-masing.")
