import os, random
import cv2
import numpy as np

root = r"C:\laragon\www\Dataset-tempe\Soybeans-Tempeh-Image-Dataset-for-Tempeh-Maturity-Detection\Tempeh-Image-Dataset"

# 1. File yang ada langsung di folder utama
print("File di folder utama:")
for f in os.listdir(root):
    if os.path.isfile(os.path.join(root, f)):
        print("  -", f)

# 2. Contoh foto tiap hari
os.makedirs("hasil", exist_ok=True)
random.seed(1)

for hari in ["Day-0", "Day-1", "Day-2"]:
    folder = os.path.join(root, hari)
    files = sorted(os.listdir(folder))
    terbaca, rusak, ukuran = [], 0, set()
    for f in files:
        img = cv2.imread(os.path.join(folder, f))
        if img is None:
            rusak += 1
        else:
            terbaca.append(f)
            ukuran.add((img.shape[1], img.shape[0]))
    print(f"\n[{hari}] terbaca: {len(terbaca)}, rusak: {rusak}, jumlah ukuran berbeda: {len(ukuran)}")

    contoh = random.sample(terbaca, 8)
    thumbs = [cv2.resize(cv2.imread(os.path.join(folder, f)), (200, 200)) for f in contoh]
    gabung = np.vstack([np.hstack(thumbs[:4]), np.hstack(thumbs[4:])])
    cv2.imwrite(os.path.join("hasil", f"contoh_{hari}.jpg"), gabung)
    print("  contoh disimpan di hasil\\contoh_" + hari + ".jpg")