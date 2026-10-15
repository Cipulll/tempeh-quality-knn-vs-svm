import os

folder = r"C:\laragon\www\Dataset-tempe\Soybeans-Tempeh-Image-Dataset-for-Tempeh-Maturity-Detection\Tempeh-Image-Dataset"
ekstensi = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

for root, dirs, files in os.walk(folder):
    gambar = [f for f in files if f.lower().endswith(ekstensi)]
    if files:
        print(f"{root}\n   -> {len(gambar)} gambar, total file {len(files)}")