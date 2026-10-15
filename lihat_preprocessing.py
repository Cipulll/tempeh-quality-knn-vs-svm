import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data_index.csv")

def persegi(img, sisi=256):
    # Ambil kotak di tengah foto, lalu kecilkan ke sisi x sisi
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    img = img[y0:y0 + s, x0:x0 + s]
    return cv2.resize(img, (sisi, sisi), interpolation=cv2.INTER_AREA)

judul = ["Asli (RGB)", "Hue (H)", "Saturation (S)", "Value (V)", "Grayscale"]
fig, axes = plt.subplots(3, 5, figsize=(15, 9))

for i, kelas in enumerate(["Day-0", "Day-1", "Day-2"]):
    baris = df[df["kelas"] == kelas].sample(1, random_state=3).iloc[0]
    bgr = cv2.imread(baris["path"])
    kecil = persegi(bgr)
    rgb = cv2.cvtColor(kecil, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(kecil, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(kecil, cv2.COLOR_BGR2GRAY)

    print(f"{kelas} | {baris['nama_file']} | asli {bgr.shape[1]}x{bgr.shape[0]}"
          f" | H {hsv[:,:,0].min()}-{hsv[:,:,0].max()}"
          f" | S {hsv[:,:,1].min()}-{hsv[:,:,1].max()}"
          f" | V {hsv[:,:,2].min()}-{hsv[:,:,2].max()}")

    tampil = [rgb, hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2], gray]
    for j, gambar in enumerate(tampil):
        axes[i, j].imshow(gambar, cmap="gray")
        axes[i, j].set_title(f"{kelas} - {judul[j]}", fontsize=9)
        axes[i, j].axis("off")

plt.tight_layout()
plt.savefig("hasil/preprocessing_contoh.png", dpi=100)
print("Disimpan di hasil\\preprocessing_contoh.png")