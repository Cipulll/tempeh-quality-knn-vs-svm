"""Preprocessing dan ekstraksi fitur HSV + GLCM (Bab III proposal).

Preprocessing: crop kotak di tengah citra, lalu resize ke 256x256 agar
seluruh citra berdimensi seragam.
Fitur warna: rata-rata dan simpangan baku kanal H, S, V (6 fitur).
Fitur tekstur: contrast, correlation, energy, homogeneity dari GLCM
citra grayscale, jarak 1 piksel, empat arah (0, 45, 90, 135 derajat),
dirata-ratakan (4 fitur). Total 10 fitur per citra.
"""

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

from config import MAKS_SISI_PIKSEL, MAKS_TOTAL_PIKSEL, UKURAN_CITRA

# PIL menolak gambar yang pikselnya jauh di atas batas ini; batas akhir
# yang lebih ketat diperiksa sendiri di dekode_citra_bytes().
Image.MAX_IMAGE_PIXELS = MAKS_TOTAL_PIKSEL * 2


class CitraTidakValid(ValueError):
    """Berkas tidak bisa dibaca sebagai gambar yang aman diproses."""


def normalisasi_bgr(citra: np.ndarray) -> np.ndarray:
    """Ubah array gambar apa pun menjadi BGR uint8 tiga kanal.

    Menangani grayscale (2D / 1 kanal), BGRA (alpha dikompositkan ke
    latar putih, bukan dibuang begitu saja), dan kedalaman 16-bit.
    """
    if citra is None or citra.size == 0 or citra.shape[0] == 0 \
            or citra.shape[1] == 0:
        raise CitraTidakValid("Citra kosong.")
    if citra.dtype == np.uint16:
        citra = (citra / 257).astype(np.uint8)
    elif citra.dtype != np.uint8:
        citra = np.clip(citra, 0, 255).astype(np.uint8)
    if citra.ndim == 2:
        return cv2.cvtColor(citra, cv2.COLOR_GRAY2BGR)
    if citra.ndim != 3:
        raise CitraTidakValid(f"Bentuk citra tidak dikenal: {citra.shape}")
    kanal = citra.shape[2]
    if kanal == 1:
        return cv2.cvtColor(citra[:, :, 0], cv2.COLOR_GRAY2BGR)
    if kanal == 2:  # grayscale + alpha
        abu = citra[:, :, 0].astype(np.float32)
        alpha = citra[:, :, 1].astype(np.float32) / 255.0
        komposit = (abu * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
        return cv2.cvtColor(komposit, cv2.COLOR_GRAY2BGR)
    if kanal == 3:
        return citra
    if kanal == 4:
        bgr = citra[:, :, :3].astype(np.float32)
        alpha = citra[:, :, 3:4].astype(np.float32) / 255.0
        return (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    raise CitraTidakValid(f"Jumlah kanal tidak dikenal: {kanal}")


def preprocessing(bgr: np.ndarray, sisi: int = UKURAN_CITRA) -> np.ndarray:
    """Crop persegi di tengah lalu resize ke sisi x sisi."""
    bgr = normalisasi_bgr(bgr)
    tinggi, lebar = bgr.shape[:2]
    s = min(tinggi, lebar)
    y0, x0 = (tinggi - s) // 2, (lebar - s) // 2
    potong = bgr[y0:y0 + s, x0:x0 + s]
    # INTER_AREA dipakai untuk semua ukuran agar preprocessing foto
    # unggahan persis sama dengan ekstraksi fitur dataset (termasuk
    # satu foto dataset yang sisi crop-nya di bawah 256 piksel).
    return cv2.resize(potong, (sisi, sisi), interpolation=cv2.INTER_AREA)


def fitur_hsv(bgr: np.ndarray) -> dict:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hasil = {}
    for i, nama in enumerate(("H", "S", "V")):
        kanal = hsv[:, :, i].astype(np.float64)
        hasil[f"{nama}_mean"] = float(kanal.mean())
        hasil[f"{nama}_std"] = float(kanal.std())
    return hasil


def fitur_glcm(bgr: np.ndarray) -> dict:
    abu = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sudut = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        abu, distances=[1], angles=sudut, levels=256,
        symmetric=True, normed=True,
    )
    return {
        prop: float(graycoprops(glcm, prop).mean())
        for prop in ("contrast", "correlation", "energy", "homogeneity")
    }


def ekstrak_fitur(bgr: np.ndarray) -> dict:
    """Satu citra (BGR/grayscale/BGRA) -> dict 10 fitur berhingga."""
    citra = preprocessing(bgr)
    fitur = {}
    fitur.update(fitur_hsv(citra))
    fitur.update(fitur_glcm(citra))
    # Jaga-jaga: fitur tak berhingga (mis. correlation gambar konstan
    # pada versi scikit-image lain) tidak boleh masuk ke model.
    return {k: (v if np.isfinite(v) else 0.0) for k, v in fitur.items()}


def dekode_citra_bytes(data: bytes) -> np.ndarray:
    """Dekode bytes gambar unggahan menjadi BGR uint8.

    Memeriksa dimensi dari header sebelum dekode penuh agar gambar
    raksasa (decompression bomb) ditolak tanpa mengalokasikan memori
    besar. Orientasi EXIF foto HP diterapkan (jalur IMREAD_COLOR),
    kecuali gambar ber-alpha yang dikompositkan ke latar putih.
    Melempar CitraTidakValid dengan pesan siap tampil bila gagal.
    """
    if not data:
        raise CitraTidakValid("Berkas kosong.")
    try:
        with Image.open(io.BytesIO(data)) as kepala:
            lebar, tinggi = kepala.size
            mode = kepala.mode
            ber_alpha = mode in ("RGBA", "LA", "PA") or (
                mode == "P" and "transparency" in kepala.info)
    except Image.DecompressionBombError:
        raise CitraTidakValid(
            "Gambar terlalu besar (melebihi "
            f"{MAKS_TOTAL_PIKSEL // 1_000_000} megapiksel); "
            "kecilkan dulu fotonya.") from None
    except Exception:
        raise CitraTidakValid(
            "Berkas tidak bisa dibaca sebagai gambar.") from None
    if lebar <= 0 or tinggi <= 0:
        raise CitraTidakValid("Dimensi gambar tidak valid.")
    if max(lebar, tinggi) > MAKS_SISI_PIKSEL \
            or lebar * tinggi > MAKS_TOTAL_PIKSEL:
        raise CitraTidakValid(
            f"Gambar terlalu besar ({lebar}×{tinggi} piksel). "
            f"Maksimal {MAKS_SISI_PIKSEL} piksel per sisi dan "
            f"{MAKS_TOTAL_PIKSEL // 1_000_000} megapiksel; "
            "kecilkan dulu fotonya.")
    if mode == "P":
        # Palette + transparansi tidak ditangani benar oleh OpenCV;
        # konversi lewat PIL menjadi RGBA lalu kompositkan.
        with Image.open(io.BytesIO(data)) as gambar:
            rgba = np.array(gambar.convert("RGBA"))
        return normalisasi_bgr(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    larik = np.frombuffer(data, dtype=np.uint8)
    try:
        if ber_alpha:
            citra = cv2.imdecode(larik, cv2.IMREAD_UNCHANGED)
        else:
            # IMREAD_COLOR menerapkan orientasi EXIF dan mengubah
            # grayscale/palette/16-bit menjadi BGR 8-bit, sama seperti
            # saat ekstraksi fitur dataset.
            citra = cv2.imdecode(larik, cv2.IMREAD_COLOR)
    except cv2.error:
        citra = None
    if citra is None:
        raise CitraTidakValid("Berkas tidak bisa dibaca sebagai gambar.")
    return normalisasi_bgr(citra)


def baca_citra(path) -> np.ndarray | None:
    """Baca berkas gambar; None bila tidak ada/tidak terbaca."""
    berkas = Path(path)
    if not berkas.is_file():
        return None
    try:
        data = berkas.read_bytes()
    except OSError:
        return None
    try:
        return dekode_citra_bytes(data)
    except CitraTidakValid:
        return None
