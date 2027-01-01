"""Preprocessing dan ekstraksi fitur HSV + GLCM (Bab III proposal).

Preprocessing: crop kotak di tengah citra, lalu resize ke 256x256 agar
seluruh citra berdimensi seragam.
Fitur warna: rata-rata dan simpangan baku kanal H, S, V (6 fitur).
Fitur tekstur: contrast, correlation, energy, homogeneity dari GLCM
citra grayscale, jarak 1 piksel, empat arah (0, 45, 90, 135 derajat),
dirata-ratakan (4 fitur). Total 10 fitur per citra.
"""

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from config import UKURAN_CITRA


def preprocessing(bgr: np.ndarray, sisi: int = UKURAN_CITRA) -> np.ndarray:
    """Crop persegi di tengah lalu resize ke sisi x sisi."""
    tinggi, lebar = bgr.shape[:2]
    s = min(tinggi, lebar)
    y0, x0 = (tinggi - s) // 2, (lebar - s) // 2
    potong = bgr[y0:y0 + s, x0:x0 + s]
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
    """Satu citra BGR (hasil cv2.imread/imdecode) -> dict 10 fitur."""
    citra = preprocessing(bgr)
    fitur = {}
    fitur.update(fitur_hsv(citra))
    fitur.update(fitur_glcm(citra))
    return fitur


def baca_citra(path) -> np.ndarray | None:
    """Baca berkas gambar; None bila tidak terbaca sebagai gambar."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    try:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except cv2.error:
        return None
