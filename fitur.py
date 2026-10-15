import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def persegi(img, sisi=256):
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    img = img[y0:y0 + s, x0:x0 + s]
    return cv2.resize(img, (sisi, sisi), interpolation=cv2.INTER_AREA)

def fitur_hsv(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hasil = {}
    for i, nama in enumerate(["H", "S", "V"]):
        kanal = hsv[:, :, i]
        hasil[nama + "_mean"] = kanal.mean()
        hasil[nama + "_std"] = kanal.std()
    return hasil

def fitur_glcm(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sudut = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(gray, distances=[1], angles=sudut,
                        levels=256, symmetric=True, normed=True)
    hasil = {}
    for prop in ["contrast", "correlation", "energy", "homogeneity"]:
        hasil[prop] = graycoprops(glcm, prop).mean()
    return hasil

def ekstrak(bgr):
    img = persegi(bgr)
    data = {}
    data.update(fitur_hsv(img))
    data.update(fitur_glcm(img))
    return data