
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def extract_features(image):
    """
    Mengekstrak fitur warna HSV dan tekstur GLCM dari gambar tempe.
    Input: gambar BGR dari OpenCV.
    Output: vektor fitur berupa NumPy array.
    """
    if image is None or image.size == 0:
        raise ValueError("Gambar tidak valid atau kosong.")

    # Samakan ukuran gambar agar ekstraksi lebih konsisten
    image = cv2.resize(image, (256, 256))

    # Fitur warna: histogram HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None, [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )
    hist = cv2.normalize(hist, hist).flatten()

    # Fitur tekstur: GLCM
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = (gray / 16).astype(np.uint8)

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=16,
        symmetric=True,
        normed=True
    )

    texture_features = []
    for property_name in ["contrast", "homogeneity", "energy", "correlation"]:
        texture_features.extend(
            graycoprops(glcm, property_name).flatten()
        )

    return np.concatenate([hist, np.array(texture_features)])
