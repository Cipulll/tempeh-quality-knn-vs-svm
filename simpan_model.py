"""Buat ulang model dari fitur/fitur.csv tanpa perlu foto dataset.

Berguna setelah clone repo: model/*.joblib tidak disimpan di Git,
tetapi fitur hasil ekstraksi disimpan, jadi aplikasi bisa langsung
dijalankan setelah skrip ini.
"""

import joblib
import pandas as pd

from config import FITUR_CSV, KOLOM_FITUR, MODEL_DIR, SKENARIO
from model import bagi_data, buat_model, xy


def main() -> None:
    if not FITUR_CSV.exists():
        raise SystemExit(
            f"{FITUR_CSV} tidak ditemukan. Jalankan pipeline.py dulu.")
    df = pd.read_csv(FITUR_CSV)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for skenario, proporsi_uji in SKENARIO.items():
        latih, _uji = bagi_data(df, proporsi_uji)
        x_latih, y_latih = xy(latih)
        for nama_model, model in buat_model().items():
            model.fit(x_latih, y_latih)
            tujuan = MODEL_DIR / f"{nama_model}_{skenario.replace(':', '_')}.joblib"
            joblib.dump({"pipeline": model, "fitur": KOLOM_FITUR,
                         "kelas": sorted(y_latih.unique())}, tujuan)
            print(f"[ok] {tujuan.name} dilatih dari {len(latih)} data")
    print("Selesai. Jalankan aplikasi: streamlit run app.py")


if __name__ == "__main__":
    main()
