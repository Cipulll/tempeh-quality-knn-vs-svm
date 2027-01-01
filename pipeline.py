"""Pipeline utama: ekstraksi fitur -> latih KNN & SVM -> evaluasi.

Menjalankan tiga skenario proposal (70:30, 80:20, 90:10) dan menyimpan
hasil yang siap dipakai untuk Bab IV di folder ``hasil/``:

- perbandingan.csv          metrik utama KNN vs SVM tiap skenario
- metrik_per_kelas.csv      precision/recall/F1 per kelas
- confusion_matrix_<MODEL>_<skenario>.csv dan .png
- grafik_perbandingan.png
- laporan_klasifikasi.txt   classification report lengkap
- ringkasan_dataset.csv     jumlah citra per kelas

Model tiap skenario disimpan di ``model/`` untuk aplikasi Streamlit.

Contoh:
    python pipeline.py --dataset ../dataset-tempe/tempe-3kelas-100
    python pipeline.py            # memakai folder dataset/ di repo
"""

import argparse
import hashlib
import os
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from config import (
    DATASET_DIR,
    EKSTENSI_GAMBAR,
    FITUR_CSV,
    HASIL_DIR,
    KELAS,
    KOLOM_FITUR,
    LABEL_TAMPIL,
    MODEL_DIR,
    SKENARIO,
)
from fitur import baca_citra, ekstrak_fitur
from model import bagi_data, buat_model, grup_dari_nama, xy


def kumpulkan_fitur(dataset_dir: Path) -> pd.DataFrame:
    """Baca dataset/<kelas>/*.jpg menjadi tabel fitur.

    Kelas yang foldernya kosong/tidak ada (saat ini: busuk) dilewati
    dengan catatan, bukan dianggap error.
    """
    # Kunci manifest memakai (kelas, file) bila kolom kelas tersedia,
    # agar nama berkas yang sama di dua kelas tidak tertukar.
    manifest = {}
    berkas_manifest = dataset_dir / "manifest.csv"
    if berkas_manifest.exists():
        m = pd.read_csv(berkas_manifest)
        if {"file", "original_file"} <= set(m.columns):
            if "kelas" in m.columns:
                manifest = {(str(k), str(f)): o for k, f, o in
                            zip(m["kelas"], m["file"], m["original_file"])}
            else:
                manifest = {(None, str(f)): o for f, o in
                            zip(m["file"], m["original_file"])}

    baris, dilewati = [], []
    sidik_jari = {}
    for kelas in KELAS:
        folder = dataset_dir / kelas
        berkas = sorted(
            p for p in folder.glob("*")
            if p.is_file() and p.suffix.lower() in EKSTENSI_GAMBAR
        ) if folder.is_dir() else []
        if not berkas:
            print(f"[catatan] kelas '{kelas}' belum ada foto, dilewati.")
            continue
        terproses = 0
        for path in berkas:
            citra = baca_citra(path)
            if citra is None:
                dilewati.append(str(path))
                continue
            # Catat duplikat persis (isi berkas identik): foto yang sama
            # dua kali dapat bocor antara data latih dan uji.
            sidik = hashlib.md5(path.read_bytes()).hexdigest()
            sidik_jari.setdefault(sidik, []).append(f"{kelas}/{path.name}")
            nama_asli = manifest.get(
                (kelas, path.name),
                manifest.get((None, path.name), path.name))
            baris.append({
                "file": path.name,
                "kelas": kelas,
                "grup": grup_dari_nama(str(nama_asli), kelas),
                **ekstrak_fitur(citra),
            })
            terproses += 1
        print(f"[ok] {kelas}: {terproses} dari {len(berkas)} foto diproses")
    if dilewati:
        print(f"[peringatan] {len(dilewati)} berkas tidak terbaca: {dilewati}")
    duplikat = [v for v in sidik_jari.values() if len(v) > 1]
    if duplikat:
        print("[peringatan] foto duplikat persis ditemukan "
              "(pertimbangkan deduplikasi sebelum hasil akhir):")
        for kelompok in duplikat:
            print(f"  - {', '.join(kelompok)}")
    if not baris:
        raise SystemExit(f"Tidak ada foto ditemukan di {dataset_dir}")
    return pd.DataFrame(baris)


def simpan_confusion_matrix(cm, kelas_ada, model, skenario):
    label = [LABEL_TAMPIL[k] for k in kelas_ada]
    tabel = pd.DataFrame(cm, index=label, columns=label)
    tabel.index.name = "aktual \\ prediksi"
    nama = f"confusion_matrix_{model}_{skenario.replace(':', '_')}"
    tabel.to_csv(HASIL_DIR / f"{nama}.csv", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    gambar = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(label)), label)
    ax.set_yticks(range(len(label)), label)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(f"Confusion Matrix {model} ({skenario})")
    for i in range(len(label)):
        for j in range(len(label)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(gambar, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(HASIL_DIR / f"{nama}.png", dpi=200)
    plt.close(fig)


def evaluasi(dataset_dir: Path) -> pd.DataFrame:
    df = kumpulkan_fitur(dataset_dir)
    FITUR_CSV.parent.mkdir(parents=True, exist_ok=True)
    HASIL_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FITUR_CSV, index=False, encoding="utf-8")

    kelas_ada = [k for k in KELAS if k in set(df["kelas"])]
    if len(kelas_ada) < 2:
        raise SystemExit(
            "Klasifikasi membutuhkan minimal dua kelas berisi foto; "
            f"yang ditemukan hanya: {kelas_ada or 'tidak ada'}.")
    jumlah_per_kelas = df["kelas"].value_counts()
    terlalu_sedikit = [k for k in kelas_ada if jumlah_per_kelas[k] < 10]
    if terlalu_sedikit:
        raise SystemExit(
            "Kelas berikut fotonya terlalu sedikit untuk skenario "
            f"90:10 dan KNN k=5: {terlalu_sedikit} "
            f"({jumlah_per_kelas.to_dict()}). Tambah foto dulu.")
    ringkasan = (
        df.groupby("kelas").size().reindex(kelas_ada)
        .rename("jumlah_citra").reset_index()
    )
    ringkasan["label"] = ringkasan["kelas"].map(LABEL_TAMPIL)
    ringkasan.to_csv(HASIL_DIR / "ringkasan_dataset.csv",
                     index=False, encoding="utf-8")
    print(ringkasan.to_string(index=False))

    baris_perbandingan, baris_per_kelas, laporan = [], [], []
    for skenario, proporsi_uji in SKENARIO.items():
        latih, uji = bagi_data(df, proporsi_uji)
        if set(latih["kelas"]) != set(kelas_ada) \
                or set(uji["kelas"]) != set(kelas_ada):
            raise SystemExit(
                f"Skenario {skenario}: pembagian group-aware tidak "
                "menghasilkan semua kelas di data latih dan uji "
                f"(latih {sorted(set(latih['kelas']))}, "
                f"uji {sorted(set(uji['kelas']))}). Grup foto terlalu "
                "besar/sedikit; periksa kolom grup di fitur.csv.")
        x_latih, y_latih = xy(latih)
        x_uji, y_uji = xy(uji)
        print(f"\nSkenario {skenario}: latih {len(latih)} "
              f"({latih['kelas'].value_counts().to_dict()}), "
              f"uji {len(uji)} ({uji['kelas'].value_counts().to_dict()})")
        for nama_model, model in buat_model().items():
            model.fit(x_latih, y_latih)
            prediksi = model.predict(x_uji)
            akurasi = accuracy_score(y_uji, prediksi)
            presisi, recall, f1, _ = precision_recall_fscore_support(
                y_uji, prediksi, average="macro", zero_division=0)
            baris_perbandingan.append({
                "skenario": skenario, "model": nama_model,
                "jumlah_latih": len(latih), "jumlah_uji": len(uji),
                "accuracy": round(akurasi, 4),
                "precision_macro": round(presisi, 4),
                "recall_macro": round(recall, 4),
                "f1_macro": round(f1, 4),
            })
            p_k, r_k, f_k, s_k = precision_recall_fscore_support(
                y_uji, prediksi, labels=kelas_ada, average=None,
                zero_division=0)
            for i, kelas in enumerate(kelas_ada):
                baris_per_kelas.append({
                    "skenario": skenario, "model": nama_model,
                    "kelas": kelas, "label": LABEL_TAMPIL[kelas],
                    "precision": round(p_k[i], 4), "recall": round(r_k[i], 4),
                    "f1_score": round(f_k[i], 4), "support": int(s_k[i]),
                })
            cm = confusion_matrix(y_uji, prediksi, labels=kelas_ada)
            simpan_confusion_matrix(cm, kelas_ada, nama_model, skenario)
            laporan.append(
                f"=== {nama_model} skenario {skenario} ===\n"
                + classification_report(
                    y_uji, prediksi, labels=kelas_ada,
                    target_names=[LABEL_TAMPIL[k] for k in kelas_ada],
                    digits=4, zero_division=0)
            )
            joblib.dump(
                {"pipeline": model, "fitur": KOLOM_FITUR, "kelas": kelas_ada},
                MODEL_DIR / f"{nama_model}_{skenario.replace(':', '_')}.joblib",
            )
            print(f"  {nama_model}: accuracy {akurasi:.4f} "
                  f"precision {presisi:.4f} recall {recall:.4f} F1 {f1:.4f}")

    perbandingan = pd.DataFrame(baris_perbandingan)
    perbandingan.to_csv(HASIL_DIR / "perbandingan.csv",
                        index=False, encoding="utf-8")
    pd.DataFrame(baris_per_kelas).to_csv(
        HASIL_DIR / "metrik_per_kelas.csv", index=False, encoding="utf-8")
    (HASIL_DIR / "laporan_klasifikasi.txt").write_text(
        "\n".join(laporan), encoding="utf-8")

    pivot = perbandingan.pivot(index="skenario", columns="model",
                               values="accuracy").reindex(SKENARIO)
    ax = pivot.plot(kind="bar", figsize=(7, 4.5), ylim=(0, 1.05),
                    ylabel="Accuracy", xlabel="Skenario latih:uji",
                    title="Perbandingan Accuracy KNN vs SVM")
    for wadah in ax.containers:
        ax.bar_label(wadah, fmt="%.3f", padding=2)
    ax.figure.tight_layout()
    ax.figure.savefig(HASIL_DIR / "grafik_perbandingan.png", dpi=200)
    plt.close(ax.figure)
    return perbandingan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=Path(os.environ.get("DATASET_TEMPE", DATASET_DIR)),
        help="Folder dataset berisi subfolder per kelas")
    argumen = parser.parse_args()
    hasil = evaluasi(argumen.dataset)
    print("\n=== Ringkasan perbandingan ===")
    print(hasil.to_string(index=False))
