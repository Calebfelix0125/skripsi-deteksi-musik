#!/usr/bin/env python3
"""17 — Visualisasi confusion matrix data uji, HANYA skenario 80:20.

Input  : experiments/sonics/80_20/test_<model>_<varian>/predictions_track.csv
         (keluaran scripts/12; kolom y_true, y_pred; 1 = AI, 0 = orisinil).
         Semua model yang sudah dievaluasi di 80:20 ikut digambar.
Output : experiments/sonics/80_20/confusion_matrix_80_20.png
         Tiap sel berisi jumlah lagu + persentase terhadap baris (kelas aktual).

Contoh:
  python scripts/17_confusion_matrix_80_20.py
  python scripts/17_confusion_matrix_80_20.py --tampilkan
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

DIR = Path("experiments/sonics/80_20")
LABEL = ["Orisinil", "AI"]   # indeks 0 = orisinil, 1 = AI


def gambar(ax, cm: np.ndarray, judul: str) -> None:
    persen = cm / cm.sum(axis=1, keepdims=True) * 100
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({persen[i, j]:.2f}%)", ha="center", va="center",
                    fontsize=12, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], LABEL); ax.set_yticks([0, 1], LABEL)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    # akurasi = np.trace(cm) / cm.sum()
    ax.set_title("Matriks Konfusi XGBoost", fontsize=10)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(DIR / "confusion_matrix_80_20.png"))
    ap.add_argument("--tampilkan", action="store_true", help="buka jendela plot juga")
    a = ap.parse_args()

    files = sorted(DIR.glob("test_*/predictions_track.csv"))
    if not files:
        raise SystemExit(f"Tidak ada predictions_track.csv di {DIR}/test_*/ — jalankan scripts/12 dulu.")

    fig, axes = plt.subplots(1, len(files), figsize=(4.6 * len(files), 4.2), dpi=150,
                             squeeze=False)
    for ax, f in zip(axes[0], files):
        trk = pd.read_csv(f)
        cm = confusion_matrix(trk.y_true.astype(int), trk.y_pred.astype(int), labels=[0, 1])
        model = f.parent.name.removeprefix("test_")
        gambar(ax, cm, f"Matriks Konfusi XGBoost")
        print(f"{model}:\n{cm}\n")
    fig.tight_layout()
    fig.savefig(a.out)
    print(f"-> {a.out}")
    if a.tampilkan:
        plt.show()


if __name__ == "__main__":
    main()
