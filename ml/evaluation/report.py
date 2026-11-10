"""Laporan evaluasi DATA UJI di level lagu (satu lagu = satu prediksi).

Metrik yang dilaporkan HANYA empat: precision, recall, dan F1-score untuk
masing-masing kelas (Orisinil, AI), serta accuracy keseluruhan. Ditambah
confusion matrix dan jumlah lagu per kelas (support) sebagai dasarnya.

Definisi (dari confusion matrix):
  precision_k = TP_k / (TP_k + FP_k)           untuk kelas k
  recall_k    = TP_k / (TP_k + FN_k)
  f1_k        = 2 * precision_k * recall_k / (precision_k + recall_k)
  accuracy    = jumlah lagu yang diprediksi benar / jumlah seluruh lagu uji
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

KELAS = ("real", "ai")                         # indeks 0 = orisinil, 1 = AI
NAMA = {"real": "Orisinil (real)", "ai": "AI"}


def classification_report(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    per_kelas = {k: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                     "support": int(s[i])}
                 for i, k in enumerate(KELAS)}
    n = int(cm.sum())
    return {"per_kelas": per_kelas,
            "accuracy": float(np.trace(cm) / n) if n else float("nan"),
            "confusion_matrix": {"labels": list(KELAS), "matrix": cm.tolist()}}  

def format_report(rep: dict, judul: str = "") -> str:
    cm = rep["confusion_matrix"]["matrix"]
    baris = [judul, "=" * len(judul)] if judul else []
    baris += ["Confusion matrix (baris = aktual, kolom = prediksi):",
              f"{'':>18}{'pred Orisinil':>15}{'pred AI':>10}",
              f"{'aktual Orisinil':>18}{cm[0][0]:>15}{cm[0][1]:>10}",
              f"{'aktual AI':>18}{cm[1][0]:>15}{cm[1][1]:>10}", "",
              f"{'kelas':>18}{'precision':>11}{'recall':>9}{'f1':>9}{'support':>9}"]
    for k, v in rep["per_kelas"].items():
        baris.append(f"{NAMA[k]:>18}{v['precision']:>11.4f}{v['recall']:>9.4f}{v['f1']:>9.4f}"
                     f"{v['support']:>9}")
    baris += ["", f"Accuracy (keseluruhan): {rep['accuracy']:.4f}"]
    return "\n".join(baris)


def plot_confusion_matrix(rep: dict, path, judul: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(rep["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(4.2, 3.8), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Orisinil", "AI"]); ax.set_yticks([0, 1], ["Orisinil", "AI"])
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    ax.set_title(judul, fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
