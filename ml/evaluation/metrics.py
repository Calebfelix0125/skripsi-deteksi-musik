"""Metrik evaluasi. Semua dihitung di LEVEL TRACK.

Metrik segment-level boleh dilaporkan sebagai diagnostik, TAPI wajib diberi
label "optimistis": segmen dari track yang sama tidak independen, sehingga
CI-nya terlalu sempit dan track panjang terbobot lebih berat.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)


def equal_error_rate(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Equal error rate (dicatat di metrik validasi saat training)."""
    from sklearn.metrics import roc_curve

    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, prob)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def track_metrics(df: pd.DataFrame) -> dict:
    y, p, yh = df.y_true.to_numpy(), df.prob.to_numpy(), df.y_pred.to_numpy()
    two = len(np.unique(y)) == 2
    tn, fp, fn, tp = (confusion_matrix(y, yh, labels=[0, 1]).ravel()
                      if two else (0, 0, 0, 0))
    return {
        "n_tracks": int(len(df)),
        "prevalence_ai": float(y.mean()),
        "majority_baseline": float(max(y.mean(), 1 - y.mean())),
        "accuracy": float((y == yh).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, yh)),
        "sensitivity_recall_ai": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity_recall_real": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision_ai": float(precision_score(y, yh, zero_division=0)),
        "recall_ai": float(recall_score(y, yh, zero_division=0)),
        "f1_ai": float(f1_score(y, yh, zero_division=0)),
        "macro_f1": float(f1_score(y, yh, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if two else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if two else float("nan"),
        "eer": equal_error_rate(y, p),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
