"""Agregasi prediksi SEGMEN -> TRACK. Dipakai bersama evaluation & inference."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config.schema import AggregationConfig


def aggregate_probs(probs: np.ndarray, cfg: AggregationConfig) -> float:
    """Mean probability sebagai metode primer.

    Hershey et al. (ICASSP 2017) menyelidiki beberapa model penggabung yang
    lebih kompleks dan menemukan "simple averaging of single-frame CNN
    classification outputs performed nearly as well". Pada dataset 133 artis,
    menambah kompleksitas agregasi adalah cara mudah untuk overfit.
    """
    p = np.asarray(probs, dtype=float)
    if p.size == 0:
        raise ValueError("Tidak ada probabilitas segmen untuk diagregasi")
    if cfg.method == "mean_prob":
        return float(p.mean())
    if cfg.method == "median_prob":
        return float(np.median(p))
    if cfg.method == "majority_vote":
        return float((p >= cfg.segment_threshold).mean())
    raise ValueError(f"Metode agregasi tidak dikenal: {cfg.method}")


def dispersion(probs: np.ndarray) -> float:
    """Simpangan baku antar segmen -- dasar `confidence_band` di API.

    Afchar et al. menunjukkan prediksi menumpuk di 0 dan 1, sehingga
    'confidence 97%' bisa menyesatkan. Segmen yang saling bertentangan =
    confidence rendah, meskipun rata-ratanya ekstrem.
    """
    p = np.asarray(probs, dtype=float)
    return float(p.std()) if p.size > 1 else 0.0


def to_track_level(seg_df: pd.DataFrame, cfg: AggregationConfig,
                   track_col: str = "unique_id", prob_col: str = "prob",
                   label_col: str = "y_true") -> pd.DataFrame:
    """Ringkas prediksi segment-level jadi satu baris per track."""
    rows = []
    for tid, g in seg_df.groupby(track_col, sort=False):
        p = g[prob_col].to_numpy()
        rows.append({
            track_col: tid,
            "prob": aggregate_probs(p, cfg),
            "dispersion": dispersion(p),
            "n_segments": len(p),
            label_col: int(g[label_col].iloc[0]),
            "group_id": g.group_id.iloc[0] if "group_id" in g else None,
            "generator_family": g.generator_family.iloc[0] if "generator_family" in g else None,
            "conditioning": g.conditioning.iloc[0] if "conditioning" in g else None,
        })
    out = pd.DataFrame(rows)
    out["y_pred"] = (out.prob >= cfg.track_threshold).astype(int)
    return out


def select_threshold(val_df: pd.DataFrame, objective: str = "macro_f1") -> float:
    """Pilih TRACK threshold di VALIDASI. Memilihnya di test = leakage.

    Catatan skala: untuk method="majority_vote", kolom `prob` berisi FRAKSI
    segmen yang memberi suara "ai", bukan probabilitas. Fungsi ini tetap benar
    (ia mencari titik potong optimal pada skor track apa pun), tapi angka yang
    dihasilkan TIDAK sebanding dengan threshold pada method="mean_prob".
    Laporkan keduanya terpisah.
    """
    from sklearn.metrics import balanced_accuracy_score, f1_score

    y, p = val_df.y_true.to_numpy(), val_df.prob.to_numpy()
    grid = np.linspace(0.01, 0.99, 197)
    if objective == "macro_f1":
        score = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in grid]
    elif objective == "balanced_accuracy":
        score = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in grid]
    else:
        raise ValueError(objective)
    return float(grid[int(np.argmax(score))])
