"""Dataset PyTorch untuk cabang ResNet-18: membaca log-mel yang SUDAH dihitung.

log-mel dibuat oleh scripts/06d_proses_fitur_mel.py dengan
ml.preprocessing.spectral.log_mel -- fungsi yang sama yang dipakai inference --
dari segmen audio yang sama dengan fitur XGBoost. Satu entri dataset = satu
segmen 5 detik; jumlah segmen per lagu konstan (n_segments).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from ml.config.schema import MelConfig, PreprocessConfig
from ml.preprocessing.spectral import to_three_channel


def resolve_path(nilai: str, root: str | Path) -> Path:
    """Path gaya Windows di CSV (backslash, relatif) -> Path yang benar di OS mana pun."""
    p = Path(str(nilai).replace("\\", "/"))
    return p if p.is_absolute() else Path(root) / p


class MelNpyDataset(Dataset):
    """`manifest` wajib punya kolom: mel_path, label, unique_id."""

    def __init__(self, manifest: pd.DataFrame, pcfg: PreprocessConfig, mcfg: MelConfig,
                 norm_mean: float = 0.0, norm_std: float = 1.0, project_root: str = "."):
        kurang = [c for c in ("mel_path", "label", "unique_id") if c not in manifest.columns]
        if kurang:
            raise KeyError(f"Manifest kehilangan kolom {kurang}.")
        self.df = manifest.reset_index(drop=True)
        self.df["mel_path"] = [str(resolve_path(p, project_root)) for p in self.df.mel_path]
        self.pcfg, self.mcfg = pcfg, mcfg
        self.mean, self.std = norm_mean, norm_std
        self.index = [(i, s) for i in range(len(self.df)) for s in range(pcfg.n_segments)]

    def __len__(self) -> int:
        return len(self.index)

    def spektrogram(self, row_i: int, seg_i: int) -> np.ndarray:
        mel = np.load(self.df.iloc[row_i].mel_path, mmap_mode="r")
        if mel.shape[0] != self.pcfg.n_segments or mel.shape[1] != self.mcfg.n_mels:
            raise ValueError(f"{self.df.iloc[row_i].unique_id}: bentuk log-mel {mel.shape} "
                             f"tidak cocok dengan config ({self.pcfg.n_segments}, {self.mcfg.n_mels}, T).")
        return np.asarray(mel[seg_i], dtype=np.float32)

    def __getitem__(self, k: int):
        row_i, seg_i = self.index[k]
        row = self.df.iloc[row_i]
        x = to_three_channel(self.spektrogram(row_i, seg_i), self.mean, self.std)
        return x, np.float32(row.label == "ai"), row.unique_id


def compute_norm_stats(ds: MelNpyDataset, max_items: int = 512) -> tuple[float, float]:
    """Statistik normalisasi HANYA dari data latih (Kapoor & Narayanan 2023, L1.2).

    Pemanggil WAJIB memberi `ds` yang isinya hanya fold latih.
    """
    rng = np.random.default_rng(0)
    picks = rng.choice(len(ds), size=min(max_items, len(ds)), replace=False)
    vals = [ds.spektrogram(*ds.index[k]) for k in picks]
    if not vals:
        return 0.0, 1.0
    arr = np.concatenate([v.ravel() for v in vals])
    return float(arr.mean()), float(arr.std())
