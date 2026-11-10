"""Agregasi -> satu vektor per segmen.

Berbeda dari proyek asli, statistik TIDAK seragam untuk semua fitur:

  dmfcc*        mean, std      texture window Tzanetakis & Cook (2002)
  spektral(4)   IQR            p75 - p25: sebaran robust terhadap outlier
                               (frame transien/hening tidak mendominasi
                               seperti pada std atau range)
  irregularity  mean, std
  lat           skalar per segmen, tanpa agregasi
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ml.config.schema import FeatureConfig
from ml.features.frame import SPECTRAL, feature_names

_AGG = {
    "mean": lambda a: np.nanmean(a, axis=0),
    "std": lambda a: np.nanstd(a, axis=0),
    "median": lambda a: np.nanmedian(a, axis=0),
    "iqr": lambda a: np.nanpercentile(a, 75, axis=0) - np.nanpercentile(a, 25, axis=0),
    "p05": lambda a: np.nanpercentile(a, 5, axis=0),
    "p95": lambda a: np.nanpercentile(a, 95, axis=0),
}


def _groups(fcfg: FeatureConfig) -> list[tuple[list[int], list[str], Sequence]]:
    base = feature_names(fcfg)
    d = fcfg.n_dmfcc
    return [
        (list(range(d)), base[:d], fcfg.dmfcc_aggregations),
        (list(range(d, d + len(SPECTRAL))), list(SPECTRAL), fcfg.spectral_aggregations),
        ([d + len(SPECTRAL)], ["irregularity"], fcfg.irregularity_aggregations),
    ]


def aggregated_feature_names(fcfg: FeatureConfig) -> list[str]:
    """URUTAN NAMA FITUR ITU KRITIS -- XGBoost memetakan kolom by POSISI.
    Daftar ini disimpan ke artifact dan divalidasi ulang saat inference."""
    names: list[str] = []
    for _, cols, aggs in _groups(fcfg):
        names += [f"{n}__{a}" for a in aggs for n in cols]
    return names + ["lat"]


def aggregate(frames: np.ndarray, fcfg: FeatureConfig, lat: float) -> np.ndarray:
    """(n_frames, n_frame_features) + LAT -> (n_features,)"""
    if frames.ndim != 2 or frames.shape[0] == 0:
        raise ValueError(f"frames harus (n_frames, n_feat) tidak kosong, dapat {frames.shape}")
    if frames.shape[1] != fcfg.n_frame_features:
        raise ValueError(f"frames punya {frames.shape[1]} kolom, "
                         f"FeatureConfig mengharapkan {fcfg.n_frame_features}")
    parts = []
    with np.errstate(all="ignore"):
        for idx, _, aggs in _groups(fcfg):
            for a in aggs:
                if a not in _AGG:
                    raise ValueError(f"Agregasi tidak dikenal: {a}")
                parts.append(np.atleast_1d(_AGG[a](frames[:, idx])))
    parts.append(np.array([lat]))
    return np.nan_to_num(np.concatenate(parts), nan=0.0,
                         posinf=0.0, neginf=0.0).astype(np.float32)


def segment_features(y: np.ndarray, cfg, fcfg: FeatureConfig) -> np.ndarray:
    """Satu segmen waveform -> (n_features,). STFT dihitung sekali."""
    from ml.features.frame import _stft_mag, extract_frame_features, log_attack_time

    S = _stft_mag(y, cfg)
    return aggregate(extract_frame_features(y, cfg, fcfg, S=S), fcfg,
                     log_attack_time(S, cfg, fcfg))


def segment_feature_matrix(segments: np.ndarray, cfg, fcfg: FeatureConfig) -> np.ndarray:
    """(n_segments, samples) -> (n_segments, n_features)"""
    return np.stack([segment_features(seg, cfg, fcfg) for seg in segments])
