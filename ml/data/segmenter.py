"""Crop window tetap + segmentasi dengan JUMLAH SEGMEN KONSTAN.

Ini kontrol shortcut yang paling penting di pipeline. Kalau jumlah segmen
per track dibiarkan bervariasi mengikuti durasi, maka shortcut durasi
(70,5% akurasi atribusi generator dari satu skalar pada data mentah)
muncul kembali di tahap agregasi track-level.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ml.config.schema import PreprocessConfig


@dataclass(frozen=True)
class Segment:
    index: int
    start_sample: int
    end_sample: int

    """Ambil window `window_sec` dari TITIK TENGAH, lalu potong jadi
    `n_segments` segmen non-overlap berukuran sama.

    Titik tengah dipilih agar intro/outro (yang sering senyap atau fade)
    tidak mendominasi -- silence adalah shortcut terdokumentasi
    (Müller et al. 2021: 85% akurasi hanya dari durasi leading silence).
    """

def segment_offsets(n_samples: int, cfg: PreprocessConfig) -> list[Segment]:

    win = int(round(cfg.window_sec * cfg.sample_rate))
    if n_samples < win:
        return []
    start = (n_samples - win) // 2
    seg = cfg.segment_samples
    return [
        Segment(i, start + i * seg, start + (i + 1) * seg)
        for i in range(cfg.n_segments)
    ]

    """-> array (n_segments, segment_samples). Kosong jika audio terlalu pendek.

    TIDAK ADA zero-padding: kalau audio lebih pendek dari window, track-nya
    dikeluarkan. Padding menciptakan silence buatan, dan silence adalah shortcut.
    """

def segment_audio(y: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    offs = segment_offsets(len(y), cfg)
    if not offs:
        return np.empty((0, cfg.segment_samples), dtype=np.float32)
    return np.stack([y[s.start_sample:s.end_sample] for s in offs]).astype(np.float32)
