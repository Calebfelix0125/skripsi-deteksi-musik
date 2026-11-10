"""STFT dan log-mel spectrogram. Dipakai training DAN inference."""
from __future__ import annotations

import numpy as np

from ml.config.schema import MelConfig, PreprocessConfig


def stft_magnitude(y: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    import librosa

    return np.abs(librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                               win_length=cfg.win_length, window=cfg.window,
                               center=cfg.center))


def log_mel(y: np.ndarray, cfg: PreprocessConfig, mel: MelConfig) -> np.ndarray:
    """-> (n_mels, n_frames) dalam dB.

    Choi et al. (EUSIPCO 2018): dari semua langkah preprocessing yang lazim,
    hanya kompresi magnitudo (log) yang benar-benar penting. Jadi jangan
    menambah langkah lain tanpa alasan.

    fmax diselaraskan dengan lowpass_hz supaya mel-bin di atas cutoff tidak
    berisi energi nol yang membentuk pola khas per generator.
    """
    import librosa

    fmax = mel.fmax if mel.fmax is not None else (cfg.lowpass_hz or cfg.sample_rate / 2)
    
    S = librosa.feature.melspectrogram(
        y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
        win_length=cfg.win_length, window=cfg.window, center=cfg.center,
        n_mels=mel.n_mels, fmin=mel.fmin, fmax=fmax, power=mel.power,
    )
    if mel.log_scale:
        S = librosa.power_to_db(S, ref=np.max, top_db=mel.top_db)
    return S.astype(np.float32)


def to_three_channel(spec: np.ndarray, mean: float, std: float) -> np.ndarray:
    """(n_mels, T) -> (3, n_mels, T), dinormalisasi dengan statistik TRAINING.

    TANPA resize ke 224x224. Resize akan mendistorsi rasio waktu-frekuensi;
    ResNet-18 torchvision punya AdaptiveAvgPool2d sehingga menerima ukuran bebas.
    Karena jumlah segmen dan panjang segmen konstan, ukuran input juga konstan.
    """
    x = (spec - mean) / (std + 1e-8)
    return np.repeat(x[None, :, :], 3, axis=0).astype(np.float32)
