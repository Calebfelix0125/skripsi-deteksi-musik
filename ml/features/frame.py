"""Fitur akustik untuk cabang XGBoost -- eksperimen dMFCC + IQR spektral.

Fitur FRAME-level (satu nilai per frame STFT, hop 10 ms):
  dmfcc1..dmfcc12   delta MFCC c1..c12 (c0 dibuang)
  centroid          pusat massa spektrum magnitudo            [Hz]
  spread            simpangan baku spektrum di sekitar centroid [Hz]
                    (= spectral bandwidth p=2 di librosa)
  rolloff           frekuensi di bawahnya 85% energi magnitudo [Hz]
  flux              ||S_t - S_{t-1}||_2 (magnitudo)
  irregularity      Jensen (1999): sum_k (a_k - a_{k+1})^2 / sum_k a_k^2

Fitur SEGMEN-level (satu nilai per segmen 5 detik):
  lat               log attack time, log10(t_90% - t_20%) pada envelope RMS

Semua fitur spektral dihitung dari SATU STFT bersama (n_fft 1024, hop 320)
supaya identik di jalur training dan inference.
"""
from __future__ import annotations

import numpy as np

from ml.config.schema import FeatureConfig, PreprocessConfig

SPECTRAL = ("centroid", "spread", "rolloff", "flux")
_EPS = 1e-12


def feature_names(fcfg: FeatureConfig) -> list[str]:
    """Nama kolom FRAME-level, urutan = kolom keluaran extract_frame_features."""
    first = 1 if fcfg.drop_c0 else 0
    names = [f"dmfcc{i}" for i in range(first, first + fcfg.n_dmfcc)]
    return names + list(SPECTRAL) + ["irregularity"]


def _stft_mag(y: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    import librosa

    return np.abs(librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                               win_length=cfg.win_length, window=cfg.window,
                               center=cfg.center))


def delta_mfcc(S: np.ndarray, cfg: PreprocessConfig, fcfg: FeatureConfig) -> np.ndarray:
    """-> (n_dmfcc, n_frames)."""
    import librosa

    mel = librosa.feature.melspectrogram(S=S ** 2, sr=cfg.sample_rate,
                                         n_mels=fcfg.mfcc_n_mels, fmin=fcfg.mfcc_fmin,
                                         fmax=cfg.lowpass_hz or cfg.sample_rate / 2)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=fcfg.n_mfcc)
    if fcfg.drop_c0:
        mfcc = mfcc[1:]
    width = min(fcfg.delta_width, (mfcc.shape[1] - 1) // 2 * 2 + 1)
    return librosa.feature.delta(mfcc, width=max(width, 3), mode="interp")

"""Jensen (1999) per frame -> (n_frames,). Frame hening -> 0."""

def spectral_irregularity(S: np.ndarray) -> np.ndarray:
    num = np.sum(np.diff(S, axis=0) ** 2, axis=0)
    den = np.sum(S ** 2, axis=0)
    return np.where(den > _EPS, num / np.maximum(den, _EPS), 0.0)

"""L2 selisih magnitudo antar-frame. Frame pertama = 0 (tidak ada pendahulu)."""

def spectral_flux(S: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(np.diff(S, axis=1, prepend=S[:, :1]) ** 2, axis=0))


"""log10 waktu (detik) dari envelope pertama kali >= 20% maks sampai
pertama kali >= 90% maks. Definisi Peeters (2004) / Essentia LogAttackTime.

Durasi diberi batas bawah satu hop (10 ms) supaya log10 terdefinisi;
segmen hening total -> LAT minimum.
"""

def log_attack_time(S: np.ndarray, cfg: PreprocessConfig, fcfg: FeatureConfig) -> float:
    import librosa

    env = librosa.feature.rms(S=S, frame_length=cfg.n_fft)[0]
    hop_s = cfg.hop_length / cfg.sample_rate
    peak = float(env.max()) if env.size else 0.0
    if peak <= _EPS:
        return float(np.log10(hop_s))
    start = int(np.argmax(env >= fcfg.lat_start_threshold * peak))
    stop = int(np.argmax(env >= fcfg.lat_stop_threshold * peak))
    return float(np.log10(max((stop - start) * hop_s, hop_s)))


def extract_frame_features(y: np.ndarray, cfg: PreprocessConfig,
                           fcfg: FeatureConfig, S: np.ndarray | None = None) -> np.ndarray:
    """-> (n_frames, n_frame_features), kolom sesuai feature_names()."""
    import librosa

    if S is None:
        S = _stft_mag(y, cfg)
    sr = cfg.sample_rate
    blocks = [
        delta_mfcc(S, cfg, fcfg),
        librosa.feature.spectral_centroid(S=S, sr=sr),
        librosa.feature.spectral_bandwidth(S=S, sr=sr, p=2),
        librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=fcfg.rolloff_percent),
        spectral_flux(S)[None, :],
        spectral_irregularity(S)[None, :],
    ]
    n = min(b.shape[1] for b in blocks)
    return np.vstack([b[:, :n] for b in blocks]).T.astype(np.float32)
