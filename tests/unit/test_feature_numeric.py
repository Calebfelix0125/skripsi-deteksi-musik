"""Verifikasi numerik fitur eksperimen dMFCC + IQR spektral -- butuh librosa."""
import numpy as np
import pytest
from ml.config.schema import FeatureConfig, MelConfig, PreprocessConfig

librosa = pytest.importorskip("librosa")

from ml.features.aggregate import (aggregate, aggregated_feature_names,  # noqa: E402
                                   segment_features)
from ml.features.frame import (_stft_mag, extract_frame_features,        # noqa: E402
                               feature_names, log_attack_time, spectral_irregularity)
from ml.preprocessing.spectral import log_mel                            # noqa: E402

CFG = PreprocessConfig(lowpass_hz=15000)
FCFG = FeatureConfig()
SR = CFG.sample_rate


def _tone(hz: float, env: np.ndarray | None = None) -> np.ndarray:
    t = np.arange(CFG.segment_samples) / SR
    y = 0.3 * np.sin(2 * np.pi * hz * t)
    return (y * env if env is not None else y).astype(np.float32)


def test_shapes_and_finiteness():
    fr = extract_frame_features(_tone(440), CFG, FCFG)
    assert fr.shape == (CFG.frames_per_segment, 17)
    v = segment_features(_tone(440), CFG, FCFG)
    assert v.shape == (31,) and np.isfinite(v).all()
    assert len(aggregated_feature_names(FCFG)) == 31 == FCFG.n_features


@pytest.mark.parametrize("hz", [220.0, 1000.0, 4000.0])
def test_centroid_tracks_signal_content(hz):
    fr = extract_frame_features(_tone(hz), CFG, FCFG)
    c = fr[:, feature_names(FCFG).index("centroid")].mean()
    assert abs(c - hz) / hz < 0.15


def test_spread_tone_lebih_sempit_dari_noise():
    noise = np.random.default_rng(0).normal(0, 0.1, CFG.segment_samples).astype(np.float32)
    i = feature_names(FCFG).index("spread")
    assert (extract_frame_features(_tone(1000), CFG, FCFG)[:, i].mean()
            < extract_frame_features(noise, CFG, FCFG)[:, i].mean() / 5)


def test_irregularity_nilai_teoretis():
    """Spektrum rata -> 0; spektrum selang-seling 1,0,1,0 -> (N-1)/(N/2) ~ 2."""
    flat = np.ones((512, 3))
    alt = np.tile(np.array([1.0, 0.0] * 256)[:, None], (1, 3))
    assert np.allclose(spectral_irregularity(flat), 0.0)
    assert np.allclose(spectral_irregularity(alt), 511 / 256)
    assert np.allclose(spectral_irregularity(np.zeros((512, 3))), 0.0)  # hening


def test_log_attack_time_ramp_linear():
    """Hening 0,5 s, ramp linier 1 s, lalu datar. Envelope 20% -> 90% dicapai
    pada 0,2 s -> 0,9 s dari awal ramp: LAT = log10(0,7) = -0,155."""
    t = np.arange(CFG.segment_samples) / SR
    env = np.clip(t - 0.5, 0, 1.0)
    y = _tone(440, env)
    lat = log_attack_time(_stft_mag(y, CFG), CFG, FCFG)
    assert lat == pytest.approx(np.log10(0.7), abs=0.03)


def test_log_attack_time_nada_tetap_dan_hening():
    assert log_attack_time(_stft_mag(_tone(440), CFG), CFG, FCFG) <= np.log10(0.05)
    zero = np.zeros(CFG.segment_samples, dtype=np.float32)
    assert log_attack_time(_stft_mag(zero, CFG), CFG, FCFG) == pytest.approx(-2.0, abs=1e-6)


def test_delta_mfcc_nol_pada_sinyal_stasioner():
    fr = extract_frame_features(_tone(440), CFG, FCFG)
    d = fr[20:-20, :FCFG.n_dmfcc]          # abaikan tepi (padding STFT)
    assert np.abs(d).mean() < 0.05


def test_log_mel_shape_matches_config():
    S = log_mel(_tone(440), CFG, MelConfig())
    assert S.shape == (128, CFG.frames_per_segment)
