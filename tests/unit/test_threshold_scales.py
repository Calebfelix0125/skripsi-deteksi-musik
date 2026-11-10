"""segment_threshold dan track_threshold beroperasi pada SKALA BERBEDA.

Pada majority_vote, skor track adalah FRAKSI segmen (bukan probabilitas),
jadi memakai satu angka untuk keduanya adalah kesalahan kategori.
"""
import numpy as np
import pandas as pd
import pytest
from ml.config.schema import AggregationConfig
from ml.evaluation.aggregator import aggregate_probs, to_track_level

PROBS = np.array([0.9, 0.9, 0.4, 0.4])


def _seg():
    return pd.DataFrame({
        "unique_id": ["A"] * 4, "prob": PROBS, "y_true": [1] * 4,
        "group_id": ["g"] * 4, "generator_family": ["suno_family"] * 4,
        "conditioning": ["TTA"] * 4,
    })


def test_two_thresholds_are_independent():
    cfg = AggregationConfig(method="majority_vote", segment_threshold=0.8,
                            track_threshold=0.6)
    assert cfg.segment_threshold != cfg.track_threshold
    assert cfg.threshold == cfg.track_threshold      # alias baca-saja


def test_segment_threshold_only_affects_majority_vote():
    lo = AggregationConfig(method="majority_vote", segment_threshold=0.3)
    hi = AggregationConfig(method="majority_vote", segment_threshold=0.8)
    assert aggregate_probs(PROBS, lo) == 1.0     # keempat segmen lolos 0.3
    assert aggregate_probs(PROBS, hi) == 0.5     # hanya dua yang lolos 0.8

    m = AggregationConfig(method="mean_prob", segment_threshold=0.8)
    assert aggregate_probs(PROBS, m) == aggregate_probs(
        PROBS, AggregationConfig(method="mean_prob", segment_threshold=0.3))


def test_track_threshold_decides_final_label():
    strict = to_track_level(_seg(), AggregationConfig(track_threshold=0.7))
    loose = to_track_level(_seg(), AggregationConfig(track_threshold=0.6))
    assert strict.y_pred.iloc[0] == 0 and loose.y_pred.iloc[0] == 1


# --- regresi: threshold yang dipilih di validasi HARUS sampai ke artifact ----
# Sebelum perbaikan ini, AggregationConfig(threshold=0.83) diterima diam-diam
# lalu dibuang -- `threshold` hanya property baca-saja, bukan field. Akibatnya
# scripts/09 memilih threshold, mencetaknya, tapi artifact dan metrik validasi
# tetap memakai 0.5. Tidak ada error. Test ini yang menjaganya.

def test_alias_threshold_benar_benar_dipakai():
    cfg = AggregationConfig(method="mean_prob", threshold=0.83)
    assert cfg.track_threshold == 0.83
    assert cfg.threshold == 0.83
    assert cfg.model_dump()["track_threshold"] == 0.83


def test_salah_ketik_nama_ambang_diangkat_sebagai_galat():
    with pytest.raises(Exception):
        AggregationConfig(method="mean_prob", tresholdd=0.9)


def test_dua_nama_ambang_yang_bentrok_ditolak():
    with pytest.raises(Exception):
        AggregationConfig(threshold=0.8, track_threshold=0.6)


def test_dua_nama_ambang_yang_sama_diterima():
    assert AggregationConfig(threshold=0.7, track_threshold=0.7).track_threshold == 0.7
