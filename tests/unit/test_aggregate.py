import numpy as np
import pandas as pd
import pytest
from ml.config.schema import AggregationConfig, FeatureConfig
from ml.evaluation.aggregator import aggregate_probs, dispersion, to_track_level
from ml.features.aggregate import aggregate, aggregated_feature_names


def test_feature_order_is_stable():
    """XGBoost memetakan kolom by POSISI -- pergeseran satu posisi = omong
    kosong tanpa error."""
    f = FeatureConfig()
    names = aggregated_feature_names(f)
    assert len(names) == 31 == len(set(names)) == f.n_features
    assert aggregated_feature_names(f) == names
    assert names[0] == "dmfcc1__mean" and names[11] == "dmfcc12__mean"
    assert names[12] == "dmfcc1__std"
    assert names[24:28] == ["centroid__iqr", "spread__iqr", "rolloff__iqr", "flux__iqr"]
    assert names[28:] == ["irregularity__mean", "irregularity__std", "lat"]


def test_iqr_dihitung_benar():
    f = FeatureConfig()
    frames = np.zeros((101, f.n_frame_features))
    frames[:, 12] = np.arange(101)              # kolom centroid: 0..100
    v = aggregate(frames, f, lat=-1.0)
    names = aggregated_feature_names(f)
    assert v[names.index("centroid__iqr")] == pytest.approx(50.0)
    assert v[names.index("lat")] == pytest.approx(-1.0)


def test_aggregate_shape_and_no_nan():
    f = FeatureConfig()
    frames = np.random.default_rng(0).normal(size=(80, f.n_frame_features))
    frames[3, 2] = np.nan
    v = aggregate(frames, f, lat=-0.5)
    assert v.shape == (31,) and np.isfinite(v).all()


def test_aggregate_menolak_jumlah_kolom_salah():
    f = FeatureConfig()
    with pytest.raises(ValueError, match="kolom"):
        aggregate(np.zeros((10, 11)), f, lat=0.0)


def test_mean_probability_aggregation():
    cfg = AggregationConfig(method="mean_prob", threshold=0.5)
    assert aggregate_probs(np.array([0.91, 0.84, 0.41, 0.88]), cfg) == pytest.approx(0.76)


def test_dispersion_flags_disagreement():
    """Segmen yang saling bertentangan = confidence rendah, meskipun mean ekstrem."""
    assert dispersion(np.array([0.99, 0.99, 0.99, 0.99])) < 0.01
    assert dispersion(np.array([0.99, 0.01, 0.99, 0.01])) > 0.4


def test_track_level_collapses_segments():
    seg = pd.DataFrame({
        "unique_id": ["A"] * 4 + ["B"] * 4,
        "prob": [0.9, 0.8, 0.4, 0.9, 0.1, 0.2, 0.1, 0.05],
        "y_true": [1] * 4 + [0] * 4,
        "group_id": ["g1"] * 8, "generator_family": ["suno_family"] * 8,
        "conditioning": ["TTA"] * 8,
    })
    trk = to_track_level(seg, AggregationConfig())
    assert len(trk) == 2 and (trk.n_segments == 4).all()
    assert trk.set_index("unique_id").loc["A", "y_pred"] == 1
