"""Predictor harus jalan tanpa artifact ResNet, dan memakai ambang MILIK
masing-masing model.

Dua regresi yang dijaga berkas ini:

1. Sebelumnya `resnet_dir` wajib diisi, sehingga aplikasi web tidak dapat
   dijalankan sebelum ResNet selesai dilatih.

2. Sebelumnya seluruh ambang dibaca dari artifact XGBoost lalu dipakai untuk
   KEDUA model. Ambang dipilih di validasi masing-masing model dan nilainya
   berbeda jauh (0,900 vs 0,420 pada dua sel eksperimen), jadi ResNet akan
   diberi label dengan ambang yang salah -- tanpa error apa pun.
"""
import json

import numpy as np
import pytest

from ml.config.schema import FeatureConfig, PreprocessConfig, XGBoostConfig
from ml.features.aggregate import aggregated_feature_names


def _artifact(d, track_threshold: float, versi: str):
    """Artifact XGBoost minimal yang cukup untuk dimuat Predictor."""
    d.mkdir(parents=True, exist_ok=True)
    fcfg = FeatureConfig()
    tulis = lambda n, o: (d / n).write_text(json.dumps(o), encoding="utf-8")
    tulis("preprocess_config.json", PreprocessConfig(lowpass_hz=3054).model_dump(mode="json"))
    tulis("feature_config.json", fcfg.model_dump(mode="json"))
    tulis("feature_order.json", aggregated_feature_names(fcfg))
    tulis("model_config.json", XGBoostConfig().model_dump(mode="json"))
    tulis("aggregation.json", {"method": "mean_prob", "segment_threshold": 0.5,
                               "track_threshold": track_threshold})
    tulis("label_map.json", {"0": "real", "1": "ai"})
    tulis("lineage.json", {"model_version": versi})
    return d


@pytest.fixture
def stub_xgb(monkeypatch):
    import ml.models.xgboost_model as xm
    from ml.inference.artifact import load_json

    class Stub:
        def __init__(self, names):
            self.feature_names = list(names)

        @classmethod
        def load(cls, d, cfg):
            return cls(load_json(d, "feature_order.json"))

        def predict_proba(self, X):
            return np.full(X.shape[0], 0.87, dtype=float)

    monkeypatch.setattr(xm, "XGBoostDetector", Stub)


def test_jalan_tanpa_artifact_resnet(tmp_path, stub_xgb):
    from ml.inference.predictor import Predictor

    p = Predictor(_artifact(tmp_path / "xgb", 0.900, "cw_off"))
    assert p.model_names == ["xgboost"]
    assert p.resnet is None
    assert p.mcfg is None
    assert set(p.aggs) == {"xgboost"}


def test_ambang_diambil_dari_artifact_bukan_default(tmp_path, stub_xgb):
    """0,900 dan 0,420 keduanya jauh dari default 0,5 -- kalau default yang
    terpakai, test ini gagal."""
    from ml.inference.predictor import Predictor

    for thr in (0.900, 0.420):
        p = Predictor(_artifact(tmp_path / f"xgb_{thr}", thr, "v"))
        assert p.aggs["xgboost"].track_threshold == pytest.approx(thr)


def test_label_memakai_ambang_model_itu(tmp_path, stub_xgb, monkeypatch):
    """Probabilitas 0,87 harus 'real' pada ambang 0,900 dan 'ai' pada 0,420.
    Angka yang sama, keputusan berlawanan -- itulah kenapa ambang wajib ikut
    tersimpan di riwayat."""
    import ml.inference.predictor as pm
    from ml.inference.predictor import Predictor

    for thr, harapan in ((0.900, "real"), (0.420, "ai")):
        p = Predictor(_artifact(tmp_path / f"a_{thr}", thr, "v"))
        segs = np.zeros((4, p.pcfg.segment_samples), dtype=np.float32)
        monkeypatch.setattr(pm, "load_and_normalize", lambda path, cfg: segs.reshape(-1))
        m = p.predict("apa_saja.mp3")["models"]["xgboost"]
        assert m["label"] == harapan
        assert m["threshold_used"] == pytest.approx(thr)


def test_hasil_membawa_ambangnya_sendiri(tmp_path, stub_xgb, monkeypatch):
    """threshold_used harus ada di tiap hasil model, bukan di level meta."""
    import ml.inference.predictor as pm
    from ml.inference.predictor import Predictor

    p = Predictor(_artifact(tmp_path / "x", 0.75, "v"))
    segs = np.zeros((4, p.pcfg.segment_samples), dtype=np.float32)
    monkeypatch.setattr(pm, "load_and_normalize", lambda path, cfg: segs.reshape(-1))
    r = p.predict("x.mp3")
    assert "threshold_used" not in r
    assert r["models"]["xgboost"]["threshold_used"] == pytest.approx(0.75)


# ---- pemilihan model + akurasi untuk UI ------------------------------------

def _siap_prediksi(p, monkeypatch):
    import ml.inference.predictor as pm
    segs = np.zeros((4, p.pcfg.segment_samples), dtype=np.float32)
    monkeypatch.setattr(pm, "load_and_normalize", lambda path, cfg: segs.reshape(-1))


def test_models_none_menjalankan_semua_yang_dimuat(tmp_path, stub_xgb, monkeypatch):
    from ml.inference.predictor import Predictor

    p = Predictor(_artifact(tmp_path / "x", 0.5, "v"))
    _siap_prediksi(p, monkeypatch)
    assert set(p.predict("x.mp3")["models"]) == {"xgboost"}
    assert set(p.predict("x.mp3", ["xgboost"])["models"]) == {"xgboost"}


def test_model_tak_dikenal_ditolak_bukan_diabaikan(tmp_path, stub_xgb, monkeypatch):
    """resnet18 tidak dimuat di sini: memintanya harus gagal terang-terangan,
    bukan diam-diam jatuh ke XGBoost."""
    from ml.inference.predictor import Predictor

    p = Predictor(_artifact(tmp_path / "x", 0.5, "v"))
    _siap_prediksi(p, monkeypatch)
    for salah in (["resnet18"], ["tidak_ada"], []):
        with pytest.raises(ValueError, match="Model tidak dikenal"):
            p.predict("x.mp3", salah)


def test_akurasi_dibaca_dari_metrics_json(tmp_path, stub_xgb):
    from ml.inference.predictor import Predictor

    d = _artifact(tmp_path / "x", 0.5, "v")
    assert Predictor(d).accuracies == {"xgboost": None}      # belum ada metrics.json

    (d / "metrics.json").write_text(
        json.dumps({"uji_track": {"accuracy": 0.7323}}), encoding="utf-8")
    assert Predictor(d).accuracies["xgboost"] == pytest.approx(0.7323)

    (d / "metrics.json").write_text(json.dumps({"lain": 1}), encoding="utf-8")
    assert Predictor(d).accuracies == {"xgboost": None}      # bentuk tak dikenal
