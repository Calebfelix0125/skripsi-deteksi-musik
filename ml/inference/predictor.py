"""INFERENCE ENGINE.

Kontrak training-inference:
    TRAINING   raw audio -> load_and_normalize -> segment -> features/mel -> model
    INFERENCE  upload    -> load_and_normalize -> segment -> features/mel -> model
                              ^ FUNGSI YANG SAMA, config DARI ARTIFACT

Yang DILARANG di sini: fitting scaler, feature selection, tuning, training,
dan evaluasi test. `ml.inference` tidak boleh meng-import `ml.training`
(ditegakkan oleh tests/unit/test_imports.py).
"""
from __future__ import annotations

import time
from pathlib import Path

# Windows: torch HARUS dimuat sebelum pandas/sklearn/xgboost. sklearn dan
# pyarrow (lewat pandas) membawa msvcp140.dll versi lama; kalau DLL itu
# termuat duluan, c10.dll milik torch ikut memakainya dan gagal dengan
# WinError 1114 (diverifikasi: torch 2.14 CPU, msvcp140 sklearn 14.32).
# ImportError: torch tidak terpasang (cabang XGBoost saja). OSError: proses
# ini sudah memuat DLL lama lebih dulu (mis. pytest). Keduanya diabaikan di
# sini supaya cabang XGBoost tetap jalan; kalau ResNet dipakai, import torch
# di ResNetDetector.load gagal lagi dengan error yang sama -- tetap fail loud.
try:
    import torch  # noqa: F401
except (ImportError, OSError):
    pass

import numpy as np

from ml.config.schema import (
    AggregationConfig, FeatureConfig, MelConfig, PreprocessConfig,
    ResNetConfig, XGBoostConfig,
)
from ml.data.segmenter import segment_audio
from ml.evaluation.aggregator import aggregate_probs, dispersion
from ml.features.aggregate import aggregated_feature_names, segment_feature_matrix
from ml.inference.artifact import assert_compatible, load_json
from ml.preprocessing.audio import load_and_normalize
from ml.preprocessing.spectral import log_mel, to_three_channel


def _akurasi_uji(artifact_dir: Path) -> float | None:
    """Akurasi data uji (per lagu) yang DICATAT saat evaluasi, dibaca dari
    metrics.json artifact. Tidak ada evaluasi yang dijalankan di sini.

    None kalau berkasnya tidak ada / bentuknya lain -- angka ini hanya untuk
    ditampilkan di UI, jadi ketiadaannya tidak boleh menggagalkan startup.
    """
    try:
        return float(load_json(artifact_dir, "metrics.json")["uji_track"]["accuracy"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def confidence_band(dispersion_value: float) -> str:
    """Berbasis DISPERSI antar segmen, bukan nilai rata-rata.

    Afchar et al. menunjukkan prediksi menumpuk di 0 dan 1, sehingga
    'confidence 97%' menyesatkan. Segmen yang saling bertentangan =
    confidence rendah, meskipun mean-nya ekstrem.

    Ambang 0.10 / 0.25 adalah KEPUTUSAN ENGINEERING, bukan turunan literatur.
    Kalibrasi ulang dari distribusi dispersi di validation set sebelum dipakai
    untuk klaim apa pun.
    """
    if dispersion_value < 0.10:
        return "high"
    if dispersion_value < 0.25:
        return "medium"
    return "low"


class Predictor:
    """`resnet_dir` OPSIONAL.

    Kalau None, hanya cabang XGBoost yang dimuat dan `predict()` mengembalikan
    satu entri di `models`, bukan dua. Ini memungkinkan aplikasi web berjalan
    sebelum artifact ResNet selesai dilatih -- tanpa perlu model tiruan yang
    berisiko lupa ditukar.

    Setiap model memuat AggregationConfig-nya SENDIRI. Sebelumnya seluruh
    ambang diambil dari artifact XGBoost lalu dipakai untuk kedua model.
    Itu keliru: ambang dipilih di validasi masing-masing model dan nilainya
    berbeda jauh (0,900 vs 0,420 pada dua sel eksperimen). Memakai ambang
    XGBoost untuk keluaran ResNet menghasilkan label yang salah tanpa satu
    pun error -- persis jenis kegagalan yang paling sulit ditemukan.
    """

    def __init__(self, xgb_dir: str | Path, resnet_dir: str | Path | None = None,
                 device: str = "cpu"):
        from ml.models.xgboost_model import XGBoostDetector

        self.xgb_dir = Path(xgb_dir)
        self.resnet_dir = Path(resnet_dir) if resnet_dir else None
        if self.resnet_dir is not None:
            assert_compatible(self.xgb_dir, self.resnet_dir)   # fail loud

        self.pcfg = PreprocessConfig(**load_json(self.xgb_dir, "preprocess_config.json"))
        self.fcfg = FeatureConfig(**load_json(self.xgb_dir, "feature_config.json"))
        self.label_map = load_json(self.xgb_dir, "label_map.json")

        self.xgb = XGBoostDetector.load(
            self.xgb_dir, XGBoostConfig(**load_json(self.xgb_dir, "model_config.json")))

        # validasi urutan fitur: pergeseran satu posisi = omong kosong tanpa error
        expected = aggregated_feature_names(self.fcfg)
        if list(self.xgb.feature_names) != expected:
            raise RuntimeError(
                "feature_order artifact tidak cocok dengan FeatureConfig. "
                "XGBoost memetakan kolom by POSISI -- ini akan menghasilkan "
                "prediksi yang salah tanpa memicu error."
            )

        # satu AggregationConfig PER MODEL, dibaca dari artifact masing-masing
        self.aggs = {
            "xgboost": AggregationConfig(**load_json(self.xgb_dir, "aggregation.json"))
        }
        self.versions = {
            "xgboost": load_json(self.xgb_dir, "lineage.json")["model_version"]
        }
        #: Akurasi uji per model untuk ditampilkan di UI (None bila tak tercatat).
        self.accuracies = {"xgboost": _akurasi_uji(self.xgb_dir)}

        self.resnet = None
        self.mcfg = None
        self.mel_mean = self.mel_std = 0.0
        if self.resnet_dir is not None:
            from ml.models.resnet_model import ResNetDetector

            self.mcfg = MelConfig(**load_json(self.resnet_dir, "spectrogram_config.json"))
            self.resnet = ResNetDetector.load(
                self.resnet_dir,
                ResNetConfig(**load_json(self.resnet_dir, "model_config.json")), device)
            ns = load_json(self.resnet_dir, "norm_stats.json")
            self.mel_mean, self.mel_std = float(ns["mean"]), float(ns["std"])
            self.aggs["resnet18"] = AggregationConfig(
                **load_json(self.resnet_dir, "aggregation.json"))
            self.versions["resnet18"] = load_json(
                self.resnet_dir, "lineage.json")["model_version"]
            self.accuracies["resnet18"] = _akurasi_uji(self.resnet_dir)

    @property
    def model_names(self) -> list[str]:
        return list(self.versions)

    def predict(self, audio_path: str | Path,
                models: list[str] | None = None) -> dict:
        """`models`: nama model yang dijalankan. None = semua yang dimuat.

        Model yang tidak dipilih TIDAK dijalankan sama sekali (termasuk
        ekstraksi fitur / spektrogramnya), jadi memilih satu model juga
        mempersingkat waktu proses.
        """
        dipilih = list(self.model_names) if models is None else list(models)
        tak_dikenal = [m for m in dipilih if m not in self.versions]
        if tak_dikenal or not dipilih:
            raise ValueError(
                f"Model tidak dikenal: {tak_dikenal or dipilih}. "
                f"Pilihan yang tersedia: {self.model_names}.")

        t0 = time.perf_counter()
        y = load_and_normalize(audio_path, self.pcfg)          # FUNGSI KONTRAK
        segs = segment_audio(y, self.pcfg)                     # FUNGSI KONTRAK
        if segs.shape[0] == 0:
            raise ValueError(
                f"Audio terlalu pendek: butuh >= {self.pcfg.window_sec:.0f} detik "
                "setelah trim silence."
            )

        t1 = time.perf_counter()
        hasil = []
        if "xgboost" in dipilih:
            X = segment_feature_matrix(segs, self.pcfg, self.fcfg)
            hasil.append(("xgboost", self.xgb.predict_proba(X),
                          (time.perf_counter() - t1) * 1e3))

        if "resnet18" in dipilih:
            t2 = time.perf_counter()
            specs = np.stack([
                to_three_channel(log_mel(s, self.pcfg, self.mcfg),
                                 self.mel_mean, self.mel_std)
                for s in segs
            ])
            hasil.append(("resnet18", self.resnet.predict_proba(specs),
                          (time.perf_counter() - t2) * 1e3))

        out = {}
        for name, p, ms in hasil:
            agg_cfg = self.aggs[name]                 # ambang MILIK model ini
            skor = aggregate_probs(p, agg_cfg)
            out[name] = {
                "name": name, "version": self.versions[name],
                "label": (self.label_map["1"] if skor >= agg_cfg.track_threshold
                          else self.label_map["0"]),
                "probability_ai": float(skor),
                "threshold_used": float(agg_cfg.track_threshold),
                "segment_probabilities": [float(v) for v in p],
                "dispersion": dispersion(p),
                "confidence_band": confidence_band(dispersion(p)),
                "inference_time_ms": round(ms, 2),
            }
        return {
            "n_segments_analyzed": int(segs.shape[0]),
            "aggregation_method": self.aggs[hasil[0][0]].method,
            "models": out,
            "preprocess_time_ms": round((t1 - t0) * 1e3, 2),
            "total_time_ms": round((time.perf_counter() - t0) * 1e3, 2),
        }
