#!/usr/bin/env python3
"""12 — Evaluasi DATA UJI (20%) untuk XGBoost atau ResNet-18.

Contoh:
  python scripts/12_evaluate_test.py --model xgboost --artifact-dir models/xgboost/cw_off
  python scripts/12_evaluate_test.py --model resnet  --artifact-dir models/resnet/cw_off

Threshold dan metode agregasi dibaca dari artifact (dipilih di VALIDASI),
tidak dipilih ulang di data uji.

Menulis ke --out-dir (default experiments/test_<model>_<nama artifact>/):
  metrics.json               precision, recall, F1 per kelas + accuracy keseluruhan + confusion matrix
  classification_report.txt  tabel yang sama dalam bentuk teks
  confusion_matrix.png
  predictions_track.csv      prediksi per lagu
"""
from __future__ import annotations

# Windows: torch WAJIB di-import sebelum numpy/pandas/sklearn. Kalau tidak,
# DLL OpenMP dari library lain dimuat duluan dan c10.dll gagal (WinError 1114).
try:
    import torch  # noqa: F401
except ImportError:
    pass  # torch hanya dibutuhkan untuk ResNet

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _common  # noqa: F401
from ml.config.schema import AggregationConfig
from ml.evaluation.aggregator import to_track_level
from ml.evaluation.report import classification_report, format_report, plot_confusion_matrix
from ml.inference.artifact import load_json


def _prob_xgboost(art: Path, features: str, test_ids: set) -> pd.DataFrame:
    from ml.config.schema import XGBoostConfig
    from ml.models.xgboost_model import XGBoostDetector

    det = XGBoostDetector.load(art, XGBoostConfig(**load_json(art, "model_config.json")))
    z = np.load(features, allow_pickle=True)
    names = [str(s) for s in z["feature_names"]]
    if names != det.feature_names:
        raise SystemExit("Urutan fitur di features.npz tidak sama dengan artifact. "
                         "Ekstrak ulang fitur dengan config yang sama.")
    meta = pd.DataFrame(z["meta"])
    m = meta.unique_id.isin(test_ids).to_numpy()
    seg = meta[m][["unique_id"]].copy()
    seg["prob"] = det.predict_proba(z["X"][m])
    return seg


def _prob_resnet(art: Path, test_df: pd.DataFrame, device: str, root: str) -> pd.DataFrame:
    import torch
    from torch.utils.data import DataLoader

    from ml.config.schema import MelConfig, PreprocessConfig, ResNetConfig
    from ml.models.resnet_model import ResNetDetector
    from ml.training.datasets import MelNpyDataset

    pcfg = PreprocessConfig(**load_json(art, "preprocess_config.json"))
    mcfg = MelConfig(**load_json(art, "spectrogram_config.json"))
    ns = load_json(art, "norm_stats.json")
    det = ResNetDetector.load(art, ResNetConfig(**load_json(art, "model_config.json")), device)
    ds = MelNpyDataset(test_df, pcfg, mcfg, norm_mean=float(ns["mean"]),
                       norm_std=float(ns["std"]), project_root=root)
    ids, probs = [], []
    with torch.no_grad():
        for xb, _, idb in DataLoader(ds, batch_size=32, shuffle=False):
            probs.append(torch.sigmoid(det.net(xb.to(device))).squeeze(-1).cpu().numpy())
            ids.extend(idb)
    return pd.DataFrame({"unique_id": ids, "prob": np.concatenate(probs)})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=["xgboost", "resnet"])
    ap.add_argument("--artifact-dir", required=True)
    ap.add_argument("--split-manifest", default="datasets/sonics/skenario_80_20/split_manifest.csv")
    ap.add_argument("--features", default="datasets/sonics/skenario_80_20/features.npz")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--project-root", default=".")
    a = ap.parse_args()

    art = Path(a.artifact_dir)
    split = pd.read_csv(a.split_manifest)
    test = split[split.split == "test"].reset_index(drop=True)
    if test.empty:
        raise SystemExit("Tidak ada baris split == 'test' di split_manifest.")

    seg = (_prob_xgboost(art, a.features, set(test.unique_id)) if a.model == "xgboost"
           else _prob_resnet(art, test, a.device, a.project_root))
    info = test.set_index("unique_id")
    seg["y_true"] = (seg.unique_id.map(info.label) == "ai").astype(int)
    for c in ("group_id", "generator_family", "conditioning"):
        seg[c] = seg.unique_id.map(info[c])

    agg = AggregationConfig(**load_json(art, "aggregation.json"))
    trk = to_track_level(seg, agg)
    if len(trk) != len(test):
        raise SystemExit(f"Prediksi {len(trk)} lagu, padahal data uji {len(test)} lagu.")

    rep = classification_report(trk.y_true, trk.y_pred)
    info_model = {"threshold": agg.track_threshold, "agregasi": agg.method, "artifact": str(art)}

    out = Path(a.out_dir or f"experiments/test_{a.model}_{art.name}")
    out.mkdir(parents=True, exist_ok=True)
    judul = f"{a.model} {art.name} — DATA UJI ({len(trk)} lagu)"
    teks = format_report(rep, judul)
    (out / "metrics.json").write_text(json.dumps({**rep, **info_model}, indent=2), encoding="utf-8")
    (out / "classification_report.txt").write_text(teks, encoding="utf-8")
    trk.to_csv(out / "predictions_track.csv", index=False, encoding="utf-8")
    plot_confusion_matrix(rep, out / "confusion_matrix.png", judul)
    print(teks)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
