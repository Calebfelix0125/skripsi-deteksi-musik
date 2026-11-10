#!/usr/bin/env python3
"""Latih XGBoost dengan 5-fold CV di data latih, simpan artifact ter-versi.

Per fold k:  dev, fold != k -> latih
             dev, fold == k -> validasi (early stopping + pemilihan threshold)
             test           -> TIDAK DISENTUH sama sekali di sini

Model yang disimpan = fold dengan ROC-AUC validasi (track-level) tertinggi,
beserta threshold dari fold itu. Ringkasan semua fold (mean ± std) ditulis ke
--out-cv dan ke metrics.json artifact; itu angka CV yang dilaporkan, bukan
skor fold terbaik (yang bias ke atas karena dipilih sebagai maksimum).
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
import _common  # noqa: F401
from ml.config.loader import load_experiment
from ml.config.schema import AggregationConfig
from ml.evaluation.aggregator import select_threshold, to_track_level
from ml.evaluation.metrics import track_metrics
from ml.inference.artifact import Lineage, save_artifact
from ml.models.xgboost_model import XGBoostDetector

KOLOM_RINGKAS = ("roc_auc", "pr_auc", "eer", "accuracy", "balanced_accuracy",
                 "macro_f1", "f1_ai", "precision_ai", "recall_ai")


def _sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--artifact-dir", default="models/sonics/80_20/xgboost_cw_off")
    ap.add_argument("--run-id", default="run001")
    ap.add_argument("--dataset-version", default="sonics_80_20")
    ap.add_argument("--dataset-final", default="datasets/sonics/terpilih.csv",
                    help="untuk lineage hash: daftar lagu yang benar-benar dipakai")
    ap.add_argument("--split-manifest", required=True, help="untuk lineage hash")
    ap.add_argument("--out-val-preds", default="experiments/xgb_val_tracks.csv",
                    help="prediksi track-level di VALIDASI fold terpilih (bukan test)")
    ap.add_argument("--out-cv", default=None,
                    help="metrik validasi per fold; default <out-val-preds>_cv.csv")
    ap.add_argument("--generators-held-out", nargs="*", default=[],
                    help="generator AI yang sengaja dikeluarkan dari latih (untuk lineage, scripts/18)")
    a = ap.parse_args()

    cfg = load_experiment(a.config)
    if cfg.preprocess.lowpass_hz is None:
        # Berkas .npy hasil langkah 06 DIBUAT dengan lowpass aktif. Kalau
        # artifact menyimpan lowpass_hz=None, inference akan memberi model
        # audio pita penuh -- training/serving skew tanpa satu pun error.
        raise SystemExit(
            "preprocess.lowpass_hz bernilai null di konfigurasi ini.\n"
            "Artifact yang disimpan akan membuat inference memakai audio pita "
            "penuh, sedangkan model dilatih pada audio yang sudah di-low-pass.\n"
            "Periksa configs/experiment.yaml dan `extends` di berkas config Anda.")
    z = np.load(a.features, allow_pickle=True)
    X, names = z["X"], [str(s) for s in z["feature_names"]]
    meta = pd.DataFrame(z["meta"])
    y = (meta.label == "ai").astype(int).to_numpy()

    dev = meta.split == "dev"
    folds = sorted(int(k) for k in meta.fold[dev].unique())
    if len(folds) < 2 or min(folds) < 0:
        raise SystemExit(f"fold di data latih tidak valid: {folds}. Jalankan ulang 07l.")
    from ml.training.train_xgb import train_xgboost

    hasil, best = [], None
    for k in folds:
        va = dev & (meta.fold == k)
        tr = dev & ~va
        det, info = train_xgboost(X[tr.values], y[tr.values], X[va.values], y[va.values],
                                  meta[va.values].copy(), names, cfg.xgboost, cfg.aggregation)

        seg = meta[va.values].copy(); seg["prob"] = det.predict_proba(X[va.values])
        seg["y_true"] = y[va.values]
        thr = select_threshold(to_track_level(seg, cfg.aggregation))
        # track_threshold, BUKAN threshold. `threshold` kini diterima sebagai alias
        # yang benar-benar dipakai, tapi nama eksplisit lebih jelas dan sejajar
        # dengan scripts/10_train_resnet.py.
        agg = AggregationConfig(method=cfg.aggregation.method, track_threshold=thr)
        val_trk = to_track_level(seg, agg)
        m = track_metrics(val_trk)
        hasil.append({"fold": k, "threshold": thr, "best_iteration": info["best_iteration"],
                      "n_tracks_train": int(meta[tr.values].unique_id.nunique()), **m})
        print(f"fold {k}: roc_auc={m['roc_auc']:.4f} macro_f1={m['macro_f1']:.4f} "
              f"threshold={thr:.3f} best_iteration={info['best_iteration']}", flush=True)
        if best is None or m["roc_auc"] > best["m"]["roc_auc"]:
            best = dict(k=k, det=det, info=info, agg=agg, val_trk=val_trk, tr=tr, m=m)

    cv = pd.DataFrame(hasil)
    ringkas = {c: {"mean": float(cv[c].mean()), "std": float(cv[c].std(ddof=1))}
               for c in KOLOM_RINGKAS}
    det, tr, agg, val_trk = best["det"], best["tr"], best["agg"], best["val_trk"]

    Path(a.out_val_preds).parent.mkdir(parents=True, exist_ok=True)
    val_trk.assign(fold=best["k"]).to_csv(a.out_val_preds, index=False, encoding="utf-8")
    p = Path(a.out_val_preds)
    out_cv = Path(a.out_cv) if a.out_cv else p.with_name(f"{p.stem}_cv.csv")
    cv.assign(terpilih=cv.fold == best["k"]).to_csv(out_cv, index=False, encoding="utf-8")

    lineage = Lineage(
        model_version=Path(a.artifact_dir).name, experiment_run_id=a.run_id,
        dataset_version=a.dataset_version, dataset_manifest_sha256=_sha(a.dataset_final),
        split_manifest_sha256=_sha(a.split_manifest), split_seed=cfg.split.seed,
        train_seed=cfg.xgboost.seed,
        n_groups_train=int(meta[tr.values].group_id.nunique()),
        n_groups_test=int(meta[meta.split == "test"].group_id.nunique()),
        n_tracks_train=int(meta[tr.values].unique_id.nunique()),
        n_tracks_test=int(meta[meta.split == "test"].unique_id.nunique()),
        generators_in_train=sorted(meta[tr.values].generator_family.dropna().unique()),
        generators_held_out=sorted(a.generators_held_out),
        tuning_budget_trials=0, best_hyperparameters=cfg.xgboost.model_dump(mode="json"),
    )
    det.save(a.artifact_dir)
    save_artifact(a.artifact_dir, preprocess=cfg.preprocess, features=cfg.features,
                  model_cfg=cfg.xgboost, aggregation=agg, lineage=lineage,
                  metrics={"validation_track": best["m"], **best["info"],
                           "val_fold": best["k"],
                           "cv": {"kriteria_pemilihan": "roc_auc validasi (track)",
                                  "fold_terpilih": best["k"], "ringkasan": ringkas,
                                  "per_fold": hasil}},
                  feature_order=names)
    top = list(det.feature_importance().items())[:10]
    print(cv[["fold", *KOLOM_RINGKAS[:2], "macro_f1", "threshold", "best_iteration"]]
          .to_string(index=False))
    print(json.dumps({"fold_terpilih": best["k"], "threshold": agg.track_threshold,
                      "val": best["m"], "cv_mean_std": ringkas,
                      "top10_features": top}, indent=2, default=str))
    print(f"-> {out_cv}")


if __name__ == "__main__":
    main()
