#!/usr/bin/env python3
"""10 — Latih ResNet-18 dengan 5-fold CV, pilih threshold di VALIDASI, simpan artifact ter-versi.

Membaca : datasets/sonics/skenario_<x>/split_manifest.csv (keluaran 07l, kolom mel_path)
Menulis : models/sonics/<x>/resnet_<optimizer>/  (model.pt + seluruh berkas artifact)

Pasangan dari scripts/09_train_xgboost.py. Keduanya SENGAJA memakai pembagian
data yang identik supaya perbandingan kedua model adil:

    Per fold k:  dev, fold != k -> latih
                 dev, fold == k -> validasi (pemilihan epoch terbaik + threshold)
                 test           -> TIDAK DISENTUH sama sekali di sini

Model yang disimpan = fold dengan ROC-AUC validasi (track-level) tertinggi,
beserta threshold dan statistik normalisasi dari fold itu -- kriteria yang sama
dengan XGBoost. Ringkasan semua fold (mean ± std) ditulis ke --out-cv dan ke
metrics.json artifact; itu angka CV yang dilaporkan, bukan skor fold terbaik.

Optimizer (adam / rmsprop / sgd / adagrad) dan learning rate-nya diatur di
config: configs/run_resnet_<optimizer>.yaml. Satu kali menjalankan script ini
= satu optimizer; scripts/16 menjalankan keempatnya.

Kalau pembagiannya berbeda sedikit saja, selisih akurasi antara XGBoost dan
ResNet tidak lagi dapat diatribusikan ke arsitekturnya -- dan itu persis
pertanyaan penelitian yang sedang dijawab.

Input kedua cabang berasal dari segmen audio yang sama (06d): XGBoost membaca
fitur, ResNet membaca log-mel yang dihitung dari segmen itu.

Statistik normalisasi mel dihitung DARI FOLD LATIH SAJA, per fold (Kapoor &
Narayanan 2023, L1.2). Nilainya disimpan ke artifact supaya inference memakai
angka yang persis sama.

Bisa dihentikan & dilanjutkan: tiap fold menyimpan checkpoint per epoch, dan
fold yang sudah selesai disimpan ke <artifact-dir>/_cv/fold<k>/ sehingga tidak
dilatih ulang. Folder _cv dihapus setelah artifact final tersimpan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch
import numpy as np
import pandas as pd

import _common  # noqa: F401
from ml.config.loader import load_experiment
from ml.config.schema import AggregationConfig
from ml.evaluation.aggregator import select_threshold, to_track_level
from ml.evaluation.metrics import track_metrics
from ml.inference.artifact import Lineage, save_artifact
from ml.training.datasets import MelNpyDataset, compute_norm_stats
from ml.training.train_resnet import train_resnet

KOLOM_WAJIB = ("unique_id", "label", "group_id", "generator_family",
               "conditioning", "split", "fold", "source_id")
# + kolom mel_path (log-mel tersimpan, dari 06d)
KOLOM_RINGKAS = ("roc_auc", "pr_auc", "eer", "accuracy", "balanced_accuracy",
                 "macro_f1", "f1_ai", "precision_ai", "recall_ai")


def _sha(p: str) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _pilih_device(minta: str) -> str:
    import torch

    if minta != "auto":
        return minta
    return "cuda" if torch.cuda.is_available() else "cpu"


def _seg_validasi(det, ds_va, va_df: pd.DataFrame, rcfg, num_workers: int,
                  device: str) -> pd.DataFrame:
    """Probabilitas per SEGMEN di validasi (bobot epoch terbaik)."""
    from torch.utils.data import DataLoader

    g = torch.Generator(); g.manual_seed(rcfg.seed)
    vl = DataLoader(ds_va, batch_size=rcfg.batch_size, shuffle=False,
                    num_workers=num_workers, generator=g)
    det.net.eval()
    ids, probs, ys = [], [], []
    with torch.no_grad():
        for xb, yb, idb in vl:
            p = torch.sigmoid(det.net(xb.to(device))).squeeze(-1).cpu().numpy()
            probs.append(p); ys.append(yb.numpy()); ids.extend(idb)
    seg = pd.DataFrame({"unique_id": ids, "prob": np.concatenate(probs),
                        "y_true": np.concatenate(ys).astype(int)})
    return seg.merge(va_df[["unique_id", "group_id", "generator_family", "conditioning"]],
                     on="unique_id", how="left")


def _latih_fold(k: int, dev: pd.DataFrame, cfg, a, device: str, d: Path,
                sha_split: str) -> dict:
    """Latih satu fold. Hasilnya disimpan ke `d` (model.pt, val_tracks.csv,
    hasil.json) supaya fold yang sudah selesai tidak dilatih ulang."""
    tr_df = dev[dev.fold != k].reset_index(drop=True)
    va_df = dev[dev.fold == k].reset_index(drop=True)
    if tr_df.empty or va_df.empty:
        raise SystemExit(f"fold {k} tidak membagi dev jadi dua bagian "
                         f"(latih {len(tr_df)}, validasi {len(va_df)}).")

    ds_tr = MelNpyDataset(tr_df, cfg.preprocess, cfg.mel, project_root=a.project_root)
    # Statistik normalisasi dari FOLD LATIH saja.
    mean, std = compute_norm_stats(ds_tr)
    ds_tr.mean, ds_tr.std = mean, std

    # Kunci = isi split manifest + config model/mel + fold; berbeda -> hasil
    # fold/checkpoint lama ditolak.
    kunci = hashlib.sha256((sha_split + json.dumps(
        {"resnet": cfg.resnet.model_dump(mode="json"),
         "mel": cfg.mel.model_dump(mode="json"),
         "val_fold": k, "norm": [mean, std]}, sort_keys=True)).encode()).hexdigest()

    hasil_p = d / "hasil.json"
    if hasil_p.exists():
        h = json.loads(hasil_p.read_text(encoding="utf-8"))
        if h["kunci"] != kunci:
            raise SystemExit(
                f"{hasil_p} dibuat dengan split/config yang BERBEDA.\n"
                "Jalankan dengan --mulai-ulang untuk membuang hasil CV lama.")
        print(f"  fold {k} sudah selesai sebelumnya -> dilewati "
              f"(roc_auc={h['metrics']['roc_auc']:.4f})", flush=True)
        return h

    # Split eksperimen ini SENGAJA acak per lagu (keputusan pengguna), jadi artis
    # yang sama boleh muncul di latih dan validasi. Dicatat, tidak dihentikan --
    # sama dengan cabang XGBoost (scripts/09).
    bocor = set(tr_df.group_id) & set(va_df.group_id)
    if bocor:
        print(f"  catatan   : {len(bocor)} grup/artis muncul di latih DAN validasi "
              "(split acak per lagu, bukan per artis)")
    print(f"  latih     : {len(tr_df):,} berkas / {tr_df.group_id.nunique()} artis "
          f"(ai {int((tr_df.label == 'ai').sum()):,} : real {int((tr_df.label == 'real').sum()):,})")
    print(f"  validasi  : {len(va_df):,} berkas / {va_df.group_id.nunique()} artis "
          f"(ai {int((va_df.label == 'ai').sum()):,} : real {int((va_df.label == 'real').sum()):,})")
    print(f"  norm mel  : mean={mean:.4f} std={std:.4f}  (dari fold latih saja)")

    ds_va = MelNpyDataset(va_df, cfg.preprocess, cfg.mel, norm_mean=mean, norm_std=std,
                          project_root=a.project_root)

    d.mkdir(parents=True, exist_ok=True)
    ck_path = d / "_checkpoint_training.pt"
    print(f"  checkpoint: {ck_path}" + ("  (ADA -> dilanjutkan)" if ck_path.exists() else ""))
    det, info = train_resnet(ds_tr, ds_va, va_df.copy(), cfg.resnet,
                             cfg.aggregation, device=device,
                             num_workers=a.num_workers,
                             checkpoint=str(ck_path), kunci=kunci)

    # --- threshold dipilih di VALIDASI fold ini ------------------------------
    seg = _seg_validasi(det, ds_va, va_df, cfg.resnet, a.num_workers, device)
    thr = select_threshold(to_track_level(seg, cfg.aggregation))
    agg = AggregationConfig(method=cfg.aggregation.method, track_threshold=thr)
    val_trk = to_track_level(seg, agg)
    m = track_metrics(val_trk)
    terbaik = max(info["history"], key=lambda r: r["val_track_macro_f1"])

    det.save(d)
    val_trk.to_csv(d / "val_tracks.csv", index=False, encoding="utf-8")
    h = {"fold": k, "kunci": kunci, "threshold": thr, "norm": [mean, std],
         "epoch_terbaik": terbaik["epoch"] + 1, "metrics": m, "info": info}
    tmp = d / "hasil.json.tmp"
    tmp.write_text(json.dumps(h, indent=2), encoding="utf-8")
    os.replace(tmp, hasil_p)                 # atomik: penanda fold selesai
    ck_path.unlink(missing_ok=True)
    return h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-manifest", default="datasets/sonics/skenario_80_20/split_manifest.csv")
    ap.add_argument("--config", default="configs/run_resnet_adam.yaml")
    ap.add_argument("--artifact-dir", default="models/sonics/80_20/resnet_adam")
    ap.add_argument("--run-id", default="run001")
    ap.add_argument("--dataset-version", default="sonics_80_20")
    ap.add_argument("--dataset-final", default="datasets/sonics/terpilih.csv",
                    help="untuk lineage hash")
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--num-workers", type=int, default=0,
                    help="proses paralel pembaca log-mel (DataLoader)")
    ap.add_argument("--mulai-ulang", action="store_true",
                    help="buang hasil CV & checkpoint yang ada dan mulai dari fold pertama")
    ap.add_argument("--out-val-preds",
                    default="experiments/resnet_val_tracks.csv",
                    help="prediksi track-level di VALIDASI fold terpilih (bukan test)")
    ap.add_argument("--out-cv", default=None,
                    help="metrik validasi per fold; default <out-val-preds>_cv.csv")
    a = ap.parse_args()

    if not Path(a.split_manifest).exists():
        raise SystemExit(f"Tidak ada: {a.split_manifest}\n"
                         "Jalankan dulu: python scripts/07l_split_fitur_semua.py")

    cfg = load_experiment(a.config)
    if cfg.preprocess.lowpass_hz is None:
        # log-mel dari 06d DIBUAT dengan lowpass aktif. Kalau
        # artifact menyimpan lowpass_hz=None, inference akan memberi model
        # audio pita penuh -- training/serving skew tanpa satu pun error.
        raise SystemExit(
            "preprocess.lowpass_hz bernilai null di konfigurasi ini.\n"
            "Artifact yang disimpan akan membuat inference memakai audio pita "
            "penuh, sedangkan model dilatih pada audio yang sudah di-low-pass.\n"
            "Periksa configs/experiment.yaml dan `extends` di berkas config Anda.")
    split = pd.read_csv(a.split_manifest)
    kurang = [c for c in KOLOM_WAJIB if c not in split.columns]
    if kurang:
        raise SystemExit(f"{a.split_manifest} kehilangan kolom {kurang}")
    if "mel_path" not in split.columns:
        raise SystemExit("split_manifest butuh kolom mel_path (keluaran 07l).")

    dev = split[split.split == "dev"]
    folds = sorted(int(k) for k in dev.fold.unique())
    if len(folds) < 2 or min(folds) < 0:
        raise SystemExit(f"fold di data latih tidak valid: {folds}. Jalankan ulang 07l.")

    r = cfg.resnet
    print(f"optimizer : {r.optimizer}  lr={r.lr:g} (backbone x{r.backbone_lr_mult:g})  "
          f"weight_decay={r.weight_decay:g}  epoch={r.max_epochs}")
    print(f"CV        : {len(folds)} fold di data latih ({len(dev):,} berkas)")
    print(f"test      : {int((split.split == 'test').sum()):,} berkas  <- TIDAK DISENTUH")

    device = _pilih_device(a.device)
    print(f"device    : {device}")
    if device == "cpu":
        print("  PERINGATAN: di CPU, satu epoch bisa memakan berjam-jam "
              f"({len(folds)} fold x {r.max_epochs} epoch). Pertimbangkan GPU (Colab/Kaggle).")
    print(f"num_workers: {a.num_workers}"
          + ("   (0 = satu proses; naikkan ke 2-4 kalau lambat)" if a.num_workers == 0 else ""))

    cv_dir = Path(a.artifact_dir) / "_cv"
    if a.mulai_ulang and cv_dir.exists():
        shutil.rmtree(cv_dir)
        print("hasil CV & checkpoint lama dibuang (--mulai-ulang)")

    # --- 5-fold CV -----------------------------------------------------------
    sha_split = _sha(a.split_manifest)
    hasil = []
    for i, k in enumerate(folds, 1):
        print(f"\n=== fold {k} ({i}/{len(folds)}) -- optimizer {r.optimizer} ===", flush=True)
        h = _latih_fold(k, dev, cfg, a, device, cv_dir / f"fold{k}", sha_split)
        m = h["metrics"]
        print(f"fold {k}: roc_auc={m['roc_auc']:.4f} macro_f1={m['macro_f1']:.4f} "
              f"threshold={h['threshold']:.3f} epoch_terbaik={h['epoch_terbaik']}", flush=True)
        hasil.append(h)

    # Fold terpilih: ROC-AUC validasi tertinggi (seri -> fold pertama), sama dengan 09.
    best = max(hasil, key=lambda h: h["metrics"]["roc_auc"])
    k = best["fold"]
    per_fold = [{"fold": h["fold"], "threshold": h["threshold"],
                 "epoch_terbaik": h["epoch_terbaik"],
                 "n_tracks_train": int(dev[dev.fold != h["fold"]].unique_id.nunique()),
                 **h["metrics"]} for h in hasil]
    cv = pd.DataFrame(per_fold)
    ringkas = {c: {"mean": float(cv[c].mean()), "std": float(cv[c].std(ddof=1))}
               for c in KOLOM_RINGKAS}

    p = Path(a.out_val_preds)
    p.parent.mkdir(parents=True, exist_ok=True)
    (pd.read_csv(cv_dir / f"fold{k}" / "val_tracks.csv").assign(fold=k)
     .to_csv(p, index=False, encoding="utf-8"))
    out_cv = Path(a.out_cv) if a.out_cv else p.with_name(f"{p.stem}_cv.csv")
    cv.assign(optimizer=r.optimizer, terpilih=cv.fold == k).to_csv(
        out_cv, index=False, encoding="utf-8")
    # Kurva latih per epoch semua fold (untuk membandingkan konvergensi optimizer).
    out_hist = p.with_name(f"{p.stem}_history.csv")
    pd.DataFrame([{"optimizer": r.optimizer, "fold": h["fold"], **e, "epoch": e["epoch"] + 1}
                  for h in hasil for e in h["info"]["history"]]).to_csv(
        out_hist, index=False, encoding="utf-8")

    # --- artifact = fold terpilih ---------------------------------------------
    tr_df = dev[dev.fold != k]
    test = split[split.split == "test"]
    agg = AggregationConfig(method=cfg.aggregation.method, track_threshold=best["threshold"])
    mean, std = best["norm"]
    lineage = Lineage(
        model_version=Path(a.artifact_dir).name, experiment_run_id=a.run_id,
        dataset_version=a.dataset_version,
        dataset_manifest_sha256=_sha(a.dataset_final),
        split_manifest_sha256=sha_split,
        split_seed=cfg.split.seed, train_seed=r.seed,
        n_groups_train=int(tr_df.group_id.nunique()),
        n_groups_test=int(test.group_id.nunique()),
        n_tracks_train=int(tr_df.unique_id.nunique()),
        n_tracks_test=int(test.unique_id.nunique()),
        generators_in_train=sorted(tr_df.generator_family.dropna().unique()),
        generators_held_out=[],
        tuning_budget_trials=0,
        best_hyperparameters=r.model_dump(mode="json"),
    )
    shutil.copy2(cv_dir / f"fold{k}" / "model.pt", Path(a.artifact_dir) / "model.pt")
    save_artifact(a.artifact_dir, preprocess=cfg.preprocess, mel=cfg.mel,
                  model_cfg=r, aggregation=agg, lineage=lineage,
                  metrics={"validation_track": best["metrics"], **best["info"],
                           "val_fold": k,
                           "cv": {"kriteria_pemilihan": "roc_auc validasi (track)",
                                  "fold_terpilih": k, "ringkasan": ringkas,
                                  "per_fold": per_fold}},
                  # kunci "mean"/"std" WAJIB -- itu yang dibaca ml/inference/predictor.py
                  norm_stats={"mean": float(mean), "std": float(std)})

    shutil.rmtree(cv_dir)                     # artifact final sudah tersimpan
    print(cv[["fold", *KOLOM_RINGKAS[:2], "macro_f1", "threshold", "epoch_terbaik"]]
          .to_string(index=False))
    print(json.dumps({"optimizer": r.optimizer, "fold_terpilih": k,
                      "threshold": agg.track_threshold, "val": best["metrics"],
                      "cv_mean_std": ringkas}, indent=2, default=str))
    print(f"\n-> {a.artifact_dir}")
    print(f"-> {out_cv}")
    print(f"-> {out_hist}")
    print("\nCatatan: threshold di atas dipilih pada VALIDASI dan sudah dibekukan "
          "ke artifact. Jangan memilihnya ulang di test.")


if __name__ == "__main__":
    main()
