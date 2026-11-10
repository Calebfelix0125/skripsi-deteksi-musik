#!/usr/bin/env python3
"""16 — Latih + evaluasi ketiga skenario SONICS (70:30, 80:20, 90:10) sekaligus.

Per skenario dan per model:
  XGBoost : 09_train_xgboost  -> 12_evaluate_test -> 15_evaluasi_per_kelas
  ResNet  : 10_train_resnet   -> 12_evaluate_test -> 15_evaluasi_per_kelas
            (sekali per optimizer: adam, rmsprop, sgd, adagrad -> varian = nama optimizer)

Prasyarat: 07l (split + features.npz per skenario).

Contoh:
  python scripts/16_jalankan_skenario_sonics.py                       # XGBoost cw_off, 3 skenario
  python scripts/16_jalankan_skenario_sonics.py --model resnet --skenario 80_20 --optimizer adam sgd

Keluaran:
  models/sonics/<skenario>/<model>_<varian>/            artifact
  experiments/sonics/<skenario>/test_<model>_<varian>/  evaluasi_per_kelas.{csv,txt} (precision,
                                                        recall, F1 per kelas + accuracy), metrics.json,
                                                        confusion_matrix.png, predictions_track.csv
  experiments/sonics/ringkasan_skenario.csv             semua skenario dalam satu tabel
  experiments/sonics/ringkasan_cv_resnet.csv            CV 5-fold (mean, std) per optimizer
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SKENARIO = ("70_30", "80_20", "90_10")
OPTIMIZER = ("adam", "rmsprop", "sgd", "adagrad")
S = Path(__file__).parent


def jalan(*args) -> None:
    cmd = [sys.executable, *map(str, args)]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def simpan_gabung(df: pd.DataFrame, p: Path, kunci: list[str]) -> pd.DataFrame:
    """Gabung dengan hasil lama di `p`, timpa baris dengan `kunci` yang sama."""
    if p.exists():
        lama = pd.read_csv(p)
        baru = df[kunci].drop_duplicates().apply(tuple, axis=1)
        lama = lama[~lama[kunci].apply(tuple, axis=1).isin(set(baru))]
        df = pd.concat([lama, df], ignore_index=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding="utf-8")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="datasets/sonics")
    ap.add_argument("--skenario", nargs="+", default=list(SKENARIO), choices=SKENARIO)
    ap.add_argument("--model", nargs="+", default=["xgboost"], choices=["xgboost", "resnet"])
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--num-workers", type=int, default=0, help="untuk ResNet")
    ap.add_argument("--optimizer", nargs="+", default=list(OPTIMIZER), choices=OPTIMIZER,
                    help="optimizer ResNet yang dijalankan (default: keempatnya)")
    ap.add_argument("--hanya-evaluasi", action="store_true",
                    help="lewati training, pakai artifact yang sudah ada")
    ap.add_argument("--latih-ulang", action="store_true",
                    help="latih ulang walaupun artifact model sudah ada")
    a = ap.parse_args()
    d = Path(a.dir)
    terpilih = d / "terpilih.csv"

    ringkasan, ringkasan_cv = [], []
    for sk in a.skenario:
        sm = d / f"skenario_{sk}" / "split_manifest.csv"
        fitur = d / f"skenario_{sk}" / "features.npz"
        for model in a.model:
            # XGBoost: tanpa class weight (data seimbang). ResNet: satu varian per optimizer.
            for v in (a.optimizer if model == "resnet" else ("cw_off",)):
                art = Path("models/sonics") / sk / f"{model}_{v}"
                out = Path("experiments/sonics") / sk / f"test_{model}_{v}"
                cfg = f"configs/run_{model}_{v}.yaml"
                val = Path("experiments/sonics") / sk / f"val_{model}_{v}.csv"
                # _cv/ masih ada -> CV ResNet belum selesai (10 melanjutkannya)
                sudah_jadi = ((art / "aggregation.json").exists()
                              and not (art / "_cv").exists())
                if sudah_jadi and not a.latih_ulang and not a.hanya_evaluasi:
                    print(f"\n>> {art} sudah ada -> training dilewati (pakai --latih-ulang untuk mengulang)")
                if not a.hanya_evaluasi and (a.latih_ulang or not sudah_jadi):
                    if model == "xgboost":
                        jalan(S / "09_train_xgboost.py", "--features", fitur, "--config", cfg,
                              "--artifact-dir", art, "--run-id", f"sonics_{sk}_{v}",
                              "--dataset-version", f"sonics_{sk}", "--dataset-final", terpilih,
                              "--split-manifest", sm, "--out-val-preds", val)
                    else:
                        # 10 melanjutkan otomatis dari fold/checkpoint yang sudah ada
                        jalan(S / "10_train_resnet.py", "--split-manifest", sm, "--config", cfg,
                              "--artifact-dir", art, "--run-id", f"sonics_{sk}_{v}",
                              "--dataset-version", f"sonics_{sk}", "--dataset-final", terpilih,
                              "--device", a.device, "--num-workers", a.num_workers,
                              "--out-val-preds", val, *(["--mulai-ulang"] if a.latih_ulang else []))
                dev = "cpu" if a.device == "auto" else a.device
                if model == "resnet" and a.device == "auto":
                    try:
                        import torch
                        dev = "cuda" if torch.cuda.is_available() else "cpu"
                    except ImportError:
                        pass
                jalan(S / "12_evaluate_test.py", "--model", model, "--artifact-dir", art,
                      "--split-manifest", sm, "--features", fitur, "--out-dir", out,
                      "--device", dev)
                jalan(S / "15_evaluasi_per_kelas.py", "--pred", out / "predictions_track.csv")
                ev = pd.read_csv(out / "evaluasi_per_kelas.csv")
                for r in ev.itertuples():
                    ringkasan.append({"skenario": sk.replace("_", ":"), "model": model,
                                      "varian": v, "kelas": r.kelas,
                                      "precision": round(r.precision, 4),
                                      "recall": round(r.recall, 4), "f1": round(r.f1, 4),
                                      "support": int(r.support),
                                      "accuracy_keseluruhan": round(r.accuracy, 4)})
                if model == "resnet":
                    cv = json.loads((art / "metrics.json").read_text(encoding="utf-8"))["cv"]
                    ringkasan_cv.append({
                        "skenario": sk.replace("_", ":"), "optimizer": v,
                        "fold_terpilih": cv["fold_terpilih"],
                        **{f"{m}_{s}": round(x[s], 4) for m, x in cv["ringkasan"].items()
                           for s in ("mean", "std")}})

    if ringkasan:
        p = Path("experiments/sonics/ringkasan_skenario.csv")
        df = simpan_gabung(pd.DataFrame(ringkasan), p, ["skenario", "model", "varian"])
        with pd.option_context("display.width", 160, "display.max_columns", 20):
            print("\n", df.to_string(index=False))
        print(f"\n-> {p}")
    if ringkasan_cv:
        p = Path("experiments/sonics/ringkasan_cv_resnet.csv")
        df = simpan_gabung(pd.DataFrame(ringkasan_cv), p, ["skenario", "optimizer"])
        kolom = ["skenario", "optimizer", "fold_terpilih", "roc_auc_mean", "roc_auc_std",
                 "macro_f1_mean", "macro_f1_std", "accuracy_mean", "accuracy_std"]
        with pd.option_context("display.width", 160, "display.max_columns", 20):
            print("\nCV 5-fold ResNet per optimizer (validasi):\n", df[kolom].to_string(index=False))
        print(f"\n-> {p}")


if __name__ == "__main__":
    main()
