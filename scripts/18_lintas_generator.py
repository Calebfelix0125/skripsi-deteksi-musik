#!/usr/bin/env python3
"""18 — Evaluasi LINTAS GENERATOR (XGBoost): latih di satu generator AI, uji di generator lain.

Memakai split dan features.npz skenario yang SUDAH ADA (dari 07l), tanpa ekstraksi ulang.

Per sumber (suno, udio):
  latih : bagian latih (dev) skenario. Kelas AI HANYA dari generator sumber; kelas
          manusia diambil acak sebanyak AI di tiap fold (seed 42) -> tetap seimbang.
          Fold sama dengan 07l, jadi threshold juga dipilih di validasi yang hanya
          berisi generator sumber.
  uji   : data uji skenario APA ADANYA (manusia + Suno + Udio), sama persis dengan
          model utama.

Generator lain tidak pernah dilihat, baik saat latih maupun saat memilih threshold.
Hasil di generator itu = generalisasi ke generator yang belum pernah dilihat.

Contoh:
  python scripts/18_lintas_generator.py                    # 80:20, suno & udio
  python scripts/18_lintas_generator.py --hanya-evaluasi   # evaluasi + ringkasan saja

Keluaran (<x> = skenario):
  datasets/sonics/skenario_<x>/lintas_generator/latih_<sumber>/      split_manifest.csv, features.npz
  models/sonics/<x>/lintas_generator/xgboost_latih_<sumber>/         artifact
  experiments/sonics/<x>/lintas_generator/test_xgboost_latih_<sumber>/   keluaran 12
  experiments/sonics/<x>/lintas_generator/ringkasan.{csv,txt}
      per model x kelompok uji: recall AI (spesifisitas untuk manusia), balanced
      accuracy dan ROC-AUC terhadap seluruh manusia uji. Model utama (latih
      Suno+Udio) ikut sebagai pembanding.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import _common
from ml.inference.artifact import load_json

GENERATOR = ("suno", "udio")
S = Path(__file__).parent


def jalan(*args) -> None:
    cmd = [sys.executable, *map(str, args)]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def subset_latih(man: pd.DataFrame, sumber: str, seed: int) -> pd.DataFrame:
    """Manifest baru: dev = AI `sumber` + manusia acak sebanyak AI per fold; test utuh."""
    dev = man[man.split == "dev"]
    ai = dev[(dev.label == "ai") & (dev.generator_family == sumber)]
    if ai.empty:
        raise SystemExit(f"Tidak ada lagu AI '{sumber}' di data latih.")
    rng = np.random.default_rng(seed)
    real = []
    for k, g in dev[dev.label == "real"].groupby("fold"):
        n = int((ai.fold == k).sum())
        if n > len(g):
            raise SystemExit(f"fold {k}: butuh {n} lagu manusia, hanya ada {len(g)}")
        g = g.sort_values("unique_id")
        real.append(g.iloc[np.sort(rng.choice(len(g), n, replace=False))])
    out = pd.concat([ai, *real, man[man.split == "test"]], ignore_index=True)
    return out.sort_values(["split", "label", "unique_id"]).reset_index(drop=True)


def simpan_fitur(src: Path, dst: Path, ids: set) -> None:
    z = np.load(src, allow_pickle=False)
    meta = pd.DataFrame(z["meta"])
    m = meta.unique_id.isin(ids).to_numpy()
    np.savez_compressed(dst, X=z["X"][m], feature_names=z["feature_names"],
                        meta=_common.to_portable_records(meta[m].reset_index(drop=True)))


def ringkas(trk: pd.DataFrame, model: str, latih: list[str], thr: float) -> list[dict]:
    """Per kelompok uji. Pembanding tiap generator = SELURUH manusia uji (sama untuk semua model)."""
    from sklearn.metrics import roc_auc_score

    man = trk[trk.y_true == 0]
    spes = float((man.y_pred == 0).mean())
    dasar = {"model": model, "latih": "+".join(latih), "threshold": thr}
    rows = [{**dasar, "uji": "manusia", "status": "-", "n": len(man),
             "recall_atau_spesifisitas": spes, "balanced_accuracy": np.nan,
             "roc_auc_vs_manusia": np.nan}]
    for g in GENERATOR:
        ai = trk[(trk.y_true == 1) & (trk.generator_family == g)]
        rec = float((ai.y_pred == 1).mean())
        both = pd.concat([ai, man])
        rows.append({**dasar, "uji": g,
                     "status": "in-domain" if g in latih else "lintas generator",
                     "n": len(ai), "recall_atau_spesifisitas": rec,
                     "balanced_accuracy": (rec + spes) / 2,
                     "roc_auc_vs_manusia": float(roc_auc_score(both.y_true, both.prob))})
    return rows


def per_versi(trk: pd.DataFrame, man: pd.DataFrame, model: str) -> pd.Series:
    """Proporsi benar per versi generator (`algorithm`): recall untuk AI, spesifisitas untuk manusia."""
    d = trk.merge(man[["unique_id", "algorithm"]], on="unique_id", how="left")
    return (d.y_pred == d.y_true).groupby(d.algorithm).mean().rename(model)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="datasets/sonics")
    ap.add_argument("--skenario", default="80_20", choices=["70_30", "80_20", "90_10"])
    ap.add_argument("--config", default="configs/run_xgboost_cw_off.yaml")
    ap.add_argument("--sumber", nargs="+", default=list(GENERATOR), choices=GENERATOR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hanya-evaluasi", action="store_true",
                    help="lewati training, pakai artifact yang sudah ada")
    ap.add_argument("--latih-ulang", action="store_true",
                    help="latih ulang walaupun artifact model sudah ada")
    a = ap.parse_args()
    sk = a.skenario
    d = Path(a.dir) / f"skenario_{sk}"
    sm, fitur = d / "split_manifest.csv", d / "features.npz"
    man = pd.read_csv(sm, keep_default_na=False)
    exp = Path("experiments/sonics") / sk / "lintas_generator"
    exp.mkdir(parents=True, exist_ok=True)

    hasil, versi = [], []
    art = Path("models/sonics") / sk / "xgboost_cw_off"
    pred = Path("experiments/sonics") / sk / "test_xgboost_cw_off" / "predictions_track.csv"
    if pred.exists():
        trk = pd.read_csv(pred)
        hasil += ringkas(trk, "xgboost_cw_off (utama)", list(GENERATOR),
                         load_json(art, "aggregation.json")["track_threshold"])
        versi.append(per_versi(trk, man, "utama (latih suno+udio)"))
    else:
        print(f"!! {pred} belum ada -> model utama tidak ikut ringkasan (jalankan 16 dulu)")

    for src in a.sumber:
        nama = f"xgboost_latih_{src}"
        art = Path("models/sonics") / sk / "lintas_generator" / nama
        out = exp / f"test_{nama}"
        sudah = (art / "aggregation.json").exists()
        if sudah and not a.latih_ulang and not a.hanya_evaluasi:
            print(f"\n>> {art} sudah ada -> training dilewati (pakai --latih-ulang untuk mengulang)")
        if not a.hanya_evaluasi and (a.latih_ulang or not sudah):
            dd = d / "lintas_generator" / f"latih_{src}"
            dd.mkdir(parents=True, exist_ok=True)
            sub = subset_latih(man, src, a.seed)
            sub.to_csv(dd / "split_manifest.csv", index=False, encoding="utf-8")
            simpan_fitur(fitur, dd / "features.npz", set(sub.unique_id))
            dv = sub[sub.split == "dev"]
            print(f"\nlatih {src}: {dv.label.value_counts().to_dict()} "
                  f"(AI: {dv[dv.label == 'ai'].generator_family.value_counts().to_dict()})")
            jalan(S / "09_train_xgboost.py", "--features", dd / "features.npz",
                  "--config", a.config, "--artifact-dir", art,
                  "--run-id", f"sonics_{sk}_latih_{src}",
                  "--dataset-version", f"sonics_{sk}_latih_{src}",
                  "--dataset-final", Path(a.dir) / "terpilih.csv",
                  "--split-manifest", dd / "split_manifest.csv",
                  "--out-val-preds", exp / f"val_{nama}.csv",
                  "--generators-held-out", *[g for g in GENERATOR if g != src])
        if not (art / "aggregation.json").exists():
            raise SystemExit(f"{art} belum ada. Jalankan tanpa --hanya-evaluasi.")
        # data uji UTUH dari manifest skenario, bukan subset -> sama dengan model utama
        jalan(S / "12_evaluate_test.py", "--model", "xgboost", "--artifact-dir", art,
              "--split-manifest", sm, "--features", fitur, "--out-dir", out)
        trk = pd.read_csv(out / "predictions_track.csv")
        hasil += ringkas(trk, nama, [src], load_json(art, "aggregation.json")["track_threshold"])
        versi.append(per_versi(trk, man, f"latih {src}"))

    df = pd.DataFrame(hasil).round(4)
    df.to_csv(exp / "ringkasan.csv", index=False, encoding="utf-8")
    test = man[man.split == "test"]
    pv = pd.concat(versi, axis=1).round(4)
    pv.insert(0, "n", test.groupby("algorithm").size())
    pv.index.name = "versi"
    pv.to_csv(exp / "ringkasan_per_versi.csv", encoding="utf-8")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        teks = (f"LINTAS GENERATOR — XGBoost, skenario {sk.replace('_', ':')}, data uji utuh\n"
                "recall_atau_spesifisitas: recall AI untuk suno/udio, spesifisitas untuk manusia\n"
                "balanced_accuracy & roc_auc: generator itu vs SELURUH manusia uji\n\n"
                + df.to_string(index=False)
                + "\n\nPer versi generator (recall AI; spesifisitas untuk human):\n\n"
                + pv.to_string())
    (exp / "ringkasan.txt").write_text(teks, encoding="utf-8")
    print("\n" + teks)
    print(f"\n-> {exp / 'ringkasan.csv'}\n-> {exp / 'ringkasan_per_versi.csv'}")


if __name__ == "__main__":
    main()
