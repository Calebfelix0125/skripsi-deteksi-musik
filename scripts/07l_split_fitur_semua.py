#!/usr/bin/env python3
"""07l — Pilih data SEIMBANG, buat split 70:30 / 80:20 / 90:10, dan susun features.npz.

Membaca : datasets/sonics/kandidat.csv, preprocessing_log.csv, fitur_shard/*.npz (dari 06d)
Menulis : datasets/sonics/terpilih.csv
          datasets/sonics/features_all.npz
          datasets/sonics/skenario_<x>/split_manifest.csv, split_summary.json, features.npz

Seimbang : N = min(OK_ai, OK_real). Semua lagu OK dari kelas yang lebih kecil
           dipakai; kelas yang lebih besar diambil acak N lagu (seed 42).
Split    : per lagu, stratifikasi kelas (label).
           Di dalam latih 5 fold, fold 0 = validasi.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

import _common

SKENARIO = {"70_30": 0.30, "80_20": 0.20, "90_10": 0.10}   # nama -> porsi uji

KOLOM = ["unique_id", "path", "label", "group_id", "generator_family", "source_id", "role",
         "conditioning", "artist", "mel_path", "algorithm", "label_sonics", "genre_resmi",
         "vokal_metadata"]


def pilih(kand: pd.DataFrame, log: pd.DataFrame, seed: int, maks: int | None) -> pd.DataFrame:
    ok = log[log.status == "OK"].drop_duplicates("unique_id", keep="last")
    df = kand.merge(ok[["unique_id", "mel_path", "shard"]], on="unique_id", how="inner")
    n_ok = df.label.value_counts()
    n = min(int(n_ok.get("ai", 0)), int(n_ok.get("real", 0)), maks or 10**9)
    if n == 0:
        raise SystemExit(f"Belum ada data seimbang: OK per kelas = {n_ok.to_dict()}. Jalankan 06d dulu.")
    rng = np.random.default_rng(seed)
    sel = pd.concat([g.sort_values("unique_id").iloc[np.sort(rng.choice(len(g), n, replace=False))]
                     for _, g in df.groupby("label")], ignore_index=True)
    sel["artist"] = sel.artist.fillna("").astype(str)
    sel["group_id"] = np.where(sel.label == "real", "artis:" + sel.artist.str.lower().str.strip(),
                               "ai:" + sel.unique_id.astype(str))
    sel["source_id"] = sel.unique_id
    sel["role"] = np.where(sel.label == "ai", "ai", "human")
    sel["conditioning"] = np.where(sel.label == "ai", sel.label_sonics, "human")
    return sel[KOLOM + ["shard"]]


def buat_split(sel: pd.DataFrame, test_size: float, n_folds: int, seed: int) -> pd.DataFrame:
    """Per lagu, stratifikasi kelas. Di dalam latih: n_folds fold, fold 0 = validasi."""
    df = sel.copy().reset_index(drop=True)
    dev_i, test_i = train_test_split(df.index, test_size=test_size,
                                     stratify=df.label, random_state=seed)
    df["split"] = "dev"; df.loc[test_i, "split"] = "test"
    df["fold"] = -1
    dev = df.loc[np.sort(dev_i)]
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(skf.split(dev, dev.label)):
        df.loc[dev.index[va], "fold"] = k
    return df.sort_values(["split", "label", "unique_id"]).reset_index(drop=True)


def ringkas(x: pd.DataFrame) -> dict:
    return {"n": int(len(x)), "per_kelas": x.label.value_counts().sort_index().to_dict(),
            "ai_per_generator": x[x.label == "ai"].generator_family.value_counts().to_dict(),
            "ai_per_label_sonics": x[x.label == "ai"].label_sonics.value_counts().to_dict(),
            "real_per_genre": x[x.label == "real"].genre_resmi.fillna("").replace("", "(tanpa genre)")
                                .value_counts().to_dict()}


def fitur(sel: pd.DataFrame, shard_dir: Path, cfg_path: str) -> tuple[np.ndarray, list[str]]:
    from ml.config.loader import load_experiment
    from ml.features.aggregate import aggregated_feature_names

    names = aggregated_feature_names(load_experiment(cfg_path).features)
    perlu = set(sel.unique_id)
    peta = {}
    for sh in sorted(sel.shard.unique()):
        z = np.load(shard_dir / sh, allow_pickle=False)
        for uid, x in zip(z["unique_id"], z["X"]):
            if uid in perlu:
                peta[str(uid)] = x               # duplikat (run terhenti) -> ambil yang terakhir
    hilang = perlu - set(peta)
    if hilang:
        raise SystemExit(f"{len(hilang)} lagu OK tidak punya fitur di shard, mis. {sorted(hilang)[:3]}")
    X = np.stack([peta[u] for u in sel.unique_id])   # (n, 4, 31)
    if X.shape[2] != len(names):
        raise SystemExit(f"dimensi fitur {X.shape[2]} != {len(names)} (config berbeda dengan 06d?)")
    return X, names


def simpan_npz(path: Path, X: np.ndarray, names: list[str], df: pd.DataFrame) -> None:
    n_seg = X.shape[1]
    meta = pd.DataFrame({
        "unique_id": np.repeat(df.unique_id.to_numpy(), n_seg),
        "segment_index": np.tile(np.arange(n_seg), len(df)),
        **{c: np.repeat(df[c].to_numpy(), n_seg)
           for c in ("label", "group_id", "generator_family", "source_id", "conditioning", "split")},
        "fold": np.repeat(df.fold.astype(int).to_numpy(), n_seg),
    })
    np.savez_compressed(path, X=X.reshape(-1, X.shape[2]).astype(np.float32),
                        feature_names=_common.portable_names(names),
                        meta=_common.to_portable_records(meta))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="datasets/sonics")
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--maks-per-kelas", type=int, default=None, help="kosong = semua (seimbang)")
    ap.add_argument("--skenario", nargs="+", default=list(SKENARIO), choices=list(SKENARIO))
    a = ap.parse_args()
    d = Path(a.dir)

    kand = pd.read_csv(d / "kandidat.csv", low_memory=False, keep_default_na=False)
    log = pd.read_csv(d / "preprocessing_log.csv", low_memory=False, keep_default_na=False)
    sel = pilih(kand, log, a.seed, a.maks_per_kelas)
    X, names = fitur(sel, d / "fitur_shard", a.config)
    sel = sel.drop(columns="shard")
    print(f"terpilih: {sel.label.value_counts().to_dict()}  | fitur {X.shape}")

    tp = sel.copy(); tp["split"] = "all"; tp["fold"] = -1
    tp.to_csv(d / "terpilih.csv", index=False, encoding="utf-8")
    simpan_npz(d / "features_all.npz", X, names, tp)
    pos = {u: i for i, u in enumerate(sel.unique_id)}

    for nama in a.skenario:
        df = buat_split(sel, SKENARIO[nama], a.n_folds, a.seed)
        out = d / f"skenario_{nama}"; out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "split_manifest.csv", index=False, encoding="utf-8")
        simpan_npz(out / "features.npz", X[[pos[u] for u in df.unique_id]], names, df)
        dv = df[df.split == "dev"]
        info = {"skenario": nama, "seed": a.seed, "stratifikasi": "label",
                "latih_total": ringkas(dv), "latih_fold_1_4": ringkas(dv[dv.fold != 0]),
                "validasi_fold_0": ringkas(dv[dv.fold == 0]),
                "uji": ringkas(df[df.split == "test"]),
                "vokal_metadata_uji": {lab: g.vokal_metadata.replace("", "(tak diketahui)")
                                       .value_counts().to_dict()
                                       for lab, g in df[df.split == "test"].groupby("label")}}
        (out / "split_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"skenario {nama}: latih {len(dv):,} (val fold0 {int((dv.fold == 0).sum()):,}) | "
              f"uji {int((df.split == 'test').sum()):,}  -> {out}")


if __name__ == "__main__":
    main()
