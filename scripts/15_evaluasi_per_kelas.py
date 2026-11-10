#!/usr/bin/env python3
"""15 — Tampilkan evaluasi: precision, recall, F1-score per kelas + accuracy keseluruhan.

Input  : predictions_track.csv keluaran scripts/12 (kolom y_true, y_pred;
         1 = AI, 0 = orisinil). Satu baris = satu lagu.
Output : tabel di layar + evaluasi_per_kelas.csv & evaluasi_per_kelas.txt
         di folder yang sama dengan predictions_track.csv.
         Kolom: kelas, precision, recall, f1, support, accuracy
         (accuracy = akurasi keseluruhan, nilainya sama di kedua baris;
          confusion matrix ada di .txt).

Rumus metrik ada di ml/evaluation/report.py (satu sumber untuk 12 dan 15).

Contoh:
  python scripts/15_evaluasi_per_kelas.py --pred experiments/sonics/80_20/test_xgboost_cw_off/predictions_track.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import _common  # noqa: F401
from ml.evaluation.report import NAMA, classification_report, format_report


def evaluasi_per_kelas(y_true, y_pred) -> tuple[pd.DataFrame, dict]:
    rep = classification_report(y_true, y_pred)
    df = pd.DataFrame([{"kelas": NAMA[k], **v, "accuracy": rep["accuracy"]}
                       for k, v in rep["per_kelas"].items()],
                      columns=["kelas", "precision", "recall", "f1", "support", "accuracy"])
    return df, rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", required=True, nargs="+", help="satu atau lebih predictions_track.csv")
    a = ap.parse_args()
    for path in map(Path, a.pred):
        trk = pd.read_csv(path)
        df, rep = evaluasi_per_kelas(trk.y_true, trk.y_pred)
        teks = format_report(rep, f"{path.parent.name} — {len(trk)} lagu uji")
        df.to_csv(path.parent / "evaluasi_per_kelas.csv", index=False, encoding="utf-8")
        (path.parent / "evaluasi_per_kelas.txt").write_text(teks, encoding="utf-8")
        print(teks, "\n")


if __name__ == "__main__":
    main()
