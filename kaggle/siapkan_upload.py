#!/usr/bin/env python3
"""Siapkan dua dataset Kaggle untuk kaggle/train_resnet_cw_off_80_20.ipynb.

  aigm-sonics-kode : kaggle/upload/aigm-sonics-kode/kode.zip
                     (scripts/, ml/, configs/, terpilih.csv, split skenario 80:20)
  aigm-sonics-mel  : datasets/sonics/mel (ai/, real/), ~50 GB

Script ini hanya MENYIAPKAN folder + dataset-metadata.json dan memeriksa bahwa
semua log-mel di split_manifest 80:20 ada. Upload-nya dengan Kaggle CLI
(perintah dicetak di akhir).

Contoh:
  python kaggle/siapkan_upload.py --user <username_kaggle>
"""
from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SK = "80_20"
ISI_KODE = ("scripts", "ml", "configs", "datasets/sonics/terpilih.csv",
            f"datasets/sonics/skenario_{SK}/split_manifest.csv",
            f"datasets/sonics/skenario_{SK}/split_summary.json")


def metadata(folder: Path, user: str, slug: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]},
        indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--user", required=True, help="username Kaggle Anda")
    a = ap.parse_args()

    # --- log-mel: pastikan lengkap SEBELUM upload ~50 GB ---------------------
    mel = ROOT / "datasets/sonics/mel"
    sm = pd.read_csv(ROOT / f"datasets/sonics/skenario_{SK}/split_manifest.csv", usecols=["mel_path"])
    rel = sm.mel_path.str.replace("\\", "/", regex=False)
    ada = {d.name: set(os.listdir(d)) for d in mel.iterdir() if d.is_dir()}
    hilang = [p for p in rel if Path(p).name not in ada.get(Path(p).parent.name, ())]
    if hilang:
        raise SystemExit(f"{len(hilang):,} log-mel di split_manifest tidak ada di {mel}, "
                         f"mis. {hilang[:3]}. Jalankan dulu scripts/06d_proses_fitur_mel.py.")
    print(f"log-mel lengkap: {len(rel):,} berkas di split_manifest "
          f"({', '.join(f'{k} {len(v):,}' for k, v in ada.items())} di {mel})")

    # --- kode -----------------------------------------------------------------
    out = ROOT / "kaggle/upload/aigm-sonics-kode"
    out.mkdir(parents=True, exist_ok=True)
    z = out / "kode.zip"
    n = 0
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in ISI_KODE:
            p = ROOT / item
            berkas = [p] if p.is_file() else sorted(
                f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
            for f in berkas:
                # as_posix: path di dalam zip pakai '/', supaya benar saat diekstrak di Linux
                zf.write(f, f.relative_to(ROOT).as_posix())
                n += 1
    metadata(out, a.user, "aigm-sonics-kode")
    metadata(mel, a.user, "aigm-sonics-mel")
    print(f"kode.zip: {n} berkas, {z.stat().st_size / 1e6:.1f} MB -> {z}")

    print("\nUpload (dataset private secara default):")
    print(f'  kaggle datasets create -p "{out}"')
    print(f'  kaggle datasets create -p "{mel}" --dir-mode zip')
    print("\nCatatan: --dir-mode zip membuat ai.zip & real.zip sementara (~50 GB) di folder TEMP.")


if __name__ == "__main__":
    main()
