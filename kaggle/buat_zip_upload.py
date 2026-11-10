#!/usr/bin/env python3
"""Bungkus datasets/data_mentah jadi ai.zip & orisinil.zip TETAP, supaya upload Kaggle bisa dilanjutkan.

`kaggle datasets create --dir-mode zip` membuat zip di folder sementara bernama acak dan
menghapusnya setelah selesai/gagal. Catatan "lanjutkan upload" milik Kaggle CLI dikunci pada
path + ukuran + waktu modifikasi berkas, jadi upload yang putus SELALU mulai dari nol.
Dengan zip tetap di kaggle/upload/aigm-data-mentah-15k, menjalankan ulang perintah upload yang
sama MELANJUTKAN dari byte terakhir (CLI mengingatnya 6 hari); berkas yang sudah selesai dilewati.

Isi zip sama dengan --dir-mode zip: berkas audio di akar zip (ai.zip -> folder ai/ bila diekstrak).
ZIP_STORED: audio sudah terkompresi, jadi tidak dikompres ulang.
Zip yang sudah ada & isinya cocok TIDAK ditulis ulang -- menulis ulang mengubah waktu modifikasi
dan membatalkan upload yang sedang dilanjutkan.

Contoh:
  python kaggle/buat_zip_upload.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cocok(z: Path, berkas: list[Path]) -> bool:
    """Zip berisi tepat berkas-berkas ini dengan ukuran yang sama (cukup baca direktori zip)."""
    try:
        with zipfile.ZipFile(z) as zf:
            isi = {i.filename: i.file_size for i in zf.infolist()}
    except (zipfile.BadZipFile, OSError):
        return False
    return isi == {f.name: f.stat().st_size for f in berkas}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sumber", default="datasets/data_mentah")
    ap.add_argument("--keluar", default="kaggle/upload/aigm-data-mentah-15k")
    a = ap.parse_args()
    src, out = ROOT / a.sumber, ROOT / a.keluar

    meta = src / "dataset-metadata.json"
    if not meta.exists():
        raise SystemExit(f"{meta} tidak ada. Jalankan dulu: python kaggle/siapkan_data_mentah.py --user <username>")
    out.mkdir(parents=True, exist_ok=True)
    for d in ("ai", "orisinil"):
        berkas = sorted(p for p in (src / d).iterdir() if p.is_file())
        z = out / f"{d}.zip"
        if z.exists() and cocok(z, berkas):
            print(f"{z.name}: sudah ada dan isinya cocok -> dipakai apa adanya", flush=True)
            continue
        perlu = sum(f.stat().st_size for f in berkas)
        if shutil.disk_usage(out).free < perlu + 2e9:
            raise SystemExit(f"Ruang disk kurang untuk {z.name} ({perlu / 1e9:.1f} GB).")
        print(f"{z.name}: membungkus {len(berkas):,} berkas ({perlu / 1e9:.1f} GB) ...", flush=True)
        tmp = z.with_name(z.name + ".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
            for i, f in enumerate(berkas, 1):
                zf.write(f, f.name)
                if i % 1000 == 0:
                    print(f"  {i:,}/{len(berkas):,}", flush=True)
        os.replace(tmp, z)
    # copy2 mempertahankan waktu modifikasi -> tidak mengganggu upload yang dilanjutkan
    for nama in ("manifest.csv", "dataset-metadata.json"):
        shutil.copy2(src / nama, out / nama)

    print(f"\n-> {out}")
    for p in sorted(out.iterdir()):
        print(f"   {p.name:<24} {p.stat().st_size / 1e9:6.2f} GB")
    print("\nUpload (kalau terputus, jalankan perintah yang SAMA lagi -> dilanjutkan):")
    print(f'  python -m kaggle datasets create -p "{Path(a.keluar.replace("/", os.sep))}"')


if __name__ == "__main__":
    main()
