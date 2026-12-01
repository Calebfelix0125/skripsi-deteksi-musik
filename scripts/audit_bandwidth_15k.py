"""Hitung ulang 'common Nyquist' (persentil 1% rolloff-99%) untuk dataset 15k -- HANYA MENGUKUR.

Metode sama persis dengan audit proyek awal (aigm-detection/ml/data/validator.py):
  - audio dimuat pada sample rate ASLI (librosa.load sr=None, mono)
  - STFT n_fft 2048, hop 512 atas seluruh berkas
  - rolloff-99% per frame, lalu median antar-frame -> rolloff99_hz per berkas
  - berkas dengan RMS < -70 dBFS dianggap hening (tidak dihitung)
  - common_nyquist_hz = persentil 1% rolloff99_hz semua berkas valid
Nilai ini TIDAK diterapkan ke konfigurasi; lowpass_hz tetap 3054.

Jalankan dari folder proyek:
    python scripts/audit_bandwidth_15k.py
Bisa dihentikan dan dijalankan ulang: berkas yang sudah diukur tidak dihitung lagi.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

MANIFEST = "experiments/aigm15k/kaggle_v1/hasil/split_manifest.csv"
DATA = "datasets/data_mentah"
KOLOM = ["file", "label", "sumber", "generator", "sr_asli", "durasi_detik", "rolloff99_hz", "rms_dbfs", "galat"]
LOWPASS_SEKARANG = 3054.0


def ukur(item):
    """Satu berkas -> baris hasil. Sama dengan validator.spectral_stats proyek awal."""
    warnings.filterwarnings("ignore")
    import librosa
    import numpy as np

    file, label, sumber, generator = item
    baris = {"file": file, "label": label, "sumber": sumber, "generator": generator,
             "sr_asli": "", "durasi_detik": "", "rolloff99_hz": "", "rms_dbfs": "", "galat": ""}
    try:
        y, sr = librosa.load(os.path.join(DATA, file), sr=None, mono=True)
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        roll = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.99)
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
        baris.update(sr_asli=sr, durasi_detik=round(len(y) / sr, 2), rolloff99_hz=round(float(np.median(roll)), 1),
                     rms_dbfs=round(20.0 * np.log10(rms + 1e-12), 2))
    except Exception as e:  # noqa: BLE001
        baris["galat"] = repr(e)[:200]
    return baris


def ringkas(keluar: Path):
    import numpy as np
    import pandas as pd

    d = pd.read_csv(keluar)
    ok = d[(d.galat.isna()) & d.rolloff99_hz.notna() & (d.rms_dbfs >= -70)]
    print(f"\nberkas diukur: {len(d):,} | valid: {len(ok):,} | gagal: {int(d.galat.notna().sum())} | "
          f"hening (< -70 dBFS): {int((d.rms_dbfs < -70).sum())}")
    q = float(np.quantile(ok.rolloff99_hz, 0.01))
    print(f"\n>>> common_nyquist_hz (persentil 1%) dataset 15k: {q:,.1f} Hz   (dipakai sekarang: {LOWPASS_SEKARANG:,.0f} Hz)")
    for p in (0.005, 0.01, 0.02, 0.05, 0.10):
        print(f"    persentil {p * 100:>4.1f}%: {np.quantile(ok.rolloff99_hz, p):>9,.1f} Hz")
    print(f"    berkas dengan rolloff99 < {LOWPASS_SEKARANG:,.0f} Hz: {int((ok.rolloff99_hz < LOWPASS_SEKARANG).sum())} "
          f"({(ok.rolloff99_hz < LOWPASS_SEKARANG).mean() * 100:.2f}%)")
    pd.set_option("display.width", 200)
    for kol in ("sumber", "generator"):
        g = ok.groupby(["label", kol]).rolloff99_hz.describe(percentiles=[0.01, 0.5])
        g = g[["count", "min", "1%", "50%", "max"]].round(0).sort_values("1%")
        print(f"\nrolloff99 per {kol} (Hz):\n{g.astype({'count': int}).to_string()}")
    print("\nsample rate asli per sumber:")
    print(pd.crosstab(ok.sumber, ok.sr_asli).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keluar", default="experiments/aigm15k/audit_bandwidth_15k/rolloff99.csv")
    ap.add_argument("--pekerja", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--batas", type=int, default=0, help="uji coba: hanya N berkas pertama per sumber")
    ap.add_argument("--ringkas-saja", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    from multiprocessing import Pool

    keluar = Path(a.keluar)
    keluar.parent.mkdir(parents=True, exist_ok=True)
    if a.ringkas_saja:
        ringkas(keluar)
        return
    m = pd.read_csv(MANIFEST, keep_default_na=False)
    if a.batas:
        m = m.groupby("sumber").head(a.batas)
    selesai = set(pd.read_csv(keluar).file) if keluar.exists() else set()
    antrean = [(f, l, s, g) for f, l, s, g in zip(m.file, m.label, m.sumber, m.generator) if f not in selesai]
    print(f"total {len(m):,} berkas | sudah {len(selesai):,} | sisa {len(antrean):,} | pekerja {a.pekerja}", flush=True)
    if antrean:
        baru = not keluar.exists()
        mulai = time.time()
        with open(keluar, "a", newline="", encoding="utf-8") as fh, Pool(a.pekerja) as pool:
            w = csv.DictWriter(fh, fieldnames=KOLOM)
            if baru:
                w.writeheader()
            for n, baris in enumerate(pool.imap_unordered(ukur, antrean, chunksize=4), 1):
                w.writerow(baris)
                if n % 200 == 0 or n == len(antrean):
                    fh.flush()
                    laju = n / (time.time() - mulai)
                    print(f"{n:,}/{len(antrean):,} | {laju:.1f} berkas/detik | sisa ~{(len(antrean) - n) / laju / 60:.0f} menit", flush=True)
    ringkas(keluar)


if __name__ == "__main__":
    sys.exit(main())
