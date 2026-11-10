#!/usr/bin/env python3
"""06d — Preprocessing SEMUA kandidat -> fitur XGBoost + log-mel (tanpa menyimpan audio).

Membaca : datasets/sonics/kandidat.csv (dari 07k)
Menulis : datasets/sonics/mel/{ai,real}/<unique_id>.npy   log-mel float16, (4, 128, T)
          datasets/sonics/fitur_shard/shard_<n>.npz        fitur 31 dimensi per segmen
          datasets/sonics/preprocessing_log.csv

Kenapa tidak menyimpan audio terproses (.npy segmen) seperti eksperimen lain:
  ~98.000 lagu x 2,56 MB = ~251 GB, melebihi sisa disk. Yang benar-benar
  dibutuhkan model hanyalah fitur (XGBoost) dan log-mel (ResNet), yang
  keduanya dihitung dari segmen yang SAMA di sini, jadi kedua model tetap
  menerima input dari audio yang identik.

Rantai preprocessing = fungsi kontrak yang juga dipakai web/inference:
  ml.preprocessing.audio.load_and_normalize -> ml.data.segmenter.segment_audio
  -> ml.features.aggregate.segment_feature_matrix (XGBoost)
  -> ml.preprocessing.spectral.log_mel (ResNet)
log-mel disimpan float16 (resolusi ~0,06 dB pada -80 dB; nilai dB berada di
[-80, 0]). Selisih terhadap float32 jauh di bawah variasi antar-lagu.

Keseimbangan: kandidat tiap kelas diacak (seed 42) lalu diproses bergiliran
per batch dengan jumlah yang sama, jadi hasil yang dihentikan di tengah jalan
pun tetap hampir seimbang. Setelah kelas yang lebih kecil habis, kelas lain
hanya diproses sampai jumlah OK-nya menyamai. Aman dihentikan & dilanjutkan.
"""
from __future__ import annotations

import argparse
import os
import signal
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import _common  # noqa: F401

KOLOM_LOG = ["unique_id", "label", "status", "tahap_gagal", "pesan", "durasi_setelah_proses",
             "mel_path", "shard", "waktu_utc"]
_CFG = _OUT = None
_ZIP: dict = {}


def _init(config: str, out: str) -> None:
    global _CFG, _OUT
    import signal

    # Ctrl+C hanya ditangani proses utama. Tanpa ini setiap worker ikut mati,
    # Pool menyalakan worker baru yang ikut terkena Ctrl+C saat start, dan
    # terminal dibanjiri "Fatal Python error: init_import_site".
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from ml.config.loader import load_experiment

    _CFG = load_experiment(config)
    _OUT = Path(out)


def _audio(d: dict, tmpdir: str) -> tuple[str, str | None]:
    """Kembalikan path audio; ekstrak sementara dari zip bila perlu."""
    m = d.get("zip_member")
    if isinstance(m, str) and m:
        z = _ZIP.get(d["zip_file"]) or _ZIP.setdefault(d["zip_file"], zipfile.ZipFile(d["zip_file"]))
        tmp = os.path.join(tmpdir, Path(m).name)
        with open(tmp, "wb") as fh:
            fh.write(z.read(m))
        return tmp, tmp
    return d["path"], None


def kerjakan(d: dict) -> dict:
    """Satu lagu -> baris log + fitur. Tidak pernah melempar exception."""
    from ml.data.segmenter import segment_audio
    from ml.features.aggregate import segment_feature_matrix
    from ml.preprocessing.audio import load_and_normalize
    from ml.preprocessing.spectral import log_mel

    p, f, m = _CFG.preprocess, _CFG.features, _CFG.mel
    log = {k: "" for k in KOLOM_LOG}
    log.update(unique_id=d["unique_id"], label=d["label"],
               waktu_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    tahap, sementara, X = "ambil_audio", None, None
    try:
        with tempfile.TemporaryDirectory() as td:
            path, sementara = _audio(d, td)
            if not Path(path).exists():
                raise FileNotFoundError("berkas tidak ditemukan")
            tahap = "preprocess"
            y = load_and_normalize(path, p)                  # FUNGSI KONTRAK
            log["durasi_setelah_proses"] = round(len(y) / p.sample_rate, 3)
        tahap = "segmentasi"
        segs = segment_audio(y, p)                           # FUNGSI KONTRAK
        if segs.shape[0] != p.n_segments:
            raise ValueError(f"terlalu pendek: {log['durasi_setelah_proses']} s "
                             f"-> {segs.shape[0]} segmen, butuh {p.n_segments}")
        tahap = "fitur"
        X = segment_feature_matrix(segs, p, f).astype(np.float32)
        tahap = "mel"
        mel = np.stack([log_mel(s, p, m) for s in segs]).astype(np.float16)
        dst = _OUT / d["label"] / f"{d['unique_id']}.npy"
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.save(dst, mel)
        log.update(status="OK", mel_path=str(dst))
    except Exception as e:  # noqa: BLE001 -- dicatat, bukan dihentikan
        log.update(status="GAGAL", tahap_gagal=tahap, pesan=f"{type(e).__name__}: {e}"[:300])
        X = None
    return {"log": log, "X": X}


def _antrean(kand: pd.DataFrame, sudah: set, ok: dict, n_batch: int, maks: int | None) -> list[dict]:
    sisa = {lab: kand[(kand.label == lab) & ~kand.unique_id.isin(sudah)]
            for lab in ("ai", "real")}
    habis = {lab: sisa[lab].empty or (maks is not None and ok[lab] >= maks) for lab in sisa}
    q = []
    for lab, lain in (("ai", "real"), ("real", "ai")):
        if habis[lab]:
            continue
        if habis[lain]:
            # kelas lain sudah habis -> proses hanya sampai menyamai
            kurang = ok[lain] - ok[lab]
            if kurang <= 0:
                continue
            q += sisa[lab].head(min(n_batch, kurang)).to_dict("records")
        else:
            q += sisa[lab].head(n_batch).to_dict("records")
    return q


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="datasets/sonics")
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--batch", type=int, default=250, help="lagu per kelas per putaran")
    ap.add_argument("--maks-per-kelas", type=int, default=None, help="hanya untuk uji coba")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batas-detik", type=float, default=0, help="0 = sampai selesai")
    a = ap.parse_args()

    d = Path(a.dir)
    kand = pd.read_csv(d / "kandidat.csv", low_memory=False, keep_default_na=False)
    rng = np.random.default_rng(a.seed)
    kand = pd.concat([kand[kand.label == lab].iloc[rng.permutation(int((kand.label == lab).sum()))]
                      for lab in ("ai", "real")], ignore_index=True)

    log_path, shard_dir = d / "preprocessing_log.csv", d / "fitur_shard"
    shard_dir.mkdir(parents=True, exist_ok=True)
    log = (pd.read_csv(log_path, low_memory=False, keep_default_na=False)
           if log_path.exists() else pd.DataFrame(columns=KOLOM_LOG))
    sudah = set(log.unique_id)
    ok = {lab: int(((log.label == lab) & (log.status == "OK")).sum()) for lab in ("ai", "real")}
    n_shard = len(list(shard_dir.glob("shard_*.npz")))
    t0 = time.time()
    print(f"mulai: OK ai {ok['ai']:,} | real {ok['real']:,} | sudah dicoba {len(sudah):,} "
          f"| kandidat {kand.label.value_counts().to_dict()}", flush=True)

    from multiprocessing import Pool
    pool = Pool(a.workers, initializer=_init, initargs=(a.config, str(d / "mel")))
    try:
        while True:
            q = _antrean(kand, sudah, ok, a.batch, a.maks_per_kelas)
            if not q or (a.batas_detik and time.time() - t0 > a.batas_detik):
                break
            hasil = pool.map(kerjakan, q, chunksize=4)
            # Ctrl+C ditunda selama menulis shard + log supaya baris CSV tidak terpotong
            sinyal_lama = signal.signal(signal.SIGINT, signal.SIG_IGN)
            berhasil = [h for h in hasil if h["log"]["status"] == "OK"]
            nama = f"shard_{n_shard:05d}.npz"
            if berhasil:
                X = np.stack([h["X"] for h in berhasil])           # (n, 4, 31)
                ids = np.array([h["log"]["unique_id"] for h in berhasil])
                np.savez(shard_dir / nama, X=X, unique_id=ids.astype(f"<U{max(map(len, ids))}"))
                n_shard += 1
            baris = []
            for h in hasil:
                h["log"]["shard"] = nama if h["log"]["status"] == "OK" else ""
                baris.append(h["log"])
            # shard ditulis SEBELUM log: kalau terhenti di antaranya, lagu diulang
            # dan duplikat di shard dibuang saat penggabungan (07l).
            baru = pd.DataFrame(baris, columns=KOLOM_LOG)
            baru.to_csv(log_path, mode="a", header=not log_path.exists() or log_path.stat().st_size == 0,
                        index=False, encoding="utf-8")
            sudah |= set(baru.unique_id)
            for lab in ok:
                ok[lab] += int(((baru.label == lab) & (baru.status == "OK")).sum())
            signal.signal(signal.SIGINT, sinyal_lama)
            el = time.time() - t0
            print(f"  OK ai {ok['ai']:,} | real {ok['real']:,} | gagal batch ini "
                  f"{int((baru.status != 'OK').sum())} | {el / 60:.1f} menit", flush=True)
        pool.close()
    except KeyboardInterrupt:
        pool.terminate()
        print("\nDihentikan. Progres tersimpan sampai putaran terakhir yang selesai "
              f"(OK ai {ok['ai']:,} | real {ok['real']:,}). Jalankan perintah yang sama untuk melanjutkan.")
        return
    finally:
        pool.join()

    print(f"selesai: OK ai {ok['ai']:,} | real {ok['real']:,}  -> seimbang N = {min(ok.values()):,}")
    if ok["ai"] != ok["real"]:
        print("Jumlah OK belum sama -- jalankan ulang perintah ini untuk melanjutkan.")


if __name__ == "__main__":
    main()
