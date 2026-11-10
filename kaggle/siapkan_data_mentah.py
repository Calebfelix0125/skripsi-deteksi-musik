#!/usr/bin/env python3
"""Susun 2 folder DATA MENTAH (audio asli, belum diproses) untuk notebook Kaggle
kaggle/aigm_15k_praproses_sampai_evaluasi.ipynb, plus dataset kode ml/.

  datasets/data_mentah/ai/        7.500 audio AI
                                    = SELURUH Echoes yang lolos cek + SONICS acak (sisanya)
  datasets/data_mentah/orisinil/  7.500 audio orisinil
                                    = 3.750 FMA large acak + 3.750 MTG-Jamendo acak
  datasets/data_mentah/manifest.csv   satu baris per berkas (sumber, asal, generator, genre, artis)
  kaggle/upload/aigm-kode-ml/kode.zip ml/ + configs/

Cek teknis, berlaku untuk KEEMPAT sumber. Berkas lolos bila:
  1. ffmpeg mendekode seluruh berkas tanpa satu pun error   -> tidak rusak sebagian
  2. durasi hasil decode >= 98% durasi metadata             -> tidak terpotong
     (Echoes, SONICS, Jamendo; FMA large tidak punya durasi klip di metadata)
  3. masih 4 segmen x 5 s (window 20 s) setelah trim hening -> syarat 06d
  4. RMS window 20 s di tengah >= -60 dBFS                  -> tidak hening
Ambang 2 & 4 dikalibrasi pada 450 berkas asli Echoes/SONICS/FMA: rasio terendah
0,997 dan RMS terpelan -40,6 dBFS. MemoryError BUKAN gagal: berkasnya diulang
satu per satu. Yang gagal diganti lagu acak lain dari sumber yang sama; Echoes
yang gagal diganti SONICS. Hasil cek disimpan, jadi script aman dihentikan &
dijalankan ulang.

Jamendo: mirror Hugging Face rkstgr/mtg-jamendo (55.701 lagu = raw_30s resmi), karena
server resmi (cdn.freesound.org) menolak koneksi baru (HTTP 503) saat script ini dibuat.
KETERBATASAN: mirror ini di-encode ulang pihak ketiga dari MP3 320 kbps resmi ke
Opus 48 kHz stereo (~60 kbps), jadi hanya bagian Jamendo yang melewati codec Opus.
Isi arsip mirror ini MENGGEROMBOL per genre & artis (arsip train/0: 100% lagu tanpa
genre, 78 artis per 235 lagu), jadi lagu TIDAK diambil per arsip. Script membaca posisi
setiap lagu di 222 arsip .tar lewat HTTP Range (~1,5 KB per lagu, disimpan di
jamendo_hf/indeks/), mengacak SELURUH 55.701 lagu (seed 42), lalu hanya mengunduh lagu
yang terpilih sampai 3.750 lagu lolos cek.
Berkas di data_mentah adalah hardlink (Echoes, SONICS, FMA folder, Jamendo) atau
salinan (FMA dari zip) -- tidak memakan ruang dua kali. Folder datasets/jamendo_hf
boleh dihapus setelah upload.

Contoh:
  python kaggle/siapkan_data_mentah.py --user <username_kaggle>
"""
from __future__ import annotations

import argparse
import ast
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ECHOES_MANIFEST = "../aigm-detection/datasets/aigm_v1/manifest_ai.csv"
ECHOES_ROOT = "../aigm-detection/datasets/aigm_v1/raw/Echoes"
JAMENDO_HF = "https://huggingface.co/datasets/rkstgr/mtg-jamendo/"
JAMENDO_HF_API = "https://huggingface.co/api/datasets/rkstgr/mtg-jamendo/tree/main/data/"
RASIO_DURASI_MIN = 0.98     # decode / metadata; berkas utuh di kalibrasi: >= 0,997
RMS_MIN_DBFS = -60.0        # window 20 s; lagu terpelan di kalibrasi: -40,6 dBFS
SUMBER = ("echoes", "sonics", "fma", "jamendo")
KOLOM = ["file", "label", "sumber", "id_asal", "path_asal", "zip_member", "generator",
         "genre", "artist", "durasi_detik", "rms_dbfs"]
_P = _FFMPEG = None
_ZIP: dict = {}


# --- cek teknis (dijalankan di worker) ---------------------------------------
def _init(config: str) -> None:
    global _P, _FFMPEG
    from ml.config.loader import load_experiment

    _P = load_experiment(config).preprocess
    _FFMPEG = shutil.which("ffmpeg")


def cek(item: dict) -> dict:
    """item: kunci, path_asal, zip_member, durasi_meta. lolos=None berarti MemoryError (ulangi)."""
    from ml.data.segmenter import segment_audio
    from ml.preprocessing.audio import decode, load_and_normalize, trim_silence

    h = {"kunci": item["kunci"], "lolos": False, "durasi": float("nan"),
         "rms_dbfs": float("nan"), "pesan": ""}
    try:
        with tempfile.TemporaryDirectory() as td:
            path = item["path_asal"]
            if item["zip_member"]:
                z = _ZIP.get(path) or _ZIP.setdefault(path, zipfile.ZipFile(path))
                path = os.path.join(td, Path(item["zip_member"]).name)
                with z.open(item["zip_member"]) as src, open(path, "wb") as f:
                    shutil.copyfileobj(src, f)

            # 1. audio tidak rusak
            e = subprocess.run([_FFMPEG, "-nostdin", "-v", "error", "-i", path, "-f", "null", "-"],
                               capture_output=True, text=True, errors="replace",
                               stdin=subprocess.DEVNULL, timeout=600)
            err = [x for x in e.stderr.splitlines() if x.strip()]
            if e.returncode != 0 or err:
                return {**h, "pesan": f"ffmpeg {len(err)} error: {err[0] if err else e.returncode}"[:200]}

            # 2. terpotong
            y = decode(path, _P.sample_rate)
            asli, meta = len(y) / _P.sample_rate, item["durasi_meta"]
            if np.isfinite(meta) and asli < RASIO_DURASI_MIN * meta and meta - asli > 1:
                return {**h, "pesan": f"terpotong: {asli:.1f} s dari {meta:.1f} s di metadata"}

            # 3. durasi tidak terlalu pendek
            y = trim_silence(y, _P.silence_trim_top_db)
            h["durasi"] = round(len(y) / _P.sample_rate, 2)
            if h["durasi"] < _P.window_sec + 0.5:
                if segment_audio(load_and_normalize(path, _P), _P).shape[0] != _P.n_segments:
                    return {**h, "pesan": f"terlalu pendek setelah trim ({h['durasi']:.1f} s)"}

            # 4. tidak hening
            win = int(_P.window_sec * _P.sample_rate)
            mid = y[max(0, (len(y) - win) // 2):][:win].astype(np.float64)
            h["rms_dbfs"] = round(float(20 * np.log10(np.sqrt(np.mean(mid ** 2)) + 1e-12)), 1)
            if h["rms_dbfs"] < RMS_MIN_DBFS:
                return {**h, "pesan": f"hening: RMS {h['rms_dbfs']:.1f} dBFS"}
            return {**h, "lolos": True}
    except MemoryError:
        return {**h, "lolos": None, "pesan": "MemoryError"}
    except Exception as e:  # noqa: BLE001 -- dicatat sebagai gagal
        return {**h, "pesan": f"{type(e).__name__}: {e}"[:200]}


class Pemeriksa:
    """Cek teknis dengan cache CSV (kunci -> hasil cek)."""

    def __init__(self, cache: Path, config: str, workers: int):
        self.cache, self.config, self.workers = cache, config, workers
        self.hasil = ({r["kunci"]: r for r in pd.read_csv(cache).to_dict("records")}
                      if cache.exists() else {})
        self.pool = None

    def _jalankan(self, items: list[dict]) -> list[dict]:
        if self.workers <= 1:
            _init(self.config)
            return [cek(it) for it in items]
        if self.pool is None:
            from multiprocessing import Pool
            self.pool = Pool(self.workers, initializer=_init, initargs=(self.config,))
        return self.pool.map(cek, items, chunksize=2)

    def lolos(self, items: list[dict], label: str) -> list[bool]:
        baru = list({it["kunci"]: it for it in items if it["kunci"] not in self.hasil}.values())
        for i in range(0, len(baru), 200):
            potong = baru[i:i + 200]
            rows = self._jalankan(potong)
            ulang = [it for it, r in zip(potong, rows) if r["lolos"] is None]
            if ulang:                                # kehabisan RAM -> ulangi satu per satu
                print(f"  {len(ulang)} berkas kehabisan memori -> diulang satu per satu", flush=True)
                _init(self.config)
                kedua = {it["kunci"]: cek(it) for it in ulang}
                rows = [kedua.get(r["kunci"], r) for r in rows]
                masih = [r["kunci"] for r in rows if r["lolos"] is None]
                if masih:
                    raise SystemExit(f"Tetap kehabisan memori pada {len(masih)} berkas, mis. {masih[:2]}. "
                                     "Tutup aplikasi lain atau kecilkan --workers, lalu jalankan ulang.")
            pd.DataFrame(rows).to_csv(self.cache, mode="a", index=False, encoding="utf-8",
                                      header=not self.cache.exists())
            self.hasil.update({r["kunci"]: r for r in rows})
            gagal = [r["pesan"] for r in rows if not r["lolos"]]
            print(f"  cek {label}: {min(i + 200, len(baru)):,}/{len(baru):,} "
                  f"(gagal di potongan ini: {len(gagal)}{', mis. ' + gagal[0][:70] if gagal else ''})",
                  flush=True)
        return [bool(self.hasil[it["kunci"]]["lolos"]) for it in items]

    def tutup(self) -> None:
        if self.pool is not None:
            self.pool.close()


def ambil(pem: Pemeriksa, df: pd.DataFrame, k: int, label: str, wajib: bool = True) -> pd.DataFrame:
    """Cek kandidat (urutan df = urutan acak) per potongan sampai k yang lolos."""
    hasil, i = [], 0
    while sum(map(len, hasil)) < k and i < len(df):
        part = df.iloc[i:i + int((k - sum(map(len, hasil))) * 1.05) + 10]
        i += len(part)
        hasil.append(part[pem.lolos(part.to_dict("records"), label)])
    out = pd.concat(hasil) if hasil else df.head(0)
    if wajib and len(out) < k:
        raise SystemExit(f"{label}: hanya {len(out):,} kandidat lolos cek, butuh {k:,}.")
    return out.head(k)


# --- Jamendo -----------------------------------------------------------------
def _ambil(url: str, dst: Path) -> None:
    """Unduh dengan resume (Range). Ulangi otomatis saat koneksi putus."""
    part, gagal = dst.with_name(dst.name + ".part"), 0
    while True:
        ada = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={ada}-"} if ada else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if ada and r.status != 206:          # server mengabaikan Range -> ulang dari nol
                    ada = 0
                    part.unlink()
                total = ada + int(r.headers.get("Content-Length", 0))
                t0 = t_cetak = time.time()
                n0 = ada
                with open(part, "ab") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        ada += len(chunk)
                        gagal = 0
                        if time.time() - t_cetak >= 30:
                            kbps = (ada - n0) / 1e3 / max(time.time() - t0, 1e-6)
                            sisa = (total - ada) / 1e3 / max(kbps, 1e-6) / 3600
                            print(f"    {dst.name}: {ada / 1e9:.2f}/{total / 1e9:.2f} GB "
                                  f"({kbps:,.0f} KB/s, sisa ~{sisa:.1f} jam)", flush=True)
                            t_cetak = time.time()
            if total and ada < total:
                raise ConnectionError(f"terputus di {ada:,}/{total:,} byte")
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            gagal += 1
            if gagal >= 20:
                raise SystemExit(f"{url} gagal 20 kali berturut-turut ({type(e).__name__}: {e}). "
                                 "Server mungkin sedang down; jalankan ulang nanti, unduhan dilanjutkan.")
            print(f"    {dst.name}: {type(e).__name__}: {e} -> coba lagi 15 s ({gagal}/20)", flush=True)
            time.sleep(15)
    os.replace(part, dst)


class _TanpaRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


class CDN:
    """Range request ke arsip .tar mirror HF. Huggingface.co mengalihkan ke URL CDN
    bertanda tangan yang kedaluwarsa; URL itu diminta ulang tiap 30 menit atau saat ditolak."""

    def __init__(self):
        self._url: dict[str, tuple] = {}
        self._kunci = threading.Lock()
        self._lokal = threading.local()
        self._opener = urllib.request.build_opener(_TanpaRedirect)

    def _resolve(self, arsip: str, baru: bool = False) -> urllib.parse.SplitResult:
        with self._kunci:
            u = self._url.get(arsip)
            if baru or u is None or time.time() - u[1] > 1800:
                asal = f"{JAMENDO_HF}resolve/main/data/{arsip}.tar"
                try:
                    self._opener.open(urllib.request.Request(asal, method="HEAD"), timeout=60)
                    lokasi = asal
                except urllib.error.HTTPError as e:
                    if e.code not in (301, 302, 303, 307, 308):
                        raise
                    lokasi = urllib.parse.urljoin(asal, e.headers["Location"])
                u = self._url[arsip] = (urllib.parse.urlsplit(lokasi), time.time())
            return u[0]

    def ambil(self, arsip: str, mulai: int, n: int) -> bytes:
        """n byte dari posisi `mulai` di <arsip>.tar. Diulang otomatis kalau gagal."""
        conns = self._lokal.__dict__.setdefault("conns", {})
        baru = False
        for coba in range(10):
            try:
                u = self._resolve(arsip, baru)
                conn = conns.get(u.netloc) or conns.setdefault(
                    u.netloc, http.client.HTTPSConnection(u.netloc, timeout=60))
                conn.request("GET", f"{u.path}?{u.query}", headers={"Range": f"bytes={mulai}-{mulai + n - 1}"})
                r = conn.getresponse()
                data = r.read()
                if r.status == 206 and len(data) == n:
                    return data
                baru = r.status in (400, 401, 403)           # URL bertanda tangan kedaluwarsa
                err = f"HTTP {r.status}, {len(data)}/{n} byte"
            except (OSError, http.client.HTTPException) as e:   # koneksi putus -> buka baru
                for c in conns.values():
                    c.close()
                conns.clear()
                err = f"{type(e).__name__}: {e}"
            time.sleep(min(30, 2 ** coba))
        raise SystemExit(f"Gagal mengambil {arsip}.tar byte {mulai:,} setelah 10 kali ({err}). "
                         "Cek koneksi internet lalu jalankan ulang; progres tersimpan.")


def _indeks_arsip(cdn: CDN, arsip: dict) -> list[dict]:
    """Jelajahi header tar lewat Range request: posisi & ukuran tiap <id>.opus, tanpa mengunduh audio."""
    kunci, total, rows = arsip["kunci"], arsip["size"], []
    buf_off, buf = 0, b""

    def baca(o: int, n: int) -> bytes:
        nonlocal buf_off, buf
        if not (buf_off <= o and o + n <= buf_off + len(buf)):
            # 1.536 byte = header pax + isi pax + header berkas -> satu permintaan per lagu
            buf_off, buf = o, cdn.ambil(kunci, o, min(max(n, 1536), total - o))
        return buf[o - buf_off:o - buf_off + n]

    off, nama_pax = 0, None
    while off + 512 <= total:
        h = baca(off, 512)
        if not h.strip(b"\0"):                               # blok nol = akhir arsip
            break
        size, tipe = int(h[124:136].split(b"\0")[0].strip() or b"0", 8), h[156:157]
        data = off + 512
        if tipe == b"x":                                     # header pax: nama panjang (path=...)
            for baris in baca(data, size).decode("utf-8", "replace").splitlines():
                k, _, v = baris.partition(" ")[2].partition("=")
                if k == "path":
                    nama_pax = v
        elif tipe != b"g":
            nama = nama_pax or h[:100].split(b"\0")[0].decode("utf-8", "replace")
            if tipe in (b"0", b"\0") and nama.endswith(".opus"):
                rows.append({"id": int(Path(nama).stem), "arsip": kunci, "offset": data, "size": size})
            nama_pax = None
        off = data + -(-size // 512) * 512
    return rows


def jamendo_indeks(jdir: Path, daftar: list[dict], koneksi: int) -> pd.DataFrame:
    """Indeks posisi semua lagu di semua arsip (per arsip disimpan -> bisa dilanjutkan)."""
    d = jdir / "indeks"
    d.mkdir(parents=True, exist_ok=True)
    nama = lambda a: d / f"{a['kunci'].replace('/', '_')}.csv"
    sisa = [a for a in daftar if not nama(a).exists()]
    if sisa:
        print(f"  indeks Jamendo: {len(daftar) - len(sisa)}/{len(daftar)} arsip sudah, {len(sisa)} lagi "
              f"({koneksi} koneksi) ...", flush=True)
        cdn, t0 = CDN(), time.time()
        ex = ThreadPoolExecutor(koneksi)
        try:
            futs = {ex.submit(_indeks_arsip, cdn, a): a for a in sisa}
            for k, fu in enumerate(as_completed(futs), 1):
                a = futs[fu]
                tmp = nama(a).with_suffix(".tmp")
                pd.DataFrame(fu.result(), columns=["id", "arsip", "offset", "size"]).to_csv(tmp, index=False)
                os.replace(tmp, nama(a))
                if k % 10 == 0 or k == len(sisa):
                    el = time.time() - t0
                    print(f"    {k}/{len(sisa)} arsip, {el / 60:.0f} menit (sisa ~{el / k * (len(sisa) - k) / 60:.0f} "
                          "menit)", flush=True)
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
    return pd.concat([pd.read_csv(p) for p in sorted(d.glob("*.csv"))], ignore_index=True)


def unduh_lagu(cdn: CDN, part: pd.DataFrame, folder: Path, koneksi: int) -> None:
    """Unduh hanya lagu terpilih: potongan byte <id>.opus langsung dari arsip .tar-nya."""
    folder.mkdir(parents=True, exist_ok=True)
    perlu = [r for r in part.itertuples()
             if not ((folder / f"{r.Index}.opus").exists() and (folder / f"{r.Index}.opus").stat().st_size == r.size)]
    if not perlu:
        return
    if shutil.disk_usage(folder).free < sum(r.size for r in perlu) + 5e9:
        raise SystemExit(f"Ruang disk tidak cukup untuk {len(perlu)} lagu Jamendo berikutnya.")

    def satu(r):
        dst = folder / f"{r.Index}.opus"
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(cdn.ambil(r.arsip, int(r.offset), int(r.size)))
        os.replace(tmp, dst)

    t0 = time.time()
    with ThreadPoolExecutor(koneksi) as ex:
        list(ex.map(satu, perlu))
    mb = sum(r.size for r in perlu) / 1e6
    print(f"  unduh {len(perlu):,} lagu Jamendo ({mb:,.0f} MB) dalam {(time.time() - t0) / 60:.1f} menit", flush=True)


def jamendo_meta(jdir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Metadata lagu (train.tsv + valid.tsv mirror HF) dan daftar arsip beserta sha256-nya."""
    jdir.mkdir(parents=True, exist_ok=True)
    for nama in ("train.tsv", "valid.tsv"):
        if not (jdir / nama).exists():
            _ambil(f"{JAMENDO_HF}resolve/main/{nama}", jdir / nama)
    p = jdir / "arsip_hf.json"
    if not p.exists():
        arsip = []
        for split in ("train", "val"):
            with urllib.request.urlopen(JAMENDO_HF_API + split, timeout=60) as r:
                arsip += [{"kunci": e["path"][len("data/"):-len(".tar")], "size": e["lfs"]["size"],
                           "sha256": e["lfs"]["oid"]} for e in json.load(r) if e["path"].endswith(".tar")]
        p.write_text(json.dumps(sorted(arsip, key=lambda x: x["kunci"]), indent=1), encoding="utf-8")
    t = pd.concat([pd.read_csv(jdir / n, sep="\t") for n in ("train.tsv", "valid.tsv")])
    meta = pd.DataFrame({"id": t.id.values, "artist": [f"artist_{a:06d}" for a in t.artist_id],
                         "durasi_meta": t.durationInSec.astype(float).values,
                         "genre": ["|".join(ast.literal_eval(g)) for g in t.genres]}).set_index("id")
    return meta, json.loads(p.read_text(encoding="utf-8"))


# --- pemilihan ---------------------------------------------------------------
def pilih(a, pem: Pemeriksa) -> pd.DataFrame:
    n, n_fma = a.n_per_kelas, a.n_per_kelas // 2
    rng = lambda i: np.random.default_rng([a.seed, i])        # satu RNG per sumber

    # AI: seluruh Echoes yang lolos
    e = pd.read_csv(ROOT / ECHOES_MANIFEST)
    if a.maks_echoes:
        e = e.iloc[rng(9).permutation(len(e))[:a.maks_echoes]]
    p = [str((ROOT / ECHOES_ROOT / x).resolve()) for x in e.path_in_dataset]
    echoes = pd.DataFrame({"sumber": "echoes", "label": "ai", "id_asal": e.unique_id.values,
                           "kunci": p, "path_asal": p, "zip_member": "", "durasi_meta": e.duration.values,
                           "generator": e.generator.values, "genre": e.genre.values,
                           "artist": e.artist_parsed.values, "ext": [Path(x).suffix.lower() for x in p]})
    echoes = echoes[pem.lolos(echoes.to_dict("records"), "Echoes")]
    if len(echoes) > n:
        raise SystemExit(f"Echoes yang lolos ({len(echoes)}) > {n} per kelas.")

    # SONICS & FMA: kandidat = status OK dari 06d, lalu dicek ulang dengan cek ketat
    kand = pd.read_csv(ROOT / "datasets/sonics/kandidat.csv", low_memory=False, keep_default_na=False)
    log = pd.read_csv(ROOT / "datasets/sonics/preprocessing_log.csv", low_memory=False,
                      keep_default_na=False)
    kand = kand[kand.unique_id.isin(set(log.loc[log.status == "OK", "unique_id"]))]

    s = kand[kand.label == "ai"]
    s = s.iloc[rng(1).permutation(len(s))]
    p = [str((ROOT / x).resolve()) for x in s.path]
    durasi = pd.read_csv(Path(p[0]).parent.parent / "fake_songs.csv",
                         usecols=["filename", "duration"]).set_index("filename").duration
    sonics = pd.DataFrame({"sumber": "sonics", "label": "ai", "id_asal": s.unique_id.values,
                           "kunci": p, "path_asal": p, "zip_member": "",
                           "durasi_meta": s.unique_id.map(durasi).astype(float).values,
                           "generator": s.generator_family.values, "genre": s.genre_resmi.values,
                           "artist": "", "ext": ".mp3"})
    sonics = ambil(pem, sonics, n - len(echoes), "SONICS")

    f = kand[kand.label == "real"]
    f = f.iloc[rng(2).permutation(len(f))]
    p = [str((ROOT / z).resolve()) if m else str((ROOT / x).resolve())
         for x, z, m in zip(f.path, f.zip_file, f.zip_member)]
    fma = pd.DataFrame({"sumber": "fma", "label": "real", "id_asal": f.unique_id.values,
                        "kunci": [f"{x}::{m}" if m else x for x, m in zip(p, f.zip_member)],
                        "path_asal": p, "zip_member": f.zip_member.values, "durasi_meta": np.nan,
                        "generator": "human", "genre": f.genre_resmi.values, "artist": f.artist.values,
                        "ext": ".mp3"})
    fma = ambil(pem, fma, n_fma, "FMA")
    # Jamendo
    jdir = ROOT / a.jamendo_dir
    meta, daftar = jamendo_meta(jdir)
    kand = meta.join(jamendo_indeks(jdir, daftar, a.koneksi).set_index("id"), how="inner")
    print(f"  indeks Jamendo: {len(kand):,} dari {len(meta):,} lagu metadata ditemukan di arsip", flush=True)
    kand = kand.iloc[rng(3).permutation(len(kand))]
    cdn, folder, butuh, jam, i = CDN(), jdir / "audio", n - n_fma, [], 0
    while (dapat := sum(map(len, jam))) < butuh and i < len(kand):
        part = kand.iloc[i:i + int((butuh - dapat) * 1.05) + 10]
        i += len(part)
        unduh_lagu(cdn, part, folder, a.koneksi)
        p = [str((folder / f"{x}.opus").resolve()) for x in part.index]
        m = pd.DataFrame({"sumber": "jamendo", "label": "real", "id_asal": [f"track_{x:07d}" for x in part.index],
                          "kunci": p, "path_asal": p, "zip_member": "", "durasi_meta": part.durasi_meta.values,
                          "generator": "human", "genre": part.genre.values, "artist": part.artist.values,
                          "ext": ".opus"})
        jam.append(m[pem.lolos(m.to_dict("records"), "Jamendo")])
        print(f"  Jamendo: {min(sum(map(len, jam)), butuh):,}/{butuh:,} lolos", flush=True)
    if sum(map(len, jam)) < butuh:
        raise SystemExit(f"Jamendo: hanya {sum(map(len, jam)):,} lolos, butuh {butuh:,}.")
    jam = [pd.concat(jam).head(butuh)]

    df = pd.concat([echoes, sonics, fma, *jam], ignore_index=True)
    df["file"] = [f"{'ai' if lab == 'ai' else 'orisinil'}/{sb}__{i}{x}"
                  for lab, sb, i, x in zip(df.label, df.sumber, df.id_asal, df.ext)]
    if df.file.duplicated().any():
        raise SystemExit(f"nama berkas ganda: {df.file[df.file.duplicated()].tolist()[:5]}")
    df["durasi_detik"] = [pem.hasil[k]["durasi"] for k in df.kunci]
    df["rms_dbfs"] = [pem.hasil[k]["rms_dbfs"] for k in df.kunci]
    return df


def salin(df: pd.DataFrame, out: Path) -> None:
    # berkas buatan script ini yang tidak terpilih lagi (mis. setelah aturan cek berubah) dibuang
    harap, buang = set(df.file), 0
    for d in ("ai", "orisinil"):
        for p in (out / d).glob("*") if (out / d).is_dir() else []:
            if f"{d}/{p.name}" not in harap and (p.name.split("__")[0] in SUMBER or p.suffix == ".tmp"):
                p.unlink()
                buang += 1
    if buang:
        print(f"  {buang} berkas lama yang tidak terpilih lagi dihapus dari {out}", flush=True)
    zips: dict[str, zipfile.ZipFile] = {}
    for i, r in enumerate(df.itertuples(), 1):
        dst = out / r.file
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        if r.zip_member:
            z = zips.get(r.path_asal) or zips.setdefault(r.path_asal, zipfile.ZipFile(r.path_asal))
            with z.open(r.zip_member) as src, open(tmp, "wb") as f:
                shutil.copyfileobj(src, f)
        else:
            try:
                os.link(r.path_asal, tmp)               # hardlink: tidak memakan ruang lagi
            except OSError:
                shutil.copy2(r.path_asal, tmp)
        os.replace(tmp, dst)
        if i % 1000 == 0:
            print(f"  salin {i:,}/{len(df):,}", flush=True)


def kode_zip(user: str | None) -> Path:
    out = ROOT / "kaggle/upload/aigm-kode-ml"
    out.mkdir(parents=True, exist_ok=True)
    z = out / "kode.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in ("ml", "configs"):
            for f in sorted((ROOT / item).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    # as_posix: path di dalam zip pakai '/', supaya benar saat diekstrak di Linux
                    zf.write(f, f.relative_to(ROOT).as_posix())
    if user:
        metadata(out, user, "aigm-kode-ml")
    return out


def metadata(folder: Path, user: str, slug: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]},
        indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--user", help="username Kaggle (untuk dataset-metadata.json)")
    ap.add_argument("--n-per-kelas", type=int, default=7500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)),
                    help="proses paralel untuk cek teknis; tiap proses bisa memakai ~1 GB RAM")
    ap.add_argument("--keluar", default="datasets/data_mentah")
    ap.add_argument("--jamendo-dir", default="datasets/jamendo_hf")
    ap.add_argument("--koneksi", type=int, default=16, help="koneksi HTTP paralel ke mirror Jamendo")
    ap.add_argument("--cache", default="datasets/_cek_teknis_data_mentah_v2.csv",
                    help="hasil cek teknis; v2 = cek ketat (ffmpeg, terpotong, hening)")
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--maks-echoes", type=int, default=None, help="hanya untuk uji coba")
    a = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg tidak ditemukan di PATH.")

    out = ROOT / a.keluar
    pem = Pemeriksa(ROOT / a.cache, str(ROOT / a.config), a.workers)
    try:
        df = pilih(a, pem)
    finally:
        pem.tutup()
    print("\nterpilih:\n", df.groupby(["label", "sumber"]).size().to_string(), flush=True)
    salin(df, out)
    df[KOLOM].to_csv(out / "manifest.csv", index=False, encoding="utf-8")
    for d, lab in (("ai", "ai"), ("orisinil", "real")):
        ada = {p.name for p in (out / d).iterdir()}
        harap = {Path(f).name for f in df.file[df.label == lab]}
        if ada != harap:
            raise SystemExit(f"{out / d}: {len(ada - harap)} berkas tak terduga, "
                             f"{len(harap - ada)} hilang. Hapus berkas tak terduga lalu ulangi.")
    ukuran = {d: sum(p.stat().st_size for p in (out / d).iterdir()) for d in ("ai", "orisinil")}
    print(f"\n-> {out}  ({len(df):,} berkas; ai {ukuran['ai'] / 1e9:.1f} GB, "
          f"orisinil {ukuran['orisinil'] / 1e9:.1f} GB)")
    kode = kode_zip(a.user)
    print(f"-> {kode / 'kode.zip'}")
    if not a.user:
        print("\n(--user tidak diisi: dataset-metadata.json belum dibuat)")
        return
    metadata(out, a.user, "aigm-data-mentah-15k")
    print("\nUpload (dataset private secara default):")
    print(f'  kaggle datasets create -p "{kode}"')
    print(f'  kaggle datasets create -p "{out}" --dir-mode zip')
    print("Catatan: --dir-mode zip membuat ai.zip & orisinil.zip sementara di folder TEMP "
          f"(butuh ruang ~{max(ukuran.values()) / 1e9:.0f} GB untuk yang terbesar). "
          f"Ruang kosong sekarang: {shutil.disk_usage(out).free / 1e9:.0f} GB.")
    print(f"Setelah upload selesai, folder {a.jamendo_dir} boleh dihapus.")


if __name__ == "__main__":
    main()
