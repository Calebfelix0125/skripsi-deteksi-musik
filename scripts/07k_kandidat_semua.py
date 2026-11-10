#!/usr/bin/env python3
"""07k — Kandidat SEMUA audio: AI = seluruh SONICS fake, orisinil = seluruh FMA large.

Tidak ada filter vokal, genre, maupun durasi metadata. Satu-satunya syarat
adalah syarat teknis pipeline yang dicek saat preprocessing (06d): audio bisa
didekode dan masih >= 20 s setelah trim hening.

AI (SONICS)  : <sonics-dir>/fake_songs.csv + fake_songs/<filename>.mp3
Orisinil(FMA): seluruh berkas mp3 di fma_large.zip. Kalau berkas yang sama
               sudah ada di folder --fma-audio, folder itu yang dipakai.
               Genre & artis diambil dari fma_metadata/tracks.csv (jika ada).

Menulis: datasets/sonics/kandidat.csv, kandidat_ringkasan.json
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd

import _common  # noqa: F401

FMA_AUDIO_DEFAULT = [
    "../aigm-detection/datasets/aigm_v1/raw/fma_large/fma_large",
    "../aigm-detection-echoes-fma-acak/datasets/echoes_fma_acak/raw_fma",
    "../aigm-detection-sonics/datasets/sonics/raw_fma",
]


def kandidat_sonics(d: Path) -> pd.DataFrame:
    f = pd.read_csv(d / "fake_songs.csv", low_memory=False)
    fake = pd.DataFrame({
        "unique_id": f.filename, "label": "ai",
        "path": [str(d / "fake_songs" / f"{x}.mp3") for x in f.filename],
        "zip_member": "", "zip_file": "",
        "generator_family": f.source, "algorithm": f.algorithm,
        "label_sonics": f.label, "genre_resmi": f.genre.fillna(""),
        "artist": "", "title": "",
        "vokal_metadata": (f.no_vocal.astype(str).str.lower() == "false")
        .map({True: "ya", False: "tidak"}),
    })
    ada = {x.name for x in (d / "fake_songs").iterdir()}  
    return fake[[f"{x}.mp3" in ada for x in f.filename]].reset_index(drop=True)


def kandidat_fma(meta_dir: Path, roots: list[Path], zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        anggota = sorted(n for n in z.namelist() if n.lower().endswith(".mp3"))
    tid = [int(Path(n).stem) for n in anggota]
    t = pd.read_csv(meta_dir / "tracks.csv", index_col=0, header=[0, 1], low_memory=False)
    e = pd.read_csv(meta_dir / "echonest.csv", index_col=0, header=[0, 1, 2],
                    low_memory=False)["echonest", "audio_features"].instrumentalness

    lokal = {}                                  
    for r in reversed(roots):
        if r.is_dir():
            for sub in r.iterdir():
                if sub.is_dir():
                    lokal.update({x.name: str(x) for x in sub.iterdir() if x.suffix == ".mp3"})
    path, member = [], []
    for i, n in zip(tid, anggota):
        p = lokal.get(f"{i:06d}.mp3")
        path.append(p or "")
        member.append("" if p else n)
    ins = e.reindex(tid)
    vokal = ["" if pd.isna(v) else ("ya" if v < 0.5 else "tidak") for v in ins]
    return pd.DataFrame({
        "unique_id": [f"fma_{i:06d}" for i in tid], "label": "real",
        "path": path, "zip_member": member,
        "zip_file": [str(zip_path) if m else "" for m in member],
        "generator_family": "human", "algorithm": "human", "label_sonics": "real",
        "genre_resmi": t["track", "genre_top"].reindex(tid).fillna("").to_numpy(),
        "artist": t["artist", "name"].reindex(tid).fillna("").to_numpy(),
        "title": t["track", "title"].reindex(tid).fillna("").to_numpy(),
        # Info saja (Echonest, hanya ~12% lagu FMA). TIDAK dipakai untuk menyaring.
        "vokal_metadata": vokal,
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sonics-dir", required=True,
                    help=r'mis. "C:\Users\Caleb Lixnath\Downloads\archive (1)"')
    ap.add_argument("--fma-zip", default="../aigm-detection/datasets/aigm_v1/raw/downloads/fma_large.zip")
    ap.add_argument("--fma-metadata", default="../aigm-detection/datasets/aigm_v1/raw/fma_metadata")
    ap.add_argument("--fma-audio", nargs="+", default=FMA_AUDIO_DEFAULT)
    ap.add_argument("--out-dir", default="datasets/sonics")
    a = ap.parse_args()

    kand = pd.concat([
        kandidat_sonics(Path(a.sonics_dir)),
        kandidat_fma(Path(a.fma_metadata), [Path(r) for r in a.fma_audio], Path(a.fma_zip)),
    ], ignore_index=True)
    if kand.unique_id.duplicated().any():
        raise SystemExit("unique_id ganda di kandidat.")

    vc = lambda x: {k: int(v) for k, v in x.value_counts().items()}
    info = {
        "per_kelas": vc(kand.label),
        "real_dari_zip": int((kand.zip_member != "").sum()),
        "vokal_metadata_per_kelas": {lab: vc(g.vokal_metadata.replace("", "(tak diketahui)"))
                                     for lab, g in kand.groupby("label")},
        "real_per_genre": vc(kand[kand.label == "real"].genre_resmi.replace("", "(tanpa genre)")),
    }
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    kand.to_csv(od / "kandidat.csv", index=False, encoding="utf-8")
    (od / "kandidat_ringkasan.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
