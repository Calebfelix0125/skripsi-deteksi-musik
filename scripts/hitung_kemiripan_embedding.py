"""Hitung kemiripan 20 lagu pada tabel pengujian YouTube dengan SELURUH data latih ResNet-18 tuned.

Model tuned berasal dari fold 4, jadi data yang dipelajarinya adalah 9.600 lagu
(split latih, fold != 4). Setiap lagu melewati preprocessing yang sama dengan aplikasi web,
lalu embedding ResNet-18 (512 angka, rata-rata 4 segmen) dibandingkan dengan cosine similarity.

Jalankan dari folder proyek:
    python scripts/hitung_kemiripan_embedding.py

Kalau terhenti, jalankan perintah yang sama: lagu yang sudah selesai tidak dihitung ulang.

Hasil (folder experiments/aigm15k/kemiripan_seluruh_latih):
    ringkasan_20_lagu.csv   angka kemiripan per lagu YouTube, dan kecocokan dengan tabel pengujian
    tetangga_top10.csv      10 lagu latih terdekat untuk tiap lagu YouTube
    gagal.csv               lagu yang tidak bisa diproses (kalau ada)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

ART = "models/aigm15k/80_20/resnet18_tuned"
MANIFEST = "experiments/aigm15k/kaggle_v1/hasil/split_manifest.csv"
DATA = "datasets/data_mentah"
FOLD_MODEL = 4
UKURAN_BAGIAN = 250

# Urutan sama dengan tabel pengujian: (nama, awalan file di storage/audio, ID video, prediksi ResNet-18 di tabel).
# File dicocokkan dari urutan unggah dan label pengujian. Baris 2 memakai file 135 detik karena hanya file itu
# yang menghasilkan prediksi tabel; link baris 2 di tabel membuka video yang sama dengan baris 1 (153 detik).
LAGU_YOUTUBE = [
    ("Go Funk", "0014bcc6", "-QBmUGvLwL0", "AI"),
    ("Baris 2 (135 detik)", "aecbcf2e", "-QBmUGvLwL0", "Manusia"),
    ("Ever Changing", "7690fe2a", "Iqz2b5XMdYI", "AI"),
    ("Luanda", "c48a3bcf", "tjWNTiMIHDE", "AI"),
    ("Breathe Underwater", "1ae3862e", "8XNdBBfxgJI", "AI"),
    ("Runaway Bay", "5b1402a7", "Hp4FYWh_y34", "Manusia"),
    ("Beach at Sunrise", "173fc0da", "WvuM0rfY8z8", "Manusia"),
    ("Dance Baby", "640591e8", "xTIOX-_pwvY", "Manusia"),
    ("Izindaba", "3da58ec8", "E4nPqSACuYU", "Manusia"),
    ("Tendency", "23c0b3cf", "Ind5ueYLyh0", "Manusia"),
    ("Durban", "5baec124", "5YNODBlYteI", "AI"),
    ("MONTAGEM MAYE", "cf04c04b", "YhbIqPWXw_U", "Manusia"),
    ("Long Road", "42332dd8", "6gciXXWWEbY", "Manusia"),
    ("Zanzibar", "5dfc04e6", "4ZZUpdyrujw", "AI"),
    ("Kisumu", "9db05a60", "zSn8PgtLTj4", "Manusia"),
    ("Exciting Trip", "58fdff07", "640qE7YbmH8", "Manusia"),
    ("Football Mania", "7d3ead7c", "feql6elmh90", "Manusia"),
    ("Best Morning", "075c4190", "9K-f4rhVXU4", "Manusia"),
    ("Fast Forward", "44970a71", "CV2QNXrx7Qo", "Manusia"),
    ("Old Solo", "2ce7fada", "KP2dHcAh8eY", "Manusia"),
]
_P = _M = None


def _init():
    global _P, _M
    warnings.filterwarnings("ignore")
    from ml.config.schema import MelConfig, PreprocessConfig
    from ml.inference.artifact import load_json
    _P = PreprocessConfig(**load_json(ART, "preprocess_config.json"))
    _M = MelConfig(**load_json(ART, "spectrogram_config.json"))


def kerja(item):
    """Worker: audio -> log-mel 4 segmen. Rantai yang sama dengan aplikasi web."""
    kunci, path = item
    try:
        import numpy as np
        from ml.data.segmenter import segment_audio
        from ml.preprocessing.audio import load_and_normalize
        from ml.preprocessing.spectral import log_mel
        segs = segment_audio(load_and_normalize(path, _P), _P)
        if segs.shape[0] == 0:
            return kunci, None, "audio terlalu pendek"
        return kunci, np.stack([log_mel(s, _P, _M) for s in segs]).astype(np.float32), None
    except Exception as e:  # noqa: BLE001
        return kunci, None, repr(e)


def daftar_lagu(batas):
    import pandas as pd
    m = pd.read_csv(MANIFEST, keep_default_na=False)
    lat = m[(m.split == "latih") & (m.fold != FOLD_MODEL)]
    if batas:
        lat = lat.sample(batas, random_state=42)
    elif len(lat) != 9600:
        raise SystemExit(f"Data latih seharusnya 9600 lagu, ditemukan {len(lat)}.")
    baris = [{"kunci": f, "path": os.path.join(DATA, f), "grup": "latih", "sumber": s, "generator": g, "genre": gr, "label": l}
             for f, s, g, gr, l in zip(lat.file, lat.sumber, lat.generator, lat.genre, lat.label)]
    for nama, awalan, _, _ in LAGU_YOUTUBE:
        cocok = glob.glob(f"storage/audio/{awalan}*")
        if not cocok:
            raise SystemExit(f"File unggahan {nama} ({awalan}) tidak ditemukan di storage/audio.")
        baris.append({"kunci": f"youtube::{nama}", "path": cocok[0], "grup": "youtube", "sumber": "youtube", "generator": "", "genre": "", "label": "real"})
    d = pd.DataFrame(baris)
    hilang = d[~d.path.map(os.path.exists)]
    if len(hilang):
        raise SystemExit(f"{len(hilang)} file audio tidak ditemukan, contoh: {hilang.path.iloc[0]}")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keluar", default="experiments/aigm15k/kemiripan_seluruh_latih", help="folder hasil")
    ap.add_argument("--pekerja", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)), help="jumlah proses preprocessing")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--batas", type=int, default=0, help="hanya untuk uji coba: pakai N lagu latih acak")
    a = ap.parse_args()

    import torch  # harus dimuat sebelum pandas di Windows
    import numpy as np
    import pandas as pd
    from multiprocessing import Pool
    from ml.config.schema import ResNetConfig
    from ml.inference.artifact import load_json
    from ml.models.resnet_model import ResNetDetector
    from ml.preprocessing.spectral import to_three_channel

    keluar = Path(a.keluar)
    bagian = keluar / "bagian"
    bagian.mkdir(parents=True, exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if device == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 2) - a.pekerja))
    ns = load_json(ART, "norm_stats.json")
    net = ResNetDetector.load(ART, ResNetConfig(**load_json(ART, "model_config.json")), device).net.eval()
    tangkap = {}
    net.avgpool.register_forward_hook(lambda m, i, o: tangkap.__setitem__("x", o.flatten(1).detach()))

    d = daftar_lagu(a.batas)
    selesai = {}
    for f in sorted(glob.glob(str(bagian / "bagian_*.npz"))):
        z = np.load(f, allow_pickle=False)
        for k, e, p in zip(z["kunci"], z["emb"], z["prob"]):
            selesai[str(k)] = (e, float(p))
    antrean = [(k, p) for k, p in zip(d.kunci, d.path) if k not in selesai]
    print(f"device: {device} | total {len(d)} lagu | sudah selesai {len(selesai)} | sisa {len(antrean)}", flush=True)

    nomor = len(glob.glob(str(bagian / "bagian_*.npz")))
    buf, gagal = [], []

    def simpan():
        nonlocal nomor
        if not buf:
            return
        sementara = bagian / f"tmp_{nomor:05d}.npz"
        np.savez(sementara, kunci=np.array([b[0] for b in buf]), emb=np.stack([b[1] for b in buf]).astype(np.float32),
                 prob=np.array([b[2] for b in buf], dtype=np.float32))
        os.replace(sementara, bagian / f"bagian_{nomor:05d}.npz")
        nomor += 1
        buf.clear()

    if antrean:
        mulai = time.time()
        with Pool(a.pekerja, initializer=_init) as pool:
            for n, (kunci, mel, err) in enumerate(pool.imap_unordered(kerja, antrean, chunksize=4), 1):
                if mel is None:
                    gagal.append({"kunci": kunci, "alasan": err})
                else:
                    x = torch.from_numpy(np.stack([to_three_channel(s, ns["mean"], ns["std"]) for s in mel])).to(device)
                    with torch.no_grad():
                        p = torch.sigmoid(net(x)).squeeze(-1).cpu().numpy()
                    e = tangkap["x"].cpu().numpy().mean(axis=0)
                    selesai[kunci] = (e, float(p.mean()))
                    buf.append((kunci, e, float(p.mean())))
                    if len(buf) >= UKURAN_BAGIAN:
                        simpan()
                if n % 50 == 0 or n == len(antrean):
                    laju = n / (time.time() - mulai)
                    print(f"{n}/{len(antrean)} lagu | {laju:.2f} lagu/detik | sisa sekitar {(len(antrean) - n) / laju / 60:.0f} menit", flush=True)
        simpan()
    if gagal:
        pd.DataFrame(gagal).to_csv(keluar / "gagal.csv", index=False, encoding="utf-8-sig")
        print(f"{len(gagal)} lagu gagal diproses, lihat gagal.csv", flush=True)

    d = d[d.kunci.isin(selesai)].reset_index(drop=True)
    E = np.stack([selesai[k][0] for k in d.kunci])
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    d["prob"] = [selesai[k][1] for k in d.kunci]
    la = (d.grup == "latih").values
    L, dl = E[la], d[la].reset_index(drop=True)
    y = (dl.label == "ai").values
    print(f"\npembanding: {len(dl)} lagu latih | AI {int(y.sum())} | orisinil {int((~y).sum())}", flush=True)

    tabel = {nama: (i, video, pred) for i, (nama, _, video, pred) in enumerate(LAGU_YOUTUBE, 1)}
    ringkas, tetangga = [], []
    for r in d[~la].sort_values("prob", ascending=False).itertuples():
        c = L @ E[r.Index]
        o = np.argsort(-c)
        top = dl.iloc[o[:10]]
        nama = r.kunci.split("::")[1]
        baris_tabel, video, pred_tabel = tabel[nama]
        pred = "AI" if r.prob >= .5 else "Manusia"
        ringkas.append({
            "baris_tabel": baris_tabel, "lagu": nama, "video": video, "prediksi_tabel": pred_tabel, "prediksi_skrip": pred,
            "cocok_tabel": pred == pred_tabel, "status": "salah" if r.prob >= .5 else "benar", "prob_ai": round(r.prob, 4),
            "maks_cos_AI": round(float(c[y].max()), 4), "maks_cos_orisinil": round(float(c[~y].max()), 4),
            "rata10_cos_AI": round(float(np.sort(c[y])[-10:].mean()), 4), "rata10_cos_orisinil": round(float(np.sort(c[~y])[-10:].mean()), 4),
            "AI_di_top10": int(y[o[:10]].sum()), "Echoes_di_top10": int((top.sumber == "echoes").sum()), "SONICS_di_top10": int((top.sumber == "sonics").sum()),
            "AI_di_top50": int(y[o[:50]].sum()), "peringkat_AI_pertama": int(np.argmax(y[o])) + 1,
            "jumlah_AI_cos_0.9": int((c[y] >= .9).sum()), "jumlah_AI_cos_0.8": int((c[y] >= .8).sum()),
        })
        for p, i in enumerate(o[:10], 1):
            tetangga.append({"lagu": nama, "peringkat": p, "cos": round(float(c[i]), 4), "file_latih": dl.kunci[i], "sumber": dl.sumber[i],
                             "generator": dl.generator[i], "genre": dl.genre[i], "label": dl.label[i], "prob_ai_latih": round(float(dl.prob[i]), 4)})
    R = pd.DataFrame(ringkas)
    R.to_csv(keluar / "ringkasan_20_lagu.csv", index=False, encoding="utf-8-sig")
    print(f"prediksi cocok dengan tabel: {int(R.cocok_tabel.sum())}/{len(R)} lagu", flush=True)
    if not R.cocok_tabel.all() or len(R) != len(LAGU_YOUTUBE):
        print("PERINGATAN: ada lagu yang gagal diproses atau prediksinya berbeda dari tabel.", flush=True)
    pd.DataFrame(tetangga).to_csv(keluar / "tetangga_top10.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 100)
    print(R.to_string(index=False))
    print("\nmedian per status:")
    print(R.groupby("status").median(numeric_only=True).round(4).to_string())
    print(f"\nHasil tersimpan di {keluar}")


if __name__ == "__main__":
    main()
