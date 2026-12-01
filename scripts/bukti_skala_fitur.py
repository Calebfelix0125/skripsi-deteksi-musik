"""Bukti empiris: XGBoost tidak terpengaruh skala/satuan fitur, sedangkan SVM-RBF, k-NN,
dan regresi logistik terpengaruh. HANYA EKSPERIMEN -- tidak mengubah model atau konfigurasi.

Data : 31 fitur XGBoost dataset 15k (output Kaggle praproses/fitur/shard_*.npz, disalin ke
       experiments/aigm15k/fitur_xgboost_15k/), split latih/uji dari split_manifest.csv.
Ide  : isi informasinya SAMA, hanya skala angkanya yang diubah:
         mentah       fitur asli (Hz, log10 detik, rasio, ...)
         standar      StandardScaler: (x - rata2) / simpangan baku, dihitung dari data latih
         satuan_2k       tiap fitur dikali faktor acak 2^k, k = -13..13 (~1/8192 .. 8192), seperti
                         mengganti satuan (Hz -> kHz, detik -> ms); 2^k dikalikan tanpa pembulatan
         pangkat3        x^3: non-linear tapi urutan nilai tetap (khusus XGBoost)
         satuan_desimal  dikali faktor desimal acak 10^U(-4, 4) (khusus XGBoost): pembulatan float32
                         membuat sebagian kecil nilai berdekatan menjadi kembar -> efek presisi, bukan skala
       Model yang tidak terpengaruh skala harus memberi keputusan yang sama di semua versi.
Evaluasi per lagu sama dengan pipeline skripsi: rata-rata skor 4 segmen, ambang 0.5
(probabilitas) atau 0 (skor keputusan SVM).

Jalankan dari folder proyek:
    python scripts/bukti_skala_fitur.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
FITUR = "experiments/aigm15k/fitur_xgboost_15k"
MANIFEST = "experiments/aigm15k/kaggle_v1/hasil/split_manifest.csv"
ARTEFAK = "models/aigm15k/80_20/xgboost_tuned"
KELUAR = Path("experiments/aigm15k/bukti_skala_fitur")
N_LAGU_SVM = 3000          # SVM-RBF O(n^2): dilatih pada 3,000 lagu latih acak (12,000 segmen)


def muat():
    X, ids = [], []
    for f in sorted(glob.glob(os.path.join(FITUR, "shard_*.npz"))):
        z = np.load(f)
        X.append(z["X"]); ids.extend(z["unique_id"].tolist())
    X = dict(zip(ids, np.concatenate(X)))
    m = pd.read_csv(MANIFEST, keep_default_na=False)
    lat, uji = m[m.split == "latih"], m[m.split == "uji"]

    def ambil(df):
        return np.stack([X[u] for u in df.unique_id]).astype(np.float64), (df.label == "ai").to_numpy(int)
    return ambil(lat), ambil(uji)


def segmen(X3):                       # (lagu, 4, 31) -> (lagu*4, 31)
    return X3.reshape(-1, X3.shape[-1])


def nilai(skor_seg, y_lagu, ambang):
    from sklearn.metrics import roc_auc_score
    s = skor_seg.reshape(-1, 4).mean(1)
    pred = (s >= ambang).astype(int)
    return s, pred, float((pred == y_lagu).mean()), float(roc_auc_score(y_lagu, s))


def main():
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from xgboost import XGBClassifier

    KELUAR.mkdir(parents=True, exist_ok=True)
    nama = json.load(open(os.path.join(ARTEFAK, "feature_order.json"), encoding="utf-8"))
    cfg = json.load(open(os.path.join(ARTEFAK, "model_config.json"), encoding="utf-8"))
    (Xl3, yl), (Xu3, yu) = muat()
    Xl, Xu = segmen(Xl3), segmen(Xu3)
    yl_seg = np.repeat(yl, 4)
    print(f"latih {len(yl):,} lagu ({len(Xl):,} segmen) | uji {len(yu):,} lagu ({len(Xu):,} segmen) | {Xl.shape[1]} fitur", flush=True)

    # --- 1. seberapa beda skala fitur aslinya
    sk = pd.DataFrame({"fitur": nama, "min": Xl.min(0), "median": np.median(Xl, 0), "max": Xl.max(0), "simpangan_baku": Xl.std(0)})
    sk.to_csv(KELUAR / "skala_fitur.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nskala fitur mentah (data latih):")
    print(sk.sort_values("simpangan_baku", ascending=False).to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
    print(f"simpangan baku terbesar / terkecil = {sk.simpangan_baku.max() / sk.simpangan_baku.min():,.0f} kali", flush=True)

    # --- 2. versi fitur dengan isi sama, skala berbeda
    rng = np.random.default_rng(0)
    faktor_desimal = 10 ** rng.uniform(-4, 4, size=Xl.shape[1])
    # 2^k dikalikan TANPA pembulatan di float32 -> murni perubahan skala. Faktor desimal sembarang
    # dibulatkan ke float32 (presisi ~7 digit) sehingga beberapa nilai berdekatan menjadi kembar.
    faktor_2k = 2.0 ** rng.integers(-13, 14, size=Xl.shape[1])        # 2^-13 ~ 1/8192 .. 2^13 = 8192
    mu, sd = Xl.mean(0), Xl.std(0)
    versi = {
        "mentah": lambda X: X,
        "standar": lambda X: (X - mu) / sd,
        "satuan_2k": lambda X: X * faktor_2k,
        "pangkat3": lambda X: X ** 3,
        "satuan_desimal": lambda X: X * faktor_desimal,
    }
    x32, d32 = Xl.astype(np.float32), (Xl * faktor_desimal).astype(np.float32)
    kembar = [len(np.unique(x32[:, j])) - len(np.unique(d32[:, j])) for j in range(Xl.shape[1])]
    pd.DataFrame({"fitur": nama, "faktor_satuan_2k": faktor_2k, "faktor_satuan_desimal": faktor_desimal,
                  "nilai_unik_hilang_karena_pembulatan_desimal": kembar}).to_csv(KELUAR / "faktor_skala.csv", index=False)
    print(f"\nfaktor desimal: {sum(kembar)} nilai unik (dari {len(Xl):,} segmen x 31 fitur) menjadi kembar karena pembulatan float32", flush=True)

    baris, acuan = [], {}

    def catat(model, v, s, pred, acc, auc, detik, catatan=""):
        if v == "mentah":
            acuan[model] = (s, pred)
        s0, p0 = acuan[model]
        baris.append(dict(model=model, versi_fitur=v, akurasi=round(acc, 4), roc_auc=round(auc, 4),
                          lagu_berubah_keputusan=int((pred != p0).sum()),
                          selisih_skor_maks=float(np.abs(s - s0).max()), detik_latih=round(detik, 1), catatan=catatan))
        print(f"  {model:<22} {v:<12} akurasi {acc:.4f} | ROC-AUC {auc:.4f} | keputusan lagu berubah vs mentah: "
              f"{int((pred != p0).sum()):>4} | selisih skor maks {np.abs(s - s0).max():.2e} | {detik:.0f} s {catatan}", flush=True)

    # --- 3. XGBoost (hiperparameter = xgboost_tuned)
    print("\nXGBoost (hist, max_bin 256, hiperparameter xgboost_tuned):", flush=True)
    pohon = {}
    for v, f in [("mentah", versi["mentah"]), ("mentah_ulang", versi["mentah"])] + [(k, versi[k]) for k in ("standar", "satuan_2k", "pangkat3", "satuan_desimal")]:
        t = time.time()
        m = XGBClassifier(objective="binary:logistic", n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"],
                          max_depth=cfg["max_depth"], subsample=cfg["subsample"], colsample_bytree=cfg["colsample_bytree"],
                          min_child_weight=cfg["min_child_weight"], reg_lambda=cfg["reg_lambda"], random_state=cfg["seed"],
                          tree_method="hist", max_bin=256, n_jobs=-1)
        m.fit(f(Xl).astype(np.float32), yl_seg)
        dt = time.time() - t
        p = m.predict_proba(f(Xu).astype(np.float32))[:, 1]
        catat("XGBoost", v, *nilai(p, yu, 0.5), dt)
        pohon[v] = m.get_booster().trees_to_dataframe()
    a = pohon["mentah"]
    for v in ("standar", "satuan_2k", "pangkat3", "satuan_desimal"):
        b = pohon[v]
        sama_struktur = len(a) == len(b) and (a.Feature.to_numpy() == b.Feature.to_numpy()).all()
        daun = a.Feature == "Leaf"
        print(f"  struktur pohon mentah vs {v:<14}: jumlah simpul {len(a):,} vs {len(b):,} | fitur tiap simpul sama: {sama_struktur} | "
              f"selisih nilai daun maks: {np.abs(a.Gain[daun].to_numpy() - b.Gain[daun].to_numpy()).max() if sama_struktur else float('nan'):.2e}")
    akar = {v: pohon[v][(pohon[v].Tree == 0) & (pohon[v].Node == 0)].iloc[0] for v in ("mentah", "standar", "satuan_2k", "pangkat3")}
    j = int(akar["mentah"].Feature[1:])                                # 'f25' -> 25
    print(f"  simpul akar pohon ke-1 (fitur {nama[j]}):")
    for v, r in akar.items():
        print(f"    {v:<10} {nama[int(r.Feature[1:])]} < {r.Split:.6g}")
    print(f"    (cek: {akar['mentah'].Split:.6g} x 2^{int(np.log2(faktor_2k[j]))} = {akar['mentah'].Split * faktor_2k[j]:.6g};  "
          f"{akar['mentah'].Split:.6g}^3 = {akar['mentah'].Split ** 3:.6g};  "
          f"({akar['mentah'].Split:.6g} - {mu[j]:.6g}) / {sd[j]:.6g} = {(akar['mentah'].Split - mu[j]) / sd[j]:.6g})", flush=True)

    # --- 4. model yang memakai jarak / bobot (versi satuan_2k dipakai supaya tidak ada efek pembulatan)
    print(f"\nSVM-RBF (C=1, gamma='scale'), dilatih pada {N_LAGU_SVM:,} lagu latih acak:", flush=True)
    pilih = np.sort(np.random.default_rng(1).choice(len(yl), N_LAGU_SVM, replace=False))
    Xs, ys = segmen(Xl3[pilih]), np.repeat(yl[pilih], 4)
    for v in ("mentah", "standar", "satuan_2k"):
        f = versi[v]
        t = time.time()
        m = SVC(kernel="rbf", C=1.0, gamma="scale", cache_size=2000).fit(f(Xs), ys)
        catat("SVM-RBF", v, *nilai(m.decision_function(f(Xu)), yu, 0.0), time.time() - t, f"(support vector: {m.n_support_.sum():,})")

    print("\nk-NN (k = 15, jarak Euclid):", flush=True)
    for v in ("mentah", "standar", "satuan_2k"):
        f = versi[v]
        t = time.time()
        m = KNeighborsClassifier(n_neighbors=15, n_jobs=-1).fit(f(Xl), yl_seg)
        catat("k-NN", v, *nilai(m.predict_proba(f(Xu))[:, 1], yu, 0.5), time.time() - t)

    for judul, kw in (("Regresi logistik L2 (C=1, default scikit-learn)", {}),
                      ("Regresi logistik TANPA regularisasi", {"penalty": None})):
        print(f"\n{judul}, lbfgs, maks 5,000 iterasi:", flush=True)
        for v in ("mentah", "standar", "satuan_2k"):
            f = versi[v]
            t = time.time()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                m = LogisticRegression(max_iter=5000, **kw).fit(f(Xl), yl_seg)
            gagal = any(issubclass(x.category, ConvergenceWarning) for x in w)
            label = "Reglog-L2" if not kw else "Reglog-tanpa-reg"
            catat(label, v, *nilai(m.predict_proba(f(Xu))[:, 1], yu, 0.5), time.time() - t,
                  f"(iterasi {int(m.n_iter_[0])}{', TIDAK konvergen' if gagal else ', konvergen'})")

    hasil = pd.DataFrame(baris)
    hasil.to_csv(KELUAR / "hasil.csv", index=False)
    print(f"\ntersimpan: {KELUAR / 'hasil.csv'}, {KELUAR / 'skala_fitur.csv'}, {KELUAR / 'faktor_skala.csv'}")


if __name__ == "__main__":
    sys.exit(main())
