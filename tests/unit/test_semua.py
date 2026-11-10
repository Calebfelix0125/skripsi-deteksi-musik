"""Uji antrean seimbang (06d), pemilihan seimbang + split (07l), dan metrik per kelas (15)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

S = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(S))


def _muat(nama):
    spec = importlib.util.spec_from_file_location(nama.replace(".py", ""), S / nama)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


s06d = _muat("06d_proses_fitur_mel.py")
s07l = _muat("07l_split_fitur_semua.py")
s15 = _muat("15_evaluasi_per_kelas.py")


def _kand(n_ai=10, n_real=30):
    return pd.DataFrame({"unique_id": [f"a{i}" for i in range(n_ai)] + [f"r{i}" for i in range(n_real)],
                         "label": ["ai"] * n_ai + ["real"] * n_real})


def test_antrean_bergiliran_seimbang():
    q = s06d._antrean(_kand(), set(), {"ai": 0, "real": 0}, 4, None)
    assert pd.Series([d["label"] for d in q]).value_counts().to_dict() == {"ai": 4, "real": 4}


def test_antrean_berhenti_saat_kelas_kecil_habis():
    k = _kand()
    sudah = set(k.unique_id[:10]) | {"r0", "r1", "r2"}          # semua AI sudah dicoba
    q = s06d._antrean(k, sudah, {"ai": 9, "real": 3}, 4, None)
    assert [d["label"] for d in q] == ["real"] * 4              # kurang 6, batch 4
    q = s06d._antrean(k, sudah, {"ai": 9, "real": 9}, 4, None)
    assert q == []                                              # sudah seimbang -> selesai


def test_antrean_maks_per_kelas():
    q = s06d._antrean(_kand(), set(), {"ai": 5, "real": 5}, 4, 5)
    assert q == []


def test_pilih_seimbang_ambil_semua_kelas_kecil():
    k = _kand(10, 30).assign(artist="", label_sonics="x", path="", algorithm="", genre_resmi="",
                             generator_family="g", vokal_metadata="")
    log = pd.DataFrame({"unique_id": k.unique_id, "label": k.label,
                        "status": ["GAGAL"] + ["OK"] * (len(k) - 1),
                        "mel_path": "m.npy", "shard": "s.npz"})
    sel = s07l.pilih(k, log, 42, None)
    assert sel.label.value_counts().to_dict() == {"ai": 9, "real": 9}
    assert set(sel[sel.label == "ai"].unique_id) == set(k.unique_id[1:10])


def _terpilih(n=100):
    return pd.DataFrame({"unique_id": [f"a{i}" for i in range(n)] + [f"r{i}" for i in range(n)],
                         "label": ["ai"] * n + ["real"] * n})


@pytest.mark.parametrize("uji", [0.30, 0.20, 0.10])
def test_split_rasio_stratifikasi_tanpa_tumpang_tindih(uji):
    df = s07l.buat_split(_terpilih(), uji, 5, 42)
    t, dv = df[df.split == "test"], df[df.split == "dev"]
    assert len(t) == round(len(df) * uji)
    assert t.label.value_counts().to_dict() == {"ai": len(t) // 2, "real": len(t) // 2}
    assert set(dv.fold) == {0, 1, 2, 3, 4} and (t.fold == -1).all()
    v = dv[dv.fold == 0].label.value_counts()
    assert abs(v["ai"] - v["real"]) <= 1
    assert not set(t.unique_id) & set(dv.unique_id)


def test_tiga_skenario_himpunan_lagu_sama():
    sel = _terpilih()
    ids = [set(s07l.buat_split(sel, u, 5, 42).unique_id) for u in s07l.SKENARIO.values()]
    assert ids[0] == ids[1] == ids[2]


def test_evaluasi_per_kelas():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]
    df, rep = s15.evaluasi_per_kelas(y_true, y_pred)
    assert list(df.columns) == ["kelas", "precision", "recall", "f1", "support", "accuracy"]
    assert rep["confusion_matrix"]["matrix"] == [[3, 1], [2, 4]]
    real, ai = df.iloc[0], df.iloc[1]
    assert real.precision == pytest.approx(3 / 5) and real.recall == pytest.approx(3 / 4)
    assert ai.precision == pytest.approx(4 / 5) and ai.recall == pytest.approx(4 / 6)
    assert ai.f1 == pytest.approx(2 * 0.8 * (4 / 6) / (0.8 + 4 / 6))
    assert rep["accuracy"] == pytest.approx(7 / 10)
    assert real.accuracy == ai.accuracy == pytest.approx(0.7)
    assert (real.support, ai.support) == (4, 6)
