"""Uji subset latih lintas generator (18): AI satu generator, manusia seimbang per fold, uji utuh."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

S = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(S))

_spec = importlib.util.spec_from_file_location("s18", S / "18_lintas_generator.py")
s18 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(s18)


def _man():
    rows = []
    for k in range(3):
        rows += [("dev", k, "ai", "suno")] * (k + 2) + [("dev", k, "ai", "udio")] * 4
        rows += [("dev", k, "real", "human")] * 10
    rows += [("test", -1, "ai", "suno")] * 3 + [("test", -1, "ai", "udio")] * 3
    rows += [("test", -1, "real", "human")] * 6
    df = pd.DataFrame(rows, columns=["split", "fold", "label", "generator_family"])
    df["unique_id"] = [f"u{i:03d}" for i in range(len(df))]
    return df


def test_subset_hanya_sumber_dan_seimbang_per_fold():
    man = _man()
    sub = s18.subset_latih(man, "suno", seed=42)
    dev = sub[sub.split == "dev"]
    assert set(dev[dev.label == "ai"].generator_family) == {"suno"}
    per_fold = dev.groupby(["fold", "label"]).size().unstack()
    assert (per_fold.ai == per_fold.real).all()
    assert per_fold.ai.tolist() == [2, 3, 4]
    # data uji tidak disentuh
    assert set(sub[sub.split == "test"].unique_id) == set(man[man.split == "test"].unique_id)


def test_subset_deterministik():
    man = _man()
    a = s18.subset_latih(man, "udio", seed=42)
    b = s18.subset_latih(man.sample(frac=1, random_state=0), "udio", seed=42)
    assert a.unique_id.tolist() == b.unique_id.tolist()


def test_ringkas_recall_spesifisitas_dan_status():
    trk = pd.DataFrame({
        "y_true":           [0, 0, 0, 0, 1, 1, 1, 1],
        "generator_family": ["human"] * 4 + ["suno", "suno", "udio", "udio"],
        "prob":             [0.1, 0.2, 0.3, 0.9, 0.8, 0.7, 0.6, 0.05],
        "y_pred":           [0, 0, 0, 1, 1, 1, 1, 0],
    })
    r = {x["uji"]: x for x in s18.ringkas(trk, "m", ["suno"], 0.5)}
    assert r["manusia"]["recall_atau_spesifisitas"] == 0.75
    assert r["suno"]["status"] == "in-domain" and r["suno"]["recall_atau_spesifisitas"] == 1.0
    assert r["udio"]["status"] == "lintas generator" and r["udio"]["recall_atau_spesifisitas"] == 0.5
    assert np.isclose(r["udio"]["balanced_accuracy"], 0.625)
