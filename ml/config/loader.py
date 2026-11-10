"""Muat/simpan konfigurasi YAML <-> objek Pydantic."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ml.config.schema import ExperimentConfig


def _gabung(dasar: dict, atas: dict) -> dict:
    """Penggabungan DALAM, bukan sekadar update di level atas.

    `{"preprocess": {"lowpass_hz": 3054, "sample_rate": 32000}}` digabung
    dengan `{"preprocess": {"sample_rate": 22050}}` harus menghasilkan
    keduanya, bukan membuang lowpass_hz.
    """
    out = dict(dasar)
    for k, v in atas.items():
        out[k] = _gabung(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _muat_mentah(p: Path, dilihat: set[Path] | None = None) -> dict:
    dilihat = dilihat or set()
    p = p.resolve()
    if p in dilihat:
        raise ValueError(f"extends melingkar: {p}")
    dilihat.add(p)

    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    induk = raw.pop("extends", None)
    if induk:
        dasar_p = (p.parent / induk)
        if not dasar_p.exists():
            raise FileNotFoundError(
                f"{p.name} memakai `extends: {induk}` tapi berkas itu tidak ada "
                f"di {dasar_p.parent}")
        raw = _gabung(_muat_mentah(dasar_p, dilihat), raw)
    return raw


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Mendukung `extends: <berkas>.yaml` untuk pewarisan konfigurasi.

    Sebelum ini kunci `extends` DIABAIKAN diam-diam: configs/run_*.yaml dimuat
    dengan seluruh nilai default schema, bukan mewarisi experiment.yaml.
    Akibatnya `lowpass_hz` -- yang tidak punya default -- menjadi None di
    artifact, sehingga model dilatih pada audio yang dipotong 3.054 Hz tapi
    diberi audio pita penuh saat inference. Tidak ada error, hanya prediksi
    yang salah. Uji regresinya ada di tests/unit/test_config.py.
    """
    return ExperimentConfig(**_muat_mentah(Path(path)))


def dump_json(model, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(model.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_json(cls, path: str | Path):
    return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
