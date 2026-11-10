"""Model artifact: immutable, self-describing, ter-versi.

Aturan:
  1. Immutable   -- v1 tidak pernah ditimpa; perubahan apa pun -> v2
  2. Self-describing -- inference tidak butuh berkas dari luar direktori artifact
  3. Fail loud   -- kalau preprocess config XGBoost != ResNet, GAGAL SAAT STARTUP
  4. Tanpa pickle -- XGBoost native json, PyTorch state_dict
  5. feature_order.json KRITIS -- XGBoost memetakan kolom by posisi
"""
from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ml.config.schema import (
    AggregationConfig, FeatureConfig, MelConfig, PreprocessConfig,
    ResNetConfig, XGBoostConfig,
)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _lib_versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "librosa", "soundfile", "xgboost",
                "torch", "torchvision", "sklearn", "pandas"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "not_installed"
    return out


@dataclass
class Lineage:
    """Menjawab: model yang dipakai web ini berasal dari eksperimen mana?"""
    model_version: str
    experiment_run_id: str
    dataset_version: str
    dataset_manifest_sha256: str
    split_manifest_sha256: str
    split_seed: int
    train_seed: int
    n_groups_train: int
    n_groups_test: int
    n_tracks_train: int
    n_tracks_test: int
    generators_in_train: list[str]
    generators_held_out: list[str]
    tuning_budget_trials: int
    best_hyperparameters: dict
    training_date_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    git_commit: str = field(default_factory=_git_commit)
    library_versions: dict = field(default_factory=_lib_versions)


def save_artifact(out_dir: str | Path, *, preprocess: PreprocessConfig,
                  mel: MelConfig | None = None, features: FeatureConfig | None = None,
                  model_cfg: XGBoostConfig | ResNetConfig, aggregation: AggregationConfig,
                  lineage: Lineage, metrics: dict, label_map: dict | None = None,
                  norm_stats: dict | None = None, feature_order: list[str] | None = None) -> Path:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    w = lambda name, obj: (d / name).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    w("preprocess_config.json", preprocess.model_dump(mode="json"))
    w("model_config.json", model_cfg.model_dump(mode="json"))
    w("aggregation.json", aggregation.model_dump(mode="json"))
    w("label_map.json", label_map or {"0": "real", "1": "ai"})
    w("metrics.json", metrics)
    w("lineage.json", asdict(lineage))
    if mel is not None:
        w("spectrogram_config.json", mel.model_dump(mode="json"))
    if features is not None:
        w("feature_config.json", features.model_dump(mode="json"))
    if feature_order is not None:
        w("feature_order.json", feature_order)
    if norm_stats is not None:
        w("norm_stats.json", norm_stats)
    return d


def load_json(d: str | Path, name: str) -> dict | list:
    return json.loads((Path(d) / name).read_text(encoding="utf-8"))


def assert_compatible(dir_a: str | Path, dir_b: str | Path) -> None:
    """FAIL LOUD saat startup, bukan diam-diam menghasilkan hasil salah."""
    a = load_json(dir_a, "preprocess_config.json")
    b = load_json(dir_b, "preprocess_config.json")
    if a != b:
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        raise RuntimeError(
            "preprocess_config XGBoost dan ResNet TIDAK SAMA. "
            f"Perbedaan: {diff}. Kedua model harus dilatih dengan preprocessing identik."
        )
