"""Wrapper XGBoost. Menjaga urutan nama fitur agar tidak bergeser."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.config.schema import XGBoostConfig


class XGBoostDetector:
    def __init__(self, cfg: XGBoostConfig, feature_names: list[str]):
        self.cfg = cfg
        self.feature_names = list(feature_names)
        self.model = None

    def _params(self) -> dict:
        p = dict(
            objective=self.cfg.objective, eval_metric=self.cfg.eval_metric,
            n_estimators=self.cfg.n_estimators, learning_rate=self.cfg.learning_rate,
            max_depth=self.cfg.max_depth, subsample=self.cfg.subsample,
            colsample_bytree=self.cfg.colsample_bytree,
            min_child_weight=self.cfg.min_child_weight,
            reg_lambda=self.cfg.reg_lambda, random_state=self.cfg.seed,
            early_stopping_rounds=self.cfg.early_stopping_rounds, n_jobs=-1,
        )
        return p


    def fit(self, X_tr, y_tr, X_va, y_va):
        from xgboost import XGBClassifier
        self.model = XGBClassifier(**self._params())
        self.model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model belum dilatih/dimuat.")
        return self.model.predict_proba(X)[:, 1]

    def save(self, out_dir: str | Path) -> None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        # format native, BUKAN pickle: pickle rapuh terhadap versi library
        # dan merupakan risiko keamanan saat dimuat di server API
        self.model.save_model(d / "model.json")
        (d / "feature_order.json").write_text(
            json.dumps(self.feature_names, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, out_dir: str | Path, cfg: XGBoostConfig) -> "XGBoostDetector":
        from xgboost import XGBClassifier

        d = Path(out_dir)
        names = json.loads((d / "feature_order.json").read_text(encoding="utf-8"))
        obj = cls(cfg, names)
        obj.model = XGBClassifier()
        obj.model.load_model(d / "model.json")
        return obj

    def feature_importance(self) -> dict[str, float]:
        """Awasi `rolloff__mean` dan `band_10000_16000__*`. Kalau salah satunya
        masuk top-3, kemungkinan besar model membaca bandwidth cutoff generator,
        bukan artefak sintesis."""
        imp = self.model.feature_importances_
        return dict(sorted(zip(self.feature_names, map(float, imp)),
                           key=lambda kv: -kv[1]))
