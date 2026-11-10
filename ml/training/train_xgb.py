"""Training XGBoost dari matriks fitur yang sudah diekstraksi."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config.schema import AggregationConfig, XGBoostConfig
from ml.evaluation.aggregator import to_track_level
from ml.evaluation.metrics import track_metrics
from ml.models.xgboost_model import XGBoostDetector


def train_xgboost(train_X, train_y, val_X, val_y, val_meta: pd.DataFrame,
                  feature_names: list[str], cfg: XGBoostConfig,
                  agg: AggregationConfig) -> tuple[XGBoostDetector, dict]:
    det = XGBoostDetector(cfg, feature_names).fit(train_X, train_y, val_X, val_y)
    seg = val_meta.copy()
    seg["prob"] = det.predict_proba(val_X)
    seg["y_true"] = val_y.astype(int)
    trk = to_track_level(seg, agg)
    return det, {"val_track_metrics": track_metrics(trk),
                 "best_iteration": int(getattr(det.model, "best_iteration", -1))}
