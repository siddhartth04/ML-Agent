"""
Gradient-boosted RUL regression model (§4.5).

Scope: per class, pooled across same-class assets.
Output: RUL point estimate (seconds/cycles) + conformal interval.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import shap  # type: ignore
from lightgbm import LGBMRegressor  # type: ignore
from mapie.regression import MapieRegressor  # type: ignore

from pdm_agent.models.base import BaseModel, ModelPrediction


class GBRULModel(BaseModel):
    model_id = "gb_rul_regression"

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        confidence_level: float = 0.8,
        seed: int = 42,
    ) -> None:
        self._n_estimators = n_estimators
        self._lr = learning_rate
        self._confidence = confidence_level
        self._seed = seed
        self._lgbm: Optional[LGBMRegressor] = None
        self._mapie: Optional[MapieRegressor] = None
        self._explainer = None
        self.model_version = "1"
        self.trained_at = None
        self.feature_names: List[str] = []

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "GBRULModel":
        if y is None:
            raise ValueError("GBRULModel requires RUL labels y.")
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]

        self._lgbm = LGBMRegressor(
            n_estimators=self._n_estimators,
            learning_rate=self._lr,
            random_state=self._seed,
            n_jobs=-1,
            verbose=-1,
        )

        # MAPIE: train base model then calibrate conformal intervals
        self._mapie = MapieRegressor(
            estimator=self._lgbm,
            method="plus",
            cv=5,
            random_state=self._seed,
        )
        self._mapie.fit(X, y)

        self._explainer = shap.TreeExplainer(self._lgbm)
        self.trained_at = datetime.now(timezone.utc)
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        return self.predict_batch(X)[0]

    def predict_batch(self, X: np.ndarray) -> List[ModelPrediction]:
        if self._mapie is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        preds, intervals = self._mapie.predict(
            X, alpha=1.0 - self._confidence
        )
        # intervals shape: (n_samples, 2, 1) → squeeze
        intervals = intervals.squeeze(-1)   # (n_samples, 2)

        shap_vals = None
        if self._explainer is not None:
            try:
                shap_vals = self._explainer.shap_values(X)
            except Exception:
                shap_vals = None

        results = []
        for i, pred in enumerate(preds):
            results.append(
                ModelPrediction(
                    value=float(pred),
                    interval_low=float(intervals[i, 0]),
                    interval_high=float(intervals[i, 1]),
                    confidence_level=self._confidence,
                    shap_values=shap_vals[i] if shap_vals is not None else None,
                    feature_names=self.feature_names,
                )
            )
        return results
