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
from mapie.regression import SplitConformalRegressor  # type: ignore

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
        self._mapie: Optional[SplitConformalRegressor] = None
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

        # Train on 80%, calibrate conformal intervals on 20%
        split = int(0.8 * len(X))
        X_tr, X_cal = X[:split], X[split:]
        y_tr, y_cal = y[:split], y[split:]

        self._lgbm.fit(X_tr, y_tr)

        if len(X_cal) > 0:
            self._mapie = SplitConformalRegressor(
                estimator=self._lgbm,
                confidence_level=self._confidence,
                prefit=True,
            )
            self._mapie.conformalize(X_cal, y_cal)
        else:
            self._mapie = None

        try:
            self._explainer = shap.TreeExplainer(self._lgbm)
        except Exception:
            self._explainer = None
        self.trained_at = datetime.now(timezone.utc)
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        return self.predict_batch(X)[0]

    def predict_batch(self, X: np.ndarray) -> List[ModelPrediction]:
        if self._lgbm is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        preds = self._lgbm.predict(X)

        if self._mapie is not None:
            # MAPIE 1.4.x: predict_interval returns (point_preds, intervals)
            # intervals shape is (n_samples, 2, 1) → squeeze trailing axis
            _, intervals = self._mapie.predict_interval(X)
            intervals = np.asarray(intervals)
            if intervals.ndim == 3:
                intervals = intervals[:, :, 0]
        else:
            intervals = None

        shap_vals = None
        if self._explainer is not None:
            try:
                shap_vals = self._explainer.shap_values(X)
            except Exception:
                shap_vals = None

        results = []
        for i, pred in enumerate(preds):
            if intervals is not None:
                low, high = float(intervals[i, 0]), float(intervals[i, 1])
            else:
                margin = abs(float(pred)) * 0.2
                low, high = float(pred) - margin, float(pred) + margin
            results.append(
                ModelPrediction(
                    value=float(pred),
                    interval_low=low,
                    interval_high=high,
                    confidence_level=self._confidence,
                    shap_values=shap_vals[i] if shap_vals is not None else None,
                    feature_names=self.feature_names,
                )
            )
        return results
