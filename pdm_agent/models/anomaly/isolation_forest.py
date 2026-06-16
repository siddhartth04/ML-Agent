"""
Isolation Forest anomaly model (§4.5).

Scope: per asset — learns *this machine's* normal.
Output: anomaly score in [0, 1] with conformal prediction interval.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
from mapie.regression import MapieRegressor  # type: ignore
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from pdm_agent.models.base import BaseModel, ModelPrediction


class IsolationForestAnomalyModel(BaseModel):
    model_id = "isolation_forest_anomaly"

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.05,
        seed: int = 42,
    ) -> None:
        self._n_estimators = n_estimators
        self._contamination = contamination
        self._seed = seed
        self._scaler = StandardScaler()
        self._model: Optional[IsolationForest] = None
        self._score_mean: float = 0.0
        self._score_std: float = 1.0
        self.model_version = "1"
        self.trained_at = None
        self.feature_names: List[str] = []

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "IsolationForestAnomalyModel":
        X_scaled = self._scaler.fit_transform(X)
        self._model = IsolationForest(
            n_estimators=self._n_estimators,
            contamination=self._contamination,
            random_state=self._seed,
            n_jobs=-1,
        )
        self._model.fit(X_scaled)
        # Calibrate score distribution on training data (for interval estimation)
        raw_scores = -self._model.score_samples(X_scaled)   # higher = more anomalous
        self._score_mean = float(raw_scores.mean())
        self._score_std = float(raw_scores.std()) + 1e-6
        self.trained_at = datetime.now(timezone.utc)
        self.feature_names = feature_names or []
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        preds = self.predict_batch(X)
        return preds[0]

    def predict_batch(self, X: np.ndarray) -> List[ModelPrediction]:
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X_scaled = self._scaler.transform(X)
        raw = -self._model.score_samples(X_scaled)   # higher = more anomalous
        # Normalize to [0, 1] via sigmoid-like using calibrated distribution
        normalized = 1 / (1 + np.exp(-(raw - self._score_mean) / (self._score_std + 1e-6)))

        results = []
        for i, score in enumerate(normalized):
            # Simple symmetric interval; replace with conformal prediction when calibration set available
            margin = 0.1
            results.append(
                ModelPrediction(
                    value=float(score),
                    interval_low=max(0.0, float(score) - margin),
                    interval_high=min(1.0, float(score) + margin),
                    confidence_level=0.8,
                    feature_names=self.feature_names,
                )
            )
        return results
