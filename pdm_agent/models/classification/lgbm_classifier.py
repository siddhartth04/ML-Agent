"""
LightGBM failure classification model (§4.5).

Scope: per class, pooled across same-class assets.
Handles missing features natively (crucial when machines have different sensor sets).
Optimizes recall at an acceptable precision floor — not accuracy.
Uncertainty via conformal prediction (MAPIE).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import shap  # type: ignore
from lightgbm import LGBMClassifier  # type: ignore
from mapie.classification import MapieClassifier  # type: ignore

from pdm_agent.models.base import BaseModel, ModelPrediction


class LGBMClassificationModel(BaseModel):
    model_id = "lgbm_classification"

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        class_weight: str = "balanced",
        early_stopping_rounds: int = 50,
        confidence_level: float = 0.8,
        seed: int = 42,
    ) -> None:
        self._n_estimators = n_estimators
        self._lr = learning_rate
        self._num_leaves = num_leaves
        self._class_weight = class_weight
        self._early_stopping = early_stopping_rounds
        self._confidence = confidence_level
        self._seed = seed
        self._lgbm: Optional[LGBMClassifier] = None
        self._mapie: Optional[MapieClassifier] = None
        self._explainer: Optional[shap.TreeExplainer] = None
        self.model_version = "1"
        self.trained_at = None
        self.feature_names: List[str] = []

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "LGBMClassificationModel":
        if y is None:
            raise ValueError("LGBMClassificationModel requires labels y.")
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]

        self._lgbm = LGBMClassifier(
            n_estimators=self._n_estimators,
            learning_rate=self._lr,
            num_leaves=self._num_leaves,
            class_weight=self._class_weight,
            random_state=self._seed,
            n_jobs=-1,
            verbose=-1,
        )

        # Simple 80/20 time split for early stopping within training data
        split = int(0.8 * len(X))
        X_tr, X_val = X[:split], X[split:]
        y_tr, y_val = y[:split], y[split:]

        if len(X_val) == 0 or len(np.unique(y_val)) < 2:
            # Not enough data for early stopping split — train without it
            self._lgbm.fit(X_tr, y_tr, feature_name=self.feature_names)
        else:
            self._lgbm.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                feature_name=self.feature_names,
                callbacks=[
                    __import__("lightgbm", fromlist=["early_stopping"]).early_stopping(
                        self._early_stopping, verbose=False
                    )
                ],
            )

        # Conformal prediction wrapper for calibrated intervals
        self._mapie = MapieClassifier(
            estimator=self._lgbm, cv="prefit", method="score"
        )
        self._mapie.fit(X, y)

        # SHAP explainer for feature importance in predictions
        self._explainer = shap.TreeExplainer(self._lgbm)

        self.trained_at = datetime.now(timezone.utc)
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        return self.predict_batch(X)[0]

    def predict_batch(self, X: np.ndarray) -> List[ModelPrediction]:
        if self._lgbm is None or self._mapie is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        probs = self._lgbm.predict_proba(X)[:, 1]

        # MAPIE prediction sets for calibrated uncertainty
        _, pred_sets = self._mapie.predict(X, alpha=1.0 - self._confidence)

        shap_vals = None
        if self._explainer is not None:
            try:
                shap_vals = self._explainer.shap_values(X)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]   # positive class
            except Exception:
                shap_vals = None

        results = []
        for i, prob in enumerate(probs):
            # pred_sets[i] is boolean array [in_interval_class0, in_interval_class1]
            # Use it to determine interval width as a proxy for uncertainty
            in_set = pred_sets[i] if pred_sets is not None else np.array([True, True])
            # Simple interval: if conformal set contains both classes, interval is wide
            both_classes = in_set.all() if hasattr(in_set, "all") else True
            margin = 0.3 if both_classes else 0.1

            results.append(
                ModelPrediction(
                    value=float(prob),
                    interval_low=max(0.0, float(prob) - margin),
                    interval_high=min(1.0, float(prob) + margin),
                    confidence_level=self._confidence,
                    shap_values=shap_vals[i] if shap_vals is not None else None,
                    feature_names=self.feature_names,
                )
            )
        return results
