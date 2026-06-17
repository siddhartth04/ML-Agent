"""
Weibull AFT / Cox PH survival model (§4.5).

Survival analysis is often the statistically correct framing for RUL
because it handles censored observations (machines that haven't failed yet).
Uses the `lifelines` library.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import pandas as pd

from pdm_agent.models.base import BaseModel, ModelPrediction


class WeibullAFTModel(BaseModel):
    """
    Weibull Accelerated Failure Time model.

    y must be a structured array or DataFrame with columns:
      - 'duration': observed time (in whatever units the RUL is measured in)
      - 'event':    1 = failure observed, 0 = censored
    """

    model_id = "weibull_aft_survival"

    def __init__(
        self,
        confidence_level: float = 0.8,
        penalizer: float = 0.01,
    ) -> None:
        self._confidence = confidence_level
        self._penalizer = penalizer
        self._model = None
        self.model_version = "1"
        self.trained_at = None
        self.feature_names: List[str] = []

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "WeibullAFTModel":
        try:
            from lifelines import WeibullAFTFitter  # type: ignore
        except ImportError as e:
            raise ImportError("lifelines required for WeibullAFTModel.") from e

        if y is None:
            raise ValueError("WeibullAFTModel requires y as a DataFrame or structured array.")

        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        df = pd.DataFrame(X, columns=self.feature_names)

        if isinstance(y, pd.DataFrame):
            df["duration"] = y["duration"].values
            df["event"] = y["event"].values
        elif isinstance(y, np.ndarray) and y.dtype.names:
            df["duration"] = y["duration"]
            df["event"] = y["event"]
        else:
            raise ValueError(
                "y must be a DataFrame with 'duration'/'event' columns, "
                "or a structured numpy array."
            )

        self._model = WeibullAFTFitter(penalizer=self._penalizer)
        self._model.fit(df, duration_col="duration", event_col="event")
        self.trained_at = datetime.now(timezone.utc)
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        return self.predict_batch(X)[0]

    def predict_batch(self, X: np.ndarray) -> List[ModelPrediction]:
        if self._model is None:
            raise RuntimeError("Model not fitted.")

        df = pd.DataFrame(X, columns=self.feature_names)
        # Median survival time as point estimate
        median_rul = self._model.predict_median(df).values
        alpha = 1.0 - self._confidence

        results = []
        for i, rul in enumerate(median_rul):
            # Use percentile bands of predicted survival time as interval.
            # predict_percentile(p) returns the time t at which survival S(t)=p,
            # so a HIGH p gives an EARLY time and a LOW p gives a LATE time.
            # Sort the two endpoints so interval_low <= interval_high.
            t_a = float(self._model.predict_percentile(df.iloc[[i]], p=alpha / 2).values[0])
            t_b = float(self._model.predict_percentile(df.iloc[[i]], p=1 - alpha / 2).values[0])
            t_low, t_high = min(t_a, t_b), max(t_a, t_b)
            results.append(
                ModelPrediction(
                    value=float(rul),
                    interval_low=t_low,
                    interval_high=t_high,
                    confidence_level=self._confidence,
                    feature_names=self.feature_names,
                )
            )
        return results
