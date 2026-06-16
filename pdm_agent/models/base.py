"""
Base model interface (§4.5).

All model implementations must subclass BaseModel.
The plugin interface ensures the framing router and inference path
work with any model implementation without knowing its internals.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ModelPrediction:
    """
    Raw output from one model — not yet the full PredictionObject.
    The inference engine wraps this into PredictionObject.
    """
    value: float                           # probability, anomaly score, or RUL point estimate
    interval_low: float
    interval_high: float
    confidence_level: float = 0.8         # confidence of the interval
    shap_values: Optional[np.ndarray] = None
    feature_names: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


class BaseModel(abc.ABC):
    """
    Plugin interface — adding a new model = implementing this class.
    Nothing in the inference path needs to change.
    """

    model_id: str = "base"
    model_version: str = "0"
    trained_at: Optional[datetime] = None
    feature_names: List[str] = field(default_factory=list)

    @abc.abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "BaseModel":
        """Train the model. y=None for unsupervised (anomaly detection)."""
        ...

    @abc.abstractmethod
    def predict(self, X: np.ndarray) -> ModelPrediction:
        """
        Produce a single prediction for the most recent window (inference path).
        X has shape (1, n_features) for inference, (n_samples, n_features) for batch.
        """
        ...

    @abc.abstractmethod
    def predict_batch(self, X: np.ndarray) -> List[ModelPrediction]:
        """Batch predictions — used during validation."""
        ...

    def is_fitted(self) -> bool:
        return self.trained_at is not None
