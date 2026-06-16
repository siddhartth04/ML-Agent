"""
Autoencoder anomaly model (§4.5) — for high-dimensional / sequential data.

Reconstruction error as anomaly score.
Falls back gracefully when PyTorch is unavailable (raises ImportError with guidance).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np

from pdm_agent.models.base import BaseModel, ModelPrediction


class _AutoencoderNet:
    """Lightweight autoencoder wrapper around PyTorch."""

    def __init__(self, input_dim: int, hidden_dims: List[int]) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError as e:
            raise ImportError(
                "PyTorch is required for AutoencoderAnomalyModel. "
                "Install it with: pip install torch"
            ) from e

        import torch.nn as nn

        encoder_layers: List[nn.Module] = []
        in_dim = input_dim
        for h in hidden_dims:
            encoder_layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h

        decoder_layers: List[nn.Module] = []
        for h in reversed(hidden_dims[:-1]):
            decoder_layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        decoder_layers.append(nn.Linear(in_dim, input_dim))

        self.encoder = nn.Sequential(*encoder_layers)
        self.decoder = nn.Sequential(*decoder_layers)
        self.model = nn.Sequential(self.encoder, self.decoder)

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        import torch
        xt = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            out = self.model(xt)
        return out.numpy()


class AutoencoderAnomalyModel(BaseModel):
    model_id = "autoencoder_anomaly"

    def __init__(
        self,
        hidden_dims: Optional[List[int]] = None,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self._hidden_dims = hidden_dims or [64, 32, 16]
        self._epochs = epochs
        self._batch_size = batch_size
        self._lr = lr
        self._seed = seed
        self._net: Optional[_AutoencoderNet] = None
        self._threshold_mean: float = 0.0
        self._threshold_std: float = 1.0
        self.model_version = "1"
        self.trained_at = None
        self.feature_names: List[str] = []

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
    ) -> "AutoencoderAnomalyModel":
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError as e:
            raise ImportError("PyTorch required for AutoencoderAnomalyModel.") from e

        torch.manual_seed(self._seed)
        input_dim = X.shape[1]
        self._net = _AutoencoderNet(input_dim, self._hidden_dims)

        Xt = torch.tensor(X, dtype=torch.float32)
        loader = DataLoader(TensorDataset(Xt), batch_size=self._batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self._net.model.parameters(), lr=self._lr)
        criterion = nn.MSELoss()

        self._net.model.train()
        for _ in range(self._epochs):
            for (batch,) in loader:
                optimizer.zero_grad()
                recon = self._net.model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()

        # Calibrate threshold on training reconstruction errors
        self._net.model.eval()
        recon = self._net.reconstruct(X)
        errors = np.mean((X - recon) ** 2, axis=1)
        self._threshold_mean = float(errors.mean())
        self._threshold_std = float(errors.std()) + 1e-6
        self.trained_at = datetime.now(timezone.utc)
        self.feature_names = feature_names or []
        return self

    def predict(self, X: np.ndarray) -> ModelPrediction:
        return self.predict_batch(X)[0]

    def predict_batch(self, X: np.ndarray) -> List[ModelPrediction]:
        if self._net is None:
            raise RuntimeError("Model not fitted.")
        recon = self._net.reconstruct(X)
        errors = np.mean((X - recon) ** 2, axis=1)
        # Normalize via sigmoid relative to training distribution
        scores = 1 / (1 + np.exp(-(errors - self._threshold_mean) / self._threshold_std))
        results = []
        for score in scores:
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
