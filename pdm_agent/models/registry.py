"""
Model registry — stores trained models keyed by (machine_id, framing).
Models are never automatically swapped into the live registry without review.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

from pdm_agent.contracts.prediction import Framing
from .base import BaseModel

log = logging.getLogger(__name__)

_RegistryKey = Tuple[str, Framing]   # (machine_id OR class_id, framing)


class ModelRegistry:
    """
    In-memory + disk-backed registry.
    Every model entry is (model, validated=bool).
    Only validated models are returned by get_live_model().
    """

    def __init__(self, storage_dir: Optional[Path] = None) -> None:
        self._live: Dict[_RegistryKey, BaseModel] = {}
        self._staged: Dict[_RegistryKey, BaseModel] = {}
        self._storage_dir = storage_dir or Path("model_store")
        self._storage_dir.mkdir(parents=True, exist_ok=True)

    def stage(self, key: _RegistryKey, model: BaseModel) -> None:
        """Add a newly trained model to the staging area pending review."""
        self._staged[key] = model
        log.info("Model staged: %s / %s — awaiting validation + review.", key[0], key[1])

    def promote(self, key: _RegistryKey) -> None:
        """Promote staged model to live after human review."""
        if key not in self._staged:
            raise KeyError(f"No staged model for {key}")
        self._live[key] = self._staged.pop(key)
        log.info("Model promoted to live: %s / %s", key[0], key[1])

    def get_live_model(self, machine_id: str, framing: Framing) -> Optional[BaseModel]:
        return self._live.get((machine_id, framing))

    def get_staged_model(self, machine_id: str, framing: Framing) -> Optional[BaseModel]:
        return self._staged.get((machine_id, framing))

    def save(self, key: _RegistryKey, model: BaseModel) -> Path:
        filename = f"{key[0]}__{key[1].value}.pkl"
        path = self._storage_dir / filename
        with open(path, "wb") as f:
            pickle.dump(model, f)
        return path

    def load(self, key: _RegistryKey) -> Optional[BaseModel]:
        filename = f"{key[0]}__{key[1].value}.pkl"
        path = self._storage_dir / filename
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def list_live(self) -> list[_RegistryKey]:
        return list(self._live.keys())


_registry: Optional[ModelRegistry] = None


def get_model_registry(storage_dir: Optional[Path] = None) -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry(storage_dir=storage_dir)
    return _registry
