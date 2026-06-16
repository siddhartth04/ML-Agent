"""
Plugin registry for equipment classes (§3a, §9).

Adding a new class = dropping a YAML file into config/ontology/ and
registering it here (or auto-discovering it).  Nothing else changes.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Dict, Optional

import yaml

from .schema import EquipmentClass

_ONTOLOGY_DIR = Path(__file__).parent.parent / "config" / "ontology"


class ClassRegistry:
    """
    Holds all known EquipmentClass definitions.
    Ships with one populated class (rotating_equipment).
    Additional classes are config additions, not code changes.
    """

    def __init__(self) -> None:
        self._classes: Dict[str, EquipmentClass] = {}

    def register(self, eq_class: EquipmentClass) -> None:
        self._classes[eq_class.name] = eq_class

    def get(self, name: str) -> Optional[EquipmentClass]:
        return self._classes.get(name)

    def list_classes(self) -> list[str]:
        return list(self._classes.keys())

    def load_from_yaml(self, path: Path) -> None:
        with open(path) as f:
            data = yaml.safe_load(f)
        eq = EquipmentClass(**data)
        self.register(eq)

    def load_directory(self, directory: Path = _ONTOLOGY_DIR) -> None:
        for yaml_file in sorted(directory.glob("*.yaml")):
            self.load_from_yaml(yaml_file)

    def best_match(self, candidate: str) -> Optional[str]:
        """Exact match first, then substring, then None."""
        candidate_lower = candidate.lower()
        if candidate_lower in self._classes:
            return candidate_lower
        for name in self._classes:
            if candidate_lower in name or name in candidate_lower:
                return name
        return None


# Module-level singleton — all code imports this
_registry: Optional[ClassRegistry] = None


def get_registry() -> ClassRegistry:
    global _registry
    if _registry is None:
        _registry = ClassRegistry()
        if _ONTOLOGY_DIR.exists():
            _registry.load_directory()
    return _registry
