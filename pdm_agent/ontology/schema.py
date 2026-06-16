"""
Equipment-class ontology (§3a).

Taxonomy follows ISO 14224 (equipment classes/failure modes) and ISO 13374
(condition-monitoring processing stages). Do not invent a taxonomy from scratch.

Three nested levels:
  EquipmentClass → ComponentType → FailureMode

The PhysicsParams struct carries asset-specific geometry needed for
deterministic physics features (e.g. bearing fault frequencies).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class FailureMode(BaseModel):
    name: str                     # e.g. "bearing_outer_race"
    iso_code: Optional[str] = None
    description: str = ""
    physics_features: List[str] = Field(default_factory=list)
    # which physics feature names are relevant; e.g. ["bpfo_energy", "bpfo_sideband"]


class ComponentType(BaseModel):
    name: str                     # e.g. "bearing"
    failure_modes: List[FailureMode] = Field(default_factory=list)


class BearingGeometry(BaseModel):
    """BPFO/BPFI/BSF/FTF need these four dimensions (in consistent units)."""
    n_balls: int
    ball_diameter: float
    pitch_diameter: float
    contact_angle_deg: float      # degrees


class PhysicsParams(BaseModel):
    """
    Per-asset physics parameters captured at onboarding.
    Fields are optional; only the sub-set relevant to the asset's class is populated.
    """
    rpm_source_tag: Optional[str] = None          # sensor tag that carries shaft RPM
    nominal_rpm: Optional[float] = None           # fallback when live RPM unavailable
    bearing: Optional[BearingGeometry] = None
    # Extend: gear tooth counts, impeller vanes, winding poles, etc.


class EquipmentClass(BaseModel):
    """
    One entry in the ontology. Adding a new equipment class is the *only* trigger
    for writing a new template; once written, every future asset of that class benefits.
    """
    name: str                          # e.g. "rotating_equipment"
    iso_14224_category: Optional[str] = None
    description: str = ""
    sub_classes: List[str] = Field(default_factory=list)   # e.g. ["motor", "pump", "fan"]
    components: List[ComponentType] = Field(default_factory=list)
    required_sensor_roles: List[str] = Field(default_factory=list)
    optional_sensor_roles: List[str] = Field(default_factory=list)
    # roles from the canonical role vocabulary that are meaningful for this class

    default_model: Dict[str, str] = Field(default_factory=dict)
    # framing → model class name; e.g. {"classification": "LGBMClassifier"}

    physics_features_enabled: bool = False
    physics_param_schema: Optional[str] = None   # name of PhysicsParams sub-schema


class Asset(BaseModel):
    """
    A single physical machine tracked by the system.
    This is the join point between raw sensor data and the ontology.
    """
    asset_id: str
    customer_id: str
    display_name: str = ""
    equipment_class: str                         # FK → EquipmentClass.name
    sub_class: Optional[str] = None              # e.g. "pump"
    components: List[str] = Field(default_factory=list)   # component names present
    physics_params: PhysicsParams = Field(default_factory=PhysicsParams)
    criticality: str = "medium"                  # low | medium | high | critical
    line: Optional[str] = None                   # production line identifier
    class_mapping_confidence: float = 1.0
    class_mapping_rationale: str = ""
    # per-machine calibration settings (§8 — set with real data)
    retrain_cadence_days: int = 30
    inference_window_seconds: int = 3600
    alert_threshold: float = 0.65
