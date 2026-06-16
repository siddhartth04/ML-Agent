"""
Output contract (§5) — every prediction the system emits is one of these.
Never return a bare number; always return a PredictionObject.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class Framing(str, Enum):
    anomaly_detection = "anomaly_detection"
    classification = "classification"
    rul_regression = "rul_regression"
    survival = "survival"


class PredictionType(str, Enum):
    failure_probability = "failure_probability"
    rul_estimate = "rul_estimate"
    anomaly_score = "anomaly_score"


class GapInterpretation(str, Enum):
    sensor_dropout = "sensor_dropout"
    machine_offline = "machine_offline"
    unknown = "unknown"


class ModelScope(str, Enum):
    per_asset = "per_asset"
    per_class_pooled = "per_class_pooled"


class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class PredictionInterval(BaseModel):
    low: float
    high: float
    confidence: float = Field(ge=0.0, le=1.0)


class PredictionValue(BaseModel):
    type: PredictionType
    value: float
    interval: PredictionInterval
    horizon: Optional[str] = None  # e.g. "14 days" for classification/RUL


class PhysicsFinding(BaseModel):
    fault_mode: str                 # e.g. "bearing_outer_race"
    evidence: str                   # e.g. "BPFO envelope energy +6dB vs baseline"
    frequency_hz: Optional[float] = None
    severity: Severity


class Uncertainty(BaseModel):
    confidence: float = Field(ge=0.0, le=1.0)
    basis: str                       # human-readable explanation of confidence source


class DataQuality(BaseModel):
    window_coverage: float = Field(ge=0.0, le=1.0)   # fraction of expected data present
    stale: bool
    gaps_detected: bool
    gap_interpretation: Optional[GapInterpretation] = None


class Provenance(BaseModel):
    model_id: str
    model_version: str
    model_scope: ModelScope
    features_used: List[str]
    history_span_backing_model: str   # e.g. "14 months"
    trained_at: datetime


class Graduation(BaseModel):
    current_level: str                        # "anomaly" | "classification" | "rul"
    next_level_unlocks_when: Optional[str] = None  # e.g. "≥12 confirmed failures on this class"


class PredictionObject(BaseModel):
    """
    The single output type of the PdM agent. Every path that produces a prediction
    must return this object — never a bare number or dict.
    """

    machine_id: str
    equipment_class: str
    timestamp: datetime
    framing: Framing

    prediction: PredictionValue
    physics_findings: List[PhysicsFinding] = Field(default_factory=list)
    uncertainty: Uncertainty
    data_quality: DataQuality
    provenance: Provenance
    graduation: Graduation

    abstained: bool = False
    abstain_reason: Optional[str] = None

    # LLM-generated, RAG-enriched, human-reviewed
    recommendation: Optional[str] = None

    @field_validator("abstain_reason")
    @classmethod
    def reason_required_when_abstained(cls, v: Optional[str], info) -> Optional[str]:
        if info.data.get("abstained") and not v:
            raise ValueError("abstain_reason must be set when abstained=True")
        return v

    def is_actionable(self, confidence_threshold: float = 0.4) -> bool:
        """False when the agent has abstained or confidence is too low to act."""
        return not self.abstained and self.uncertainty.confidence >= confidence_threshold

    def highest_severity_finding(self) -> Optional[PhysicsFinding]:
        order = {Severity.high: 2, Severity.medium: 1, Severity.low: 0}
        if not self.physics_findings:
            return None
        return max(self.physics_findings, key=lambda f: order[f.severity])
