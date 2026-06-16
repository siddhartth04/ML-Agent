"""
Problem-framing router (§4.3).

Pure decision logic — no data or ML required.

Decision tree (from spec):
  has_failure_labels?
  ├── no  → ANOMALY_DETECTION
  │         (still emits physics-based fault-frequency flags where class supports them)
  └── yes → has run-to-failure sequences (full degradation cycles)?
            ├── no  → CLASSIFICATION
            └── yes → RUL_REGRESSION / SURVIVAL

Framing is NOT fixed at onboarding; assets graduate as the label loop
(§4.11) accumulates events (§4.3 graduation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from pdm_agent.config.settings import get_settings
from pdm_agent.contracts.prediction import Framing


class FramingLevel(str, Enum):
    anomaly = "anomaly"
    classification = "classification"
    rul = "rul"


@dataclass
class LabelSummary:
    """Statistics about available labels for one asset / one class pool."""
    confirmed_failure_count: int = 0
    run_to_failure_cycle_count: int = 0        # full degradation cycles
    false_alarm_count: int = 0
    total_windows: int = 0

    @property
    def has_failure_labels(self) -> bool:
        return self.confirmed_failure_count > 0

    @property
    def has_rtf_sequences(self) -> bool:
        return self.run_to_failure_cycle_count > 0


@dataclass
class FramingDecision:
    framing: Framing
    level: FramingLevel
    rationale: str
    physics_applicable: bool = False
    # What would unlock the NEXT framing level — displayed in graduation field
    next_level_requirement: Optional[str] = None
    # Pool scope used for supervised models
    pool_scope: str = "per_asset"             # "per_asset" | "per_class_pooled"


class FramingRouter:
    """
    Stateless framing decision engine.
    Call decide() with the current label summary for an asset.
    The caller is responsible for persisting FramingDecision to provenance.
    """

    def __init__(self) -> None:
        self._settings = get_settings()

    def decide(
        self,
        labels: LabelSummary,
        equipment_class: str = "",
        physics_enabled: bool = False,
    ) -> FramingDecision:
        """
        Returns the appropriate framing given current label availability.
        physics_enabled is True when the asset's class has physics features.
        """
        min_cls = self._settings.min_failure_labels_for_classification
        min_rul = self._settings.min_rtf_cycles_for_rul

        if not labels.has_failure_labels:
            return FramingDecision(
                framing=Framing.anomaly_detection,
                level=FramingLevel.anomaly,
                rationale=(
                    "No confirmed failure events found in label history. "
                    "Anomaly detection learns the normal operational envelope. "
                    "A failure prediction cannot be made without failure examples."
                ),
                physics_applicable=physics_enabled,
                next_level_requirement=(
                    f"≥{min_cls} confirmed failures on this asset's class pool"
                ),
                pool_scope="per_asset",
            )

        if labels.confirmed_failure_count < min_cls:
            return FramingDecision(
                framing=Framing.anomaly_detection,
                level=FramingLevel.anomaly,
                rationale=(
                    f"Only {labels.confirmed_failure_count} confirmed failure(s) found "
                    f"(need ≥{min_cls} for classification). Staying on anomaly detection "
                    "with physics fault-frequency flags applied."
                ),
                physics_applicable=physics_enabled,
                next_level_requirement=(
                    f"≥{min_cls} confirmed failures on this asset's class pool"
                ),
                pool_scope="per_asset",
            )

        if not labels.has_rtf_sequences or labels.run_to_failure_cycle_count < min_rul:
            return FramingDecision(
                framing=Framing.classification,
                level=FramingLevel.classification,
                rationale=(
                    f"{labels.confirmed_failure_count} confirmed failures available; "
                    f"only {labels.run_to_failure_cycle_count} full run-to-failure cycle(s) "
                    f"(need ≥{min_rul} for RUL). Using binary failure classification "
                    "pooled across same-class assets."
                ),
                physics_applicable=physics_enabled,
                next_level_requirement=(
                    f"≥{min_rul} full run-to-failure degradation sequences on this class"
                ),
                pool_scope="per_class_pooled",
            )

        return FramingDecision(
            framing=Framing.rul_regression,
            level=FramingLevel.rul,
            rationale=(
                f"{labels.run_to_failure_cycle_count} full run-to-failure cycles available. "
                "RUL regression (or survival analysis) is the most informative framing."
            ),
            physics_applicable=physics_enabled,
            next_level_requirement=None,
            pool_scope="per_class_pooled",
        )

    def graduation_status(self, labels: LabelSummary) -> dict:
        """Returns current level and what unlocks the next, for provenance/UI."""
        decision = self.decide(labels)
        return {
            "current_level": decision.level.value,
            "next_level_unlocks_when": decision.next_level_requirement,
            "framing": decision.framing.value,
        }
