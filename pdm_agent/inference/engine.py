"""
Inference engine (§4.7) — the "click".

On-demand path: fetch latest trailing window → feature layer → frozen model
→ attach uncertainty + data quality + provenance → return PredictionObject.

Must return in seconds. Never trains. Never retriggers retraining.
New data is incorporated as inference input (the window reads the newest data),
not by relearning.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np

from pdm_agent.contracts.prediction import (
    DataQuality,
    Framing,
    GapInterpretation,
    Graduation,
    ModelScope,
    PhysicsFinding,
    PredictionInterval,
    PredictionObject,
    PredictionType,
    PredictionValue,
    Provenance,
    Severity,
    Uncertainty,
)
from pdm_agent.features.pipeline import FeatureFrame, FeaturePipeline
from pdm_agent.models.base import BaseModel, ModelPrediction
from pdm_agent.models.registry import ModelRegistry
from pdm_agent.ontology.schema import Asset
from pdm_agent.routing.framing_router import FramingDecision

log = logging.getLogger(__name__)


class InferenceEngine:
    """
    Stateless inference engine. Constructed with the assets registry and model store.
    Call predict() whenever a user clicks "predict maintenance."
    """

    def __init__(
        self,
        model_registry: ModelRegistry,
        abstain_threshold: float = 0.4,
    ) -> None:
        self._model_registry = model_registry
        self._abstain_threshold = abstain_threshold

    def predict(
        self,
        asset: Asset,
        feature_frame: FeatureFrame,
        framing_decision: FramingDecision,
        label_summary_for_graduation: Optional[dict] = None,
    ) -> PredictionObject:
        """
        Single inference call. Returns a fully-populated PredictionObject.

        Args:
            asset: the physical machine being predicted
            feature_frame: precomputed features for the latest trailing window
            framing_decision: output of FramingRouter.decide()
            label_summary_for_graduation: optional {current_level, next_level_unlocks_when}
        """
        framing = framing_decision.framing
        model = self._model_registry.get_live_model(asset.asset_id, framing)

        # Build data quality object
        dq = DataQuality(
            window_coverage=feature_frame.window_coverage,
            stale=feature_frame.stale,
            gaps_detected=feature_frame.gaps_detected,
            gap_interpretation=(
                GapInterpretation(feature_frame.gap_interpretation)
                if feature_frame.gap_interpretation
                else None
            ),
        )

        # Abstain conditions
        if model is None:
            return self._abstain(
                asset=asset,
                framing=framing,
                data_quality=dq,
                reason="No trained model available for this asset and framing. "
                       "Train a model first via the background retraining pipeline.",
                framing_decision=framing_decision,
                label_summary=label_summary_for_graduation,
            )

        if feature_frame.window_coverage < 0.3:
            return self._abstain(
                asset=asset,
                framing=framing,
                data_quality=dq,
                reason=f"Window coverage too low ({feature_frame.window_coverage:.0%}) "
                       "to produce a reliable prediction.",
                framing_decision=framing_decision,
                label_summary=label_summary_for_graduation,
            )

        # Run inference
        fv = feature_frame.feature_vector
        if not fv:
            return self._abstain(
                asset=asset,
                framing=framing,
                data_quality=dq,
                reason="Empty feature vector — no usable sensor data in the window.",
                framing_decision=framing_decision,
                label_summary=label_summary_for_graduation,
            )

        feature_names = list(fv.keys())
        X = np.array([list(fv.values())], dtype=float)

        try:
            raw: ModelPrediction = model.predict(X)
        except Exception as exc:
            log.exception("Model prediction failed for %s", asset.asset_id)
            return self._abstain(
                asset=asset,
                framing=framing,
                data_quality=dq,
                reason=f"Model prediction error: {exc}",
                framing_decision=framing_decision,
                label_summary=label_summary_for_graduation,
            )

        # Confidence: combination of model output + data quality
        base_confidence = 1.0 - (raw.interval_high - raw.interval_low)  # tighter interval = more confident
        base_confidence = max(0.0, min(1.0, base_confidence))
        quality_penalty = (1.0 - feature_frame.window_coverage) * 0.3
        if feature_frame.gaps_detected:
            quality_penalty += 0.1
        if feature_frame.stale:
            quality_penalty += 0.2
        confidence = max(0.0, base_confidence - quality_penalty)

        if confidence < self._abstain_threshold:
            return self._abstain(
                asset=asset,
                framing=framing,
                data_quality=dq,
                reason=f"Confidence too low ({confidence:.2f} < {self._abstain_threshold}) "
                       "due to data quality issues.",
                framing_decision=framing_decision,
                label_summary=label_summary_for_graduation,
            )

        # Map framing to prediction type
        pred_type_map = {
            Framing.anomaly_detection: PredictionType.anomaly_score,
            Framing.classification: PredictionType.failure_probability,
            Framing.rul_regression: PredictionType.rul_estimate,
            Framing.survival: PredictionType.rul_estimate,
        }
        pred_type = pred_type_map[framing]
        horizon = "14 days" if framing == Framing.classification else None

        # Build physics findings from feature frame
        physics_findings = self._extract_physics_findings(feature_frame)

        # Build SHAP-based confidence basis
        basis = self._confidence_basis(raw, framing_decision)

        grad_data = label_summary_for_graduation or {}
        graduation = Graduation(
            current_level=grad_data.get("current_level", framing_decision.level.value),
            next_level_unlocks_when=grad_data.get(
                "next_level_unlocks_when", framing_decision.next_level_requirement
            ),
        )

        model_scope = (
            ModelScope.per_class_pooled
            if framing_decision.pool_scope == "per_class_pooled"
            else ModelScope.per_asset
        )

        return PredictionObject(
            machine_id=asset.asset_id,
            equipment_class=asset.equipment_class,
            timestamp=feature_frame.as_of,
            framing=framing,
            prediction=PredictionValue(
                type=pred_type,
                value=raw.value,
                interval=PredictionInterval(
                    low=raw.interval_low,
                    high=raw.interval_high,
                    confidence=raw.confidence_level,
                ),
                horizon=horizon,
            ),
            physics_findings=physics_findings,
            uncertainty=Uncertainty(confidence=confidence, basis=basis),
            data_quality=dq,
            provenance=Provenance(
                model_id=model.model_id,
                model_version=model.model_version,
                model_scope=model_scope,
                features_used=feature_names,
                history_span_backing_model="unknown",
                trained_at=model.trained_at or datetime.now(timezone.utc),
            ),
            graduation=graduation,
            abstained=False,
        )

    def _abstain(
        self,
        asset: Asset,
        framing: Framing,
        data_quality: DataQuality,
        reason: str,
        framing_decision: Optional[FramingDecision] = None,
        label_summary: Optional[dict] = None,
    ) -> PredictionObject:
        grad_data = label_summary or {}
        level = (framing_decision.level.value if framing_decision else "anomaly")
        next_req = (framing_decision.next_level_requirement if framing_decision else None)

        return PredictionObject(
            machine_id=asset.asset_id,
            equipment_class=asset.equipment_class,
            timestamp=datetime.now(timezone.utc),
            framing=framing,
            prediction=PredictionValue(
                type=PredictionType.anomaly_score,
                value=0.0,
                interval=PredictionInterval(low=0.0, high=1.0, confidence=0.0),
            ),
            physics_findings=[],
            uncertainty=Uncertainty(confidence=0.0, basis="Abstained — see abstain_reason"),
            data_quality=data_quality,
            provenance=Provenance(
                model_id="none",
                model_version="0",
                model_scope=ModelScope.per_asset,
                features_used=[],
                history_span_backing_model="n/a",
                trained_at=datetime.now(timezone.utc),
            ),
            graduation=Graduation(
                current_level=grad_data.get("current_level", level),
                next_level_unlocks_when=grad_data.get("next_level_unlocks_when", next_req),
            ),
            abstained=True,
            abstain_reason=reason,
        )

    def _extract_physics_findings(self, frame: FeatureFrame) -> List[PhysicsFinding]:
        """Convert elevated physics features into structured PhysicsFinding objects."""
        findings: List[PhysicsFinding] = []
        fv = frame.feature_vector

        fault_map = {
            "physics__bpfo_energy": ("bearing_outer_race", "BPFO envelope energy elevated vs baseline"),
            "physics__bpfi_energy": ("bearing_inner_race", "BPFI envelope energy elevated vs baseline"),
            "physics__bsf_energy":  ("bearing_ball_spin",  "BSF envelope energy elevated"),
            "physics__ftf_energy":  ("bearing_cage",       "FTF (cage) energy elevated"),
            "physics__1x_energy":   ("shaft_imbalance",    "1× running-speed energy elevated"),
            "physics__2x_energy":   ("shaft_misalignment", "2× running-speed energy elevated"),
        }

        for feat_key, (fault_mode, evidence_template) in fault_map.items():
            val = fv.get(feat_key)
            if val is None:
                continue
            # Simple severity heuristic: compare against rolling mean if available
            # (in production this would compare against a baseline from training)
            severity = (
                Severity.high if val > 0.7
                else Severity.medium if val > 0.4
                else Severity.low
            )
            findings.append(
                PhysicsFinding(
                    fault_mode=fault_mode,
                    evidence=f"{evidence_template} ({val:.3f})",
                    severity=severity,
                )
            )

        return findings

    def _confidence_basis(self, raw: ModelPrediction, decision: FramingDecision) -> str:
        top_features = []
        if raw.shap_values is not None and raw.feature_names:
            abs_shap = np.abs(raw.shap_values)
            top_idx = np.argsort(abs_shap)[::-1][:3]
            top_features = [raw.feature_names[i] for i in top_idx if i < len(raw.feature_names)]

        basis = f"Framing: {decision.framing.value}. "
        basis += f"Pool: {decision.pool_scope}. "
        if top_features:
            basis += f"Top drivers: {', '.join(top_features)}."
        return basis
