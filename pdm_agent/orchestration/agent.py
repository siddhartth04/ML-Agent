"""
PdM Agent — main orchestration layer (§4.9).

Responsibilities:
  - Manages per-machine pipelines
  - Routes tag→role (LLM) and asset→class (LLM)
  - Runs inference on demand ("the click")
  - Narrates framing decisions
  - Converts model output + physics findings + RAG context into a human-readable
    maintenance recommendation
  - Routes to human checkpoints at defined gates
  - Emits recommended actions to the Kinesis decision/execution layer [v2]

LLM calls go through LiteLLM — provider/model/keys in config, never hardcoded.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

import litellm

from pdm_agent.config.settings import get_settings
from pdm_agent.contracts.prediction import PredictionObject
from pdm_agent.features.pipeline import FeaturePipeline
from pdm_agent.inference.engine import InferenceEngine
from pdm_agent.labels.graduation_loop import LabelGraduationLoop
from pdm_agent.models.registry import ModelRegistry, get_model_registry
from pdm_agent.ontology.registry import ClassRegistry, get_registry
from pdm_agent.ontology.schema import Asset, PhysicsParams
from pdm_agent.profiling.profiler import DataProfiler
from pdm_agent.profiling.semantic_mapper import AssetClassMapping, SemanticMapper, TagMapping
from pdm_agent.routing.framing_router import FramingDecision, FramingRouter

from .checkpoints import CheckpointResult, CheckpointType, HumanCheckpoint
from .rag import RAGEnricher

log = logging.getLogger(__name__)


class PdMAgent:
    """
    Top-level agent. One instance per deployment.
    Each asset gets its own FeaturePipeline; the InferenceEngine is shared.
    """

    def __init__(
        self,
        model_registry: Optional[ModelRegistry] = None,
        class_registry: Optional[ClassRegistry] = None,
        interactive_checkpoints: bool = True,
        auto_approve_checkpoints: bool = False,
    ) -> None:
        self._settings = get_settings()
        self._model_registry = model_registry or get_model_registry()
        self._class_registry = class_registry or get_registry()
        self._profiler = DataProfiler()
        self._mapper = SemanticMapper()
        self._router = FramingRouter()
        self._inference = InferenceEngine(
            model_registry=self._model_registry,
            abstain_threshold=self._settings.abstain_confidence_threshold,
        )
        self._checkpoint = HumanCheckpoint(interactive=interactive_checkpoints)
        self._auto_approve = auto_approve_checkpoints
        self._graduation_loop = LabelGraduationLoop()
        self._rag = RAGEnricher(
            neo4j_uri=self._settings.neo4j_uri,
            neo4j_user=self._settings.neo4j_user,
            neo4j_password=os.environ.get("NEO4J_PASSWORD", ""),
            qdrant_url=self._settings.qdrant_url,
            top_k=self._settings.rag_top_k,
        )
        # Per-asset state
        self._assets: Dict[str, Asset] = {}
        self._tag_maps: Dict[str, Dict[str, TagMapping]] = {}
        self._pipelines: Dict[str, FeaturePipeline] = {}
        self._framing_decisions: Dict[str, FramingDecision] = {}

    # ------------------------------------------------------------------
    # Onboarding flow (run once per new asset)
    # ------------------------------------------------------------------

    def onboard_asset(
        self,
        machine_id: str,
        display_name: str,
        records: list,
        customer_id: str = "default",
        physics_params: Optional[PhysicsParams] = None,
        skip_llm: bool = False,
    ) -> Asset:
        """
        Full onboarding pipeline for one asset:
          1. Profile all sensor data
          2. Map tags → roles (LLM + human checkpoint)
          3. Map asset → equipment class (LLM + human checkpoint)
          4. Determine framing (human checkpoint)
          5. Build and store FeaturePipeline
        """
        log.info("Onboarding asset: %s (%s)", machine_id, display_name)

        # 1. Profile
        dataset_profile = self._profiler.profile(records)

        # 2. Tag → role mapping + checkpoint (a)
        tag_maps = self._mapper.map_tags(
            dataset_profile.sensor_profiles, use_llm=not skip_llm
        )
        ckpt_a = self._checkpoint.request(
            CheckpointType.tag_role_mapping,
            payload={
                "machine_id": machine_id,
                "mappings": {
                    tag: {"role": m.canonical_role, "confidence": m.confidence,
                          "rationale": m.rationale}
                    for tag, m in tag_maps.items()
                },
            },
            auto_approve=self._auto_approve,
        )
        if not ckpt_a.approved:
            raise RuntimeError(f"Onboarding rejected at tag→role checkpoint for {machine_id}")
        # Apply overrides from operator
        for tag, override_role in ckpt_a.overrides.items():
            if tag in tag_maps:
                tag_maps[tag].canonical_role = override_role

        # 3. Asset → class mapping + checkpoint (a2)
        class_mapping: AssetClassMapping = self._mapper.map_asset_class(
            machine_id=machine_id,
            display_name=display_name,
            tag_mappings=tag_maps,
            use_llm=not skip_llm,
        )
        ckpt_a2 = self._checkpoint.request(
            CheckpointType.asset_class_mapping,
            payload={
                "machine_id": machine_id,
                "equipment_class": class_mapping.equipment_class,
                "sub_class": class_mapping.sub_class,
                "confidence": class_mapping.confidence,
                "rationale": class_mapping.rationale,
                "physics_params_needed": class_mapping.physics_params_needed,
            },
            auto_approve=self._auto_approve,
        )
        if not ckpt_a2.approved:
            raise RuntimeError(f"Onboarding rejected at asset→class checkpoint for {machine_id}")
        eq_class = ckpt_a2.overrides.get("equipment_class", class_mapping.equipment_class)

        # 4. Framing decision + checkpoint (b)
        label_summary = self._graduation_loop.get_label_summary(machine_id)
        eq = self._class_registry.get(eq_class)
        physics_enabled = eq.physics_features_enabled if eq else False

        framing_decision = self._router.decide(
            labels=label_summary,
            equipment_class=eq_class,
            physics_enabled=physics_enabled,
        )
        ckpt_b = self._checkpoint.request(
            CheckpointType.problem_framing,
            payload={
                "machine_id": machine_id,
                "recommended_framing": framing_decision.framing.value,
                "rationale": framing_decision.rationale,
                "physics_applicable": framing_decision.physics_applicable,
                "next_level_requirement": framing_decision.next_level_requirement,
            },
            auto_approve=self._auto_approve,
        )
        if not ckpt_b.approved:
            raise RuntimeError(f"Onboarding rejected at framing checkpoint for {machine_id}")

        # 5. Build asset + pipeline
        asset = Asset(
            asset_id=machine_id,
            customer_id=customer_id,
            display_name=display_name,
            equipment_class=eq_class,
            sub_class=class_mapping.sub_class,
            physics_params=physics_params or PhysicsParams(),
            class_mapping_confidence=class_mapping.confidence,
            class_mapping_rationale=class_mapping.rationale,
        )
        role_map = {tag: m.canonical_role for tag, m in tag_maps.items()}
        pipeline = FeaturePipeline(
            role_map=role_map,
            physics_params=asset.physics_params,
            physics_enabled=physics_enabled,
            rolling_windows=self._settings.rolling_windows,
        )

        self._assets[machine_id] = asset
        self._tag_maps[machine_id] = tag_maps
        self._pipelines[machine_id] = pipeline
        self._framing_decisions[machine_id] = framing_decision

        log.info(
            "Asset %s onboarded: class=%s framing=%s",
            machine_id, eq_class, framing_decision.framing.value,
        )
        return asset

    # ------------------------------------------------------------------
    # Inference — "the click"
    # ------------------------------------------------------------------

    def predict(
        self,
        machine_id: str,
        records: list,
        as_of: Optional[datetime] = None,
    ) -> PredictionObject:
        """
        On-demand prediction for one machine.
        Records must be the trailing window already filtered to the asset.
        """
        as_of = as_of or datetime.now(timezone.utc)
        asset = self._assets.get(machine_id)
        if asset is None:
            raise ValueError(f"Asset {machine_id!r} not onboarded. Call onboard_asset() first.")

        pipeline = self._pipelines[machine_id]
        feature_frame = pipeline.compute(records, as_of=as_of)
        framing_decision = self._framing_decisions[machine_id]
        label_summary_dict = self._router.graduation_status(
            self._graduation_loop.get_label_summary(machine_id)
        )

        prediction = self._inference.predict(
            asset=asset,
            feature_frame=feature_frame,
            framing_decision=framing_decision,
            label_summary_for_graduation=label_summary_dict,
        )

        # Enrich with RAG + LLM recommendation
        if not prediction.abstained:
            prediction = self._enrich_recommendation(prediction, feature_frame)

        return prediction

    # ------------------------------------------------------------------
    # LLM recommendation generation
    # ------------------------------------------------------------------

    def _enrich_recommendation(
        self,
        prediction: PredictionObject,
        feature_frame,
    ) -> PredictionObject:
        """
        Calls LiteLLM to convert model output + physics findings + RAG context
        into a human-readable maintenance recommendation.
        """
        asset = self._assets.get(prediction.machine_id)
        fault_modes = [f.fault_mode for f in prediction.physics_findings]

        rag_context = self._rag.fetch_context(
            machine_id=prediction.machine_id,
            equipment_class=prediction.equipment_class,
            fault_modes=fault_modes,
            prediction_value=prediction.prediction.value,
        )

        prompt = self._build_recommendation_prompt(prediction, rag_context)

        try:
            kwargs: dict = dict(
                model=self._settings.litellm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._settings.litellm_temperature,
                max_tokens=512,
            )
            if self._settings.litellm_api_key:
                kwargs["api_key"] = self._settings.litellm_api_key
            if self._settings.litellm_api_base:
                kwargs["api_base"] = self._settings.litellm_api_base
            response = litellm.completion(**kwargs)
            recommendation = response.choices[0].message.content or ""
        except Exception as exc:
            log.warning("LLM recommendation generation failed: %s", exc)
            recommendation = (
                f"[Auto-generated] {prediction.framing.value} score: "
                f"{prediction.prediction.value:.3f}. "
                f"Confidence: {prediction.uncertainty.confidence:.2f}. "
                "Manual review recommended."
            )

        return prediction.model_copy(update={"recommendation": recommendation.strip()})

    def _build_recommendation_prompt(
        self,
        pred: PredictionObject,
        rag: Dict,
    ) -> str:
        physics_summary = ""
        if pred.physics_findings:
            lines = [
                f"  - {f.fault_mode} ({f.severity.value}): {f.evidence}"
                for f in pred.physics_findings
            ]
            physics_summary = "Physics findings:\n" + "\n".join(lines)

        past_failures = rag.get("similar_past_failures", [])
        past_summary = ""
        if past_failures:
            past_summary = f"Similar past events: {len(past_failures)} matching cases. "
            past_summary += f"Most recent: {past_failures[0].get('event_time', 'unknown')}, "
            past_summary += f"mode: {past_failures[0].get('mode', 'unknown')}, "
            past_summary += f"resolved by: {past_failures[0].get('resolution', 'unknown')}."

        maint_history = rag.get("asset_maintenance_history", [])
        maint_summary = ""
        if maint_history:
            maint_summary = f"Last maintenance: {maint_history[0].get('date', 'unknown')}, "
            maint_summary += f"type: {maint_history[0].get('type', 'unknown')}."

        prompt = f"""You are a predictive maintenance expert advising a technician.
Write a concise (2-4 sentence), actionable maintenance recommendation based on the data below.
Reference specific evidence. Do NOT start with "I" or generic phrases like "Based on the analysis."

Asset: {pred.machine_id} ({pred.equipment_class})
Framing: {pred.framing.value}
Prediction: {pred.prediction.type.value} = {pred.prediction.value:.3f}
  Interval: [{pred.prediction.interval.low:.3f}, {pred.prediction.interval.high:.3f}]
  Horizon: {pred.prediction.horizon or 'N/A'}
Confidence: {pred.uncertainty.confidence:.2f}
Data quality: coverage={pred.data_quality.window_coverage:.0%}, stale={pred.data_quality.stale}

{physics_summary}

{past_summary}
{maint_summary}

Recommendation (plain language for a field technician):"""

        return prompt

    # ------------------------------------------------------------------
    # Narrate framing decision (LLM)
    # ------------------------------------------------------------------

    def explain_framing(self, machine_id: str) -> str:
        """Returns a plain-language explanation of why the current framing was chosen."""
        decision = self._framing_decisions.get(machine_id)
        if decision is None:
            return f"Asset {machine_id!r} has not been onboarded."
        return decision.rationale
