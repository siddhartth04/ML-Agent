"""
Semantic mapping (§4.2) — LLM-assisted via LiteLLM.

Two jobs in one onboarding pass:
  1. tag → canonical role  (e.g. "VIB_X_BEARING" → "vibration")
  2. asset → equipment class from ontology (e.g. "EM-101 Centrifugal Pump" → "rotating_equipment")

A human must confirm both mappings (checkpoint §4.10) before any downstream work proceeds.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import litellm

from pdm_agent.config.settings import get_settings
from pdm_agent.ontology.registry import get_registry
from pdm_agent.profiling.profiler import SensorProfile

log = logging.getLogger(__name__)

# Canonical role vocabulary (controlled set; extend only when a new role is genuinely needed)
CANONICAL_ROLES: List[str] = [
    "vibration",
    "temperature",
    "pressure",
    "current",
    "speed",
    "flow",
    "acoustic",
    "oil_temp",
    "dissolved_gas",
    "voltage",
    "torque",
    "load",
    "humidity",
    "unknown",
]


@dataclass
class TagMapping:
    sensor_tag: str
    canonical_role: str
    confidence: float = 1.0
    rationale: str = ""
    confirmed_by_human: bool = False

    @property
    def is_mapped(self) -> bool:
        return self.canonical_role != "unknown"


@dataclass
class AssetClassMapping:
    machine_id: str
    equipment_class: str
    sub_class: Optional[str]
    confidence: float
    rationale: str
    confirmed_by_human: bool = False
    physics_params_needed: List[str] = field(default_factory=list)
    # list of parameter names the user needs to supply (e.g. ["bearing.n_balls"])


class SemanticMapper:
    """
    Uses LiteLLM for fuzzy matching. Falls back to rule-based heuristics
    when LLM is unavailable so the system degrades gracefully.
    """

    _ROLE_KEYWORDS: Dict[str, List[str]] = {
        "vibration": ["vib", "accel", "acc", "rms", "peak", "g_rms"],
        "temperature": ["temp", "tmp", "therm", "heat", "deg_c", "deg_f", "celsius"],
        "pressure": ["press", "psi", "bar", "kpa", "mpa"],
        "current": ["curr", "amps", "amp", "ia", "ib", "ic", "phase"],
        "speed": ["rpm", "speed", "rot", "freq", "hz", "rev"],
        "flow": ["flow", "flux", "vol", "l_min", "m3h"],
        "acoustic": ["sound", "noise", "acoustic", "ae", "emission"],
        "oil_temp": ["oil", "lube", "lubric"],
        "voltage": ["volt", "vac", "vdc", "kv"],
        "torque": ["torque", "tq", "nm"],
        "load": ["load", "power", "kw", "mw", "watt"],
    }

    def __init__(self) -> None:
        self._settings = get_settings()
        self._registry = get_registry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def map_tags(
        self,
        sensor_profiles: Dict[str, SensorProfile],
        use_llm: bool = True,
    ) -> Dict[str, TagMapping]:
        """
        Returns one TagMapping per sensor_tag.
        Tries rule-based first; uses LLM for uncertain cases.
        """
        results: Dict[str, TagMapping] = {}
        uncertain: List[str] = []

        for tag, profile in sensor_profiles.items():
            role = self._rule_based_role(tag, profile)
            if role:
                results[tag] = TagMapping(
                    sensor_tag=tag, canonical_role=role, confidence=0.9,
                    rationale="Rule-based keyword match"
                )
            else:
                uncertain.append(tag)

        if uncertain and use_llm:
            llm_results = self._llm_map_tags(
                uncertain, {t: sensor_profiles[t] for t in uncertain}
            )
            results.update(llm_results)

        # Remaining unmapped → unknown
        for tag in uncertain:
            if tag not in results:
                results[tag] = TagMapping(
                    sensor_tag=tag, canonical_role="unknown", confidence=0.0,
                    rationale="Could not determine role — flagged for human review"
                )

        return results

    def map_asset_class(
        self,
        machine_id: str,
        display_name: str,
        tag_mappings: Dict[str, TagMapping],
        use_llm: bool = True,
    ) -> AssetClassMapping:
        """
        Maps one asset to an equipment class from the ontology.
        LLM-assisted; result must be human-confirmed (checkpoint).
        """
        roles_present = list({m.canonical_role for m in tag_mappings.values() if m.is_mapped})

        # Quick rule: if vibration + speed/current present → likely rotating_equipment
        if "vibration" in roles_present:
            rule_class = self._registry.best_match("rotating_equipment")
            if rule_class:
                return AssetClassMapping(
                    machine_id=machine_id,
                    equipment_class=rule_class,
                    sub_class=self._infer_sub_class(display_name),
                    confidence=0.75,
                    rationale="Vibration sensor present → rotating equipment heuristic",
                    physics_params_needed=self._missing_physics_params(rule_class, tag_mappings),
                )

        if use_llm:
            return self._llm_map_asset(machine_id, display_name, roles_present, tag_mappings)

        return AssetClassMapping(
            machine_id=machine_id,
            equipment_class="unknown",
            sub_class=None,
            confidence=0.0,
            rationale="Could not determine equipment class — flagged for human review",
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _rule_based_role(self, tag: str, profile: SensorProfile) -> Optional[str]:
        tag_lower = tag.lower()
        for role, keywords in self._ROLE_KEYWORDS.items():
            if any(kw in tag_lower for kw in keywords):
                return role
        if profile.unit:
            unit_lower = profile.unit.lower()
            unit_map = {
                "rpm": "speed", "hz": "speed",
                "°c": "temperature", "°f": "temperature", "c": "temperature",
                "bar": "pressure", "psi": "pressure", "kpa": "pressure",
                "a": "current", "amp": "current",
                "g": "vibration", "m/s2": "vibration",
            }
            for unit_kw, role in unit_map.items():
                if unit_kw in unit_lower:
                    return role
        return None

    def _infer_sub_class(self, name: str) -> Optional[str]:
        name_lower = name.lower()
        for sub in ["pump", "motor", "fan", "compressor", "gearbox", "conveyor"]:
            if sub in name_lower:
                return sub
        return None

    def _missing_physics_params(
        self, eq_class: str, tag_mappings: Dict[str, TagMapping]
    ) -> List[str]:
        """Returns list of physics parameters we'll need to prompt the user for."""
        eq = self._registry.get(eq_class)
        if not eq or not eq.physics_features_enabled:
            return []
        needed = []
        has_speed = any(m.canonical_role == "speed" for m in tag_mappings.values())
        if not has_speed:
            needed.append("nominal_rpm (no speed sensor found)")
        needed.extend([
            "bearing.n_balls",
            "bearing.ball_diameter",
            "bearing.pitch_diameter",
            "bearing.contact_angle_deg",
        ])
        return needed

    def _llm_map_tags(
        self, tags: List[str], profiles: Dict[str, SensorProfile]
    ) -> Dict[str, TagMapping]:
        roles_list = ", ".join(CANONICAL_ROLES)
        sensor_descriptions = []
        for tag, p in profiles.items():
            sensor_descriptions.append(
                f"- tag={tag!r}, unit={p.unit!r}, mean={p.mean_value:.2f}, "
                f"std={p.std_value:.2f}, sampling_hz={p.median_hz}"
            )

        prompt = f"""You are mapping industrial sensor tags to canonical roles.

Canonical roles (use exactly one): {roles_list}

Sensors to classify:
{chr(10).join(sensor_descriptions)}

Return a JSON array, one object per sensor in the same order:
[{{"tag": "...", "role": "...", "confidence": 0.0-1.0, "rationale": "..."}}]
Return ONLY the JSON array, no other text."""

        try:
            kwargs: dict = dict(
                model=self._settings.litellm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._settings.litellm_temperature,
                response_format={"type": "json_object"},
            )
            if self._settings.litellm_api_key:
                kwargs["api_key"] = self._settings.litellm_api_key
            if self._settings.litellm_api_base:
                kwargs["api_base"] = self._settings.litellm_api_base
            response = litellm.completion(**kwargs)
            content = response.choices[0].message.content or "[]"
            # unwrap if wrapped in an object
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                parsed = next(iter(parsed.values()))
            results: Dict[str, TagMapping] = {}
            for item in parsed:
                results[item["tag"]] = TagMapping(
                    sensor_tag=item["tag"],
                    canonical_role=item.get("role", "unknown"),
                    confidence=float(item.get("confidence", 0.5)),
                    rationale=item.get("rationale", "LLM mapping"),
                )
            return results
        except Exception as exc:
            log.warning("LLM tag mapping failed (%s); all uncertain tags → unknown", exc)
            return {}

    def _llm_map_asset(
        self,
        machine_id: str,
        display_name: str,
        roles_present: List[str],
        tag_mappings: Dict[str, TagMapping],
    ) -> AssetClassMapping:
        known_classes = self._registry.list_classes()
        prompt = f"""You are classifying an industrial asset into an equipment class.

Known equipment classes: {', '.join(known_classes)}

Asset:
  id: {machine_id}
  name: {display_name}
  sensor roles present: {', '.join(roles_present)}

Return JSON:
{{"equipment_class": "...", "sub_class": "...", "confidence": 0.0-1.0, "rationale": "..."}}
Return ONLY the JSON object, no other text."""

        try:
            kwargs: dict = dict(
                model=self._settings.litellm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._settings.litellm_temperature,
                response_format={"type": "json_object"},
            )
            if self._settings.litellm_api_key:
                kwargs["api_key"] = self._settings.litellm_api_key
            if self._settings.litellm_api_base:
                kwargs["api_base"] = self._settings.litellm_api_base
            response = litellm.completion(**kwargs)
            obj = json.loads(response.choices[0].message.content or "{}")
            eq_class = obj.get("equipment_class", "unknown")
            return AssetClassMapping(
                machine_id=machine_id,
                equipment_class=eq_class,
                sub_class=obj.get("sub_class"),
                confidence=float(obj.get("confidence", 0.5)),
                rationale=obj.get("rationale", "LLM mapping"),
                physics_params_needed=self._missing_physics_params(eq_class, tag_mappings),
            )
        except Exception as exc:
            log.warning("LLM asset class mapping failed (%s)", exc)
            return AssetClassMapping(
                machine_id=machine_id,
                equipment_class="unknown",
                sub_class=None,
                confidence=0.0,
                rationale=f"LLM call failed: {exc}",
            )
