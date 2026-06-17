"""
Shared feature pipeline (§4.4) — single code path for training and inference.

Sub-layers executed in order:
  1. Role-based templates  (statistical features per canonical role)
  2. Physics features      (bearing fault frequencies, running-speed harmonics)
  3. Data quality metadata (missingness, staleness — fed into prediction.data_quality)

Point-in-time correctness: every call receives a window of records that must
already be filtered to only contain data available at the target timestamp.
The pipeline itself applies no temporal filtering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from pdm_agent.config.settings import get_settings
from pdm_agent.ingestion.base import CanonicalRecord
from pdm_agent.ontology.schema import PhysicsParams

from .role_templates import compute_role_features
from .physics.rotating_equipment import RotatingEquipmentPhysics


@dataclass
class FeatureFrame:
    """
    Output of the feature pipeline for one machine at one timestamp.
    feature_vector is the flat dict passed to the model.
    Missing roles → their feature keys simply absent (never zero-filled).
    """
    machine_id: str
    as_of: datetime
    feature_vector: Dict[str, float] = field(default_factory=dict)
    feature_names: List[str] = field(default_factory=list)
    # data quality for the window
    window_coverage: float = 1.0       # fraction of expected intervals with data
    gaps_detected: bool = False
    stale: bool = False
    gap_interpretation: Optional[str] = None
    # which physics features were computed (empty if physics unavailable)
    physics_features_computed: List[str] = field(default_factory=list)
    # live RPM used for physics features
    rpm_used: Optional[float] = None


class FeaturePipeline:
    """
    Stateless pipeline. Instantiate once per asset (physics params are per-asset).
    Call compute() with a window of CanonicalRecord + the role map for that asset.

    IMPORTANT: same instance is used for training and inference — constraint §4.4.
    """

    def __init__(
        self,
        role_map: Dict[str, str],                 # sensor_tag → canonical_role
        physics_params: Optional[PhysicsParams] = None,
        physics_enabled: bool = False,
        rolling_windows: Optional[List[int]] = None,
        staleness_threshold_s: float = 300.0,     # >5 min since last reading → stale
        sideband_count: int = 3,
        nfft: int = 4096,
    ) -> None:
        self._role_map = role_map
        self._physics_params = physics_params
        self._physics_enabled = physics_enabled and physics_params is not None
        settings = get_settings()
        self._windows = rolling_windows or settings.rolling_windows
        self._stale_threshold = staleness_threshold_s
        self._physics = (
            RotatingEquipmentPhysics(
                physics_params=physics_params,
                sideband_count=sideband_count,
                nfft=nfft,
            )
            if self._physics_enabled
            else None
        )

    def compute(
        self,
        records: List[CanonicalRecord],
        as_of: datetime,
    ) -> FeatureFrame:
        """
        Compute features from a window of records ending at `as_of`.
        Records must already be point-in-time filtered by the caller.
        """
        frame = FeatureFrame(machine_id="unknown", as_of=as_of)
        if not records:
            frame.window_coverage = 0.0
            return frame

        frame.machine_id = records[0].machine_id

        # Group by role
        df = pd.DataFrame(
            [(r.timestamp, r.sensor_tag, r.value) for r in records],
            columns=["timestamp", "sensor_tag", "value"],
        )
        df.sort_values("timestamp", inplace=True)

        role_series: Dict[str, pd.Series] = {}
        for tag, role in self._role_map.items():
            tag_df = df[df["sensor_tag"] == tag]
            if not tag_df.empty:
                if role not in role_series:
                    role_series[role] = tag_df.set_index("timestamp")["value"]
                else:
                    role_series[role] = pd.concat(
                        [role_series[role], tag_df.set_index("timestamp")["value"]]
                    ).sort_index()

        # 1. Role-based statistical features
        feature_vector: Dict[str, float] = {}
        for role, series in role_series.items():
            feats = compute_role_features(role, series, self._windows)
            for k, v in feats.items():
                feature_vector[f"{role}__{k}"] = v

        # 2. Physics features
        physics_feature_names: List[str] = []
        rpm_used: Optional[float] = None
        if self._physics is not None and self._physics_params is not None:
            # Try to get live RPM from speed sensor
            live_rpm: Optional[float] = None
            if "speed" in role_series:
                speed_vals = role_series["speed"].dropna()
                if not speed_vals.empty:
                    live_rpm = float(speed_vals.iloc[-1])

            # Check if we have a raw high-frequency vibration signal (waveform)
            vib_role = role_series.get("vibration")
            if vib_role is not None and len(vib_role) >= 64:
                # Estimate sampling_hz from index
                ts_idx = pd.to_datetime(vib_role.index)
                if len(ts_idx) > 1:
                    median_interval_s = float(
                        np.median(np.diff(ts_idx.astype(np.int64))) / 1e9
                    )
                    sampling_hz = 1.0 / median_interval_s if median_interval_s > 0 else 1.0
                    signal = vib_role.values.astype(float)
                    phys_feats = self._physics.compute(signal, sampling_hz, rpm=live_rpm)
                    for k, v in phys_feats.items():
                        feature_vector[f"physics__{k}"] = v
                        physics_feature_names.append(f"physics__{k}")
                    rpm_used = live_rpm or self._physics_params.nominal_rpm

        # 3. Data quality — use UNIQUE timestamps (the sampling cadence),
        # since multiple sensors share each timestamp and would otherwise
        # produce zero-length intervals.
        all_ts = df["timestamp"].drop_duplicates().sort_values().tolist()
        n = len(all_ts)
        gaps = 0
        if n > 1:
            intervals = [
                (all_ts[i + 1] - all_ts[i]).total_seconds() for i in range(n - 1)
            ]
            # Only consider positive intervals for the cadence estimate
            positive = [iv for iv in intervals if iv > 0]
            median_interval = float(np.median(positive)) if positive else 0.0
            if median_interval > 0:
                gaps = sum(1 for iv in intervals if iv > 2 * median_interval)
                expected = max(int((as_of - all_ts[0]).total_seconds() / median_interval), 1)
                frame.window_coverage = min(n / expected, 1.0)
            else:
                frame.window_coverage = 1.0
        else:
            frame.window_coverage = 1.0 if n == 1 else 0.0

        frame.gaps_detected = gaps > 0
        last_ts = all_ts[-1] if all_ts else None
        frame.stale = (
            last_ts is not None
            and (as_of - last_ts).total_seconds() > self._stale_threshold
        )
        frame.gap_interpretation = "sensor_dropout" if gaps > 0 else None

        frame.feature_vector = feature_vector
        frame.feature_names = list(feature_vector.keys())
        frame.physics_features_computed = physics_feature_names
        frame.rpm_used = rpm_used

        return frame
