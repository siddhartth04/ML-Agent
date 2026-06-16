"""
Data profiling (§4.2) — no LLM needed.

Per sensor: sampling rate, value ranges, missingness pattern,
waveform vs. pre-aggregated, timestamp regularity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from pdm_agent.ingestion.base import CanonicalRecord


@dataclass
class SensorProfile:
    sensor_tag: str
    machine_id: str
    sample_count: int
    first_seen: datetime
    last_seen: datetime
    min_value: float
    max_value: float
    mean_value: float
    std_value: float
    # sampling rate (Hz) — None if irregular / undetectable
    median_hz: Optional[float]
    missingness_fraction: float       # fraction of expected intervals missing
    is_regular: bool                  # True when jitter < 5% of median interval
    is_waveform: bool                 # True if high-frequency (>1 Hz)
    is_pre_aggregated: bool           # True if low-frequency (≤1/60 Hz)
    gap_count: int                    # number of detected gaps > 2× median interval
    unit: Optional[str] = None


@dataclass
class DatasetProfile:
    machine_id: str
    sensor_profiles: Dict[str, SensorProfile] = field(default_factory=dict)
    label_availability: bool = False
    failure_event_count: int = 0
    run_to_failure_cycles: int = 0
    span_start: Optional[datetime] = None
    span_end: Optional[datetime] = None

    @property
    def sensor_tags(self) -> List[str]:
        return list(self.sensor_profiles.keys())

    @property
    def span_days(self) -> Optional[float]:
        if self.span_start and self.span_end:
            return (self.span_end - self.span_start).total_seconds() / 86400
        return None


class DataProfiler:
    """
    Stateless profiler. Call profile() with all records for one machine.
    """

    # A sensor sampled faster than this is treated as a waveform signal
    WAVEFORM_THRESHOLD_HZ: float = 1.0
    # Slower than this is treated as pre-aggregated trend
    TREND_THRESHOLD_HZ: float = 1 / 60.0
    # Gap threshold: intervals > this multiple of median are gaps
    GAP_MULTIPLIER: float = 2.0
    # Jitter threshold for regularity: fraction of median interval
    JITTER_FRACTION: float = 0.05
    # Column names that indicate failure events
    FAILURE_TAGS: frozenset = frozenset(
        {"failure", "fault", "alarm", "breakdown", "downtime", "maintenance"}
    )

    def profile(self, records: List[CanonicalRecord]) -> DatasetProfile:
        if not records:
            return DatasetProfile(machine_id="unknown")

        machine_id = records[0].machine_id
        by_tag: Dict[str, List[CanonicalRecord]] = defaultdict(list)
        for r in records:
            by_tag[r.sensor_tag].append(r)

        sensor_profiles: Dict[str, SensorProfile] = {}
        failure_events = 0
        rtf_cycles = 0

        for tag, tag_records in by_tag.items():
            sp = self._profile_sensor(tag, machine_id, tag_records)
            sensor_profiles[tag] = sp

            # Heuristic: detect failure/maintenance records
            if any(kw in tag.lower() for kw in self.FAILURE_TAGS):
                positives = sum(1 for r in tag_records if r.value != 0)
                failure_events += positives

        # Detect run-to-failure cycles: alternating failure→no-failure sequences
        if failure_events > 0:
            # Simple heuristic: count sign-change pairs in failure tags
            for tag in by_tag:
                if any(kw in tag.lower() for kw in self.FAILURE_TAGS):
                    vals = [r.value for r in sorted(by_tag[tag], key=lambda r: r.timestamp)]
                    transitions = sum(
                        1 for i in range(1, len(vals))
                        if (vals[i - 1] == 0) and (vals[i] != 0)
                    )
                    rtf_cycles = max(rtf_cycles, transitions)

        all_ts = [r.timestamp for r in records]
        return DatasetProfile(
            machine_id=machine_id,
            sensor_profiles=sensor_profiles,
            label_availability=failure_events > 0,
            failure_event_count=failure_events,
            run_to_failure_cycles=rtf_cycles,
            span_start=min(all_ts),
            span_end=max(all_ts),
        )

    def _profile_sensor(
        self, tag: str, machine_id: str, records: List[CanonicalRecord]
    ) -> SensorProfile:
        sorted_recs = sorted(records, key=lambda r: r.timestamp)
        timestamps = [r.timestamp for r in sorted_recs]
        values = [r.value for r in sorted_recs]
        units = [r.unit for r in sorted_recs if r.unit]

        vals_arr = np.array(values)

        # Sampling rate estimation
        if len(timestamps) > 1:
            intervals_s = [
                (timestamps[i + 1] - timestamps[i]).total_seconds()
                for i in range(len(timestamps) - 1)
            ]
            median_interval = float(np.median(intervals_s))
            median_hz = 1.0 / median_interval if median_interval > 0 else None
            jitter = float(np.std(intervals_s))
            is_regular = (
                jitter < self.JITTER_FRACTION * median_interval if median_interval > 0 else False
            )
            gap_count = sum(1 for iv in intervals_s if iv > self.GAP_MULTIPLIER * median_interval)

            # Missingness: fraction of expected intervals that are actually gaps
            expected_intervals = max(len(intervals_s), 1)
            missingness = gap_count / expected_intervals
        else:
            median_hz = None
            is_regular = False
            gap_count = 0
            missingness = 0.0

        is_waveform = (median_hz or 0) > self.WAVEFORM_THRESHOLD_HZ
        is_pre_aggregated = (median_hz or 0) < self.TREND_THRESHOLD_HZ if median_hz else False

        return SensorProfile(
            sensor_tag=tag,
            machine_id=machine_id,
            sample_count=len(records),
            first_seen=timestamps[0],
            last_seen=timestamps[-1],
            min_value=float(vals_arr.min()),
            max_value=float(vals_arr.max()),
            mean_value=float(vals_arr.mean()),
            std_value=float(vals_arr.std()),
            median_hz=median_hz,
            missingness_fraction=missingness,
            is_regular=is_regular,
            is_waveform=is_waveform,
            is_pre_aggregated=is_pre_aggregated,
            gap_count=gap_count,
            unit=units[0] if units else None,
        )
