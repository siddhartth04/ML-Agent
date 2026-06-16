"""
Role-based feature templates (§4.4.1).

Features are defined PER ROLE, not per raw tag.
Any machine missing a role has those features explicitly absent, never zero-filled.
Same code used in training (batch) and inference (latest window).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _safe_rolling(series: pd.Series, window: int, func: str) -> pd.Series:
    """Rolling stat with min_periods=1 to handle short windows gracefully."""
    roller = series.rolling(window=window, min_periods=1)
    return getattr(roller, func)()


def vibration_features(values: pd.Series, windows: List[int]) -> Dict[str, float]:
    """Features for the 'vibration' role — works on pre-aggregated envelope RMS."""
    arr = values.dropna().values
    if len(arr) == 0:
        return {}
    feats: Dict[str, float] = {}

    feats["vibration_rms"] = float(np.sqrt(np.mean(arr ** 2)))
    feats["vibration_peak"] = float(np.max(np.abs(arr)))
    feats["vibration_kurtosis"] = float(
        np.mean(((arr - arr.mean()) / (arr.std() + 1e-10)) ** 4)
    )
    feats["vibration_crest_factor"] = feats["vibration_peak"] / (feats["vibration_rms"] + 1e-10)

    for w in windows:
        w_vals = arr[-w:] if len(arr) >= w else arr
        feats[f"vibration_rolling_rms_{w}"] = float(np.sqrt(np.mean(w_vals ** 2)))
        feats[f"vibration_rolling_mean_{w}"] = float(np.mean(w_vals))
        feats[f"vibration_rolling_std_{w}"] = float(np.std(w_vals))

    # Trend: slope of last window vs first
    if len(arr) >= 2:
        half = max(len(arr) // 2, 1)
        feats["vibration_trend"] = float(np.mean(arr[-half:]) - np.mean(arr[:half]))

    return feats


def temperature_features(values: pd.Series, windows: List[int]) -> Dict[str, float]:
    arr = values.dropna().values
    if len(arr) == 0:
        return {}
    feats: Dict[str, float] = {}

    feats["temperature_mean"] = float(np.mean(arr))
    feats["temperature_max"] = float(np.max(arr))
    feats["temperature_std"] = float(np.std(arr))

    for w in windows:
        w_vals = arr[-w:] if len(arr) >= w else arr
        feats[f"temperature_rolling_mean_{w}"] = float(np.mean(w_vals))
        feats[f"temperature_rolling_slope_{w}"] = (
            float(np.polyfit(range(len(w_vals)), w_vals, 1)[0]) if len(w_vals) > 1 else 0.0
        )

    # Delta vs baseline (first 10% of window)
    baseline_n = max(len(arr) // 10, 1)
    feats["temperature_delta_vs_baseline"] = float(
        np.mean(arr[-baseline_n:]) - np.mean(arr[:baseline_n])
    )
    return feats


def pressure_features(values: pd.Series, windows: List[int]) -> Dict[str, float]:
    arr = values.dropna().values
    if len(arr) == 0:
        return {}
    feats: Dict[str, float] = {}
    feats["pressure_mean"] = float(np.mean(arr))
    feats["pressure_std"] = float(np.std(arr))
    feats["pressure_min"] = float(np.min(arr))
    feats["pressure_max"] = float(np.max(arr))
    for w in windows:
        w_vals = arr[-w:] if len(arr) >= w else arr
        feats[f"pressure_rolling_mean_{w}"] = float(np.mean(w_vals))
    return feats


def current_features(values: pd.Series, windows: List[int]) -> Dict[str, float]:
    arr = values.dropna().values
    if len(arr) == 0:
        return {}
    feats: Dict[str, float] = {}
    feats["current_rms"] = float(np.sqrt(np.mean(arr ** 2)))
    feats["current_mean"] = float(np.mean(arr))
    feats["current_std"] = float(np.std(arr))
    feats["current_thd"] = float(np.std(arr) / (np.mean(arr) + 1e-10))  # approx THD
    for w in windows:
        w_vals = arr[-w:] if len(arr) >= w else arr
        feats[f"current_rolling_mean_{w}"] = float(np.mean(w_vals))
        feats[f"current_rolling_std_{w}"] = float(np.std(w_vals))
    return feats


def speed_features(values: pd.Series, windows: List[int]) -> Dict[str, float]:
    arr = values.dropna().values
    if len(arr) == 0:
        return {}
    feats: Dict[str, float] = {}
    feats["speed_mean"] = float(np.mean(arr))
    feats["speed_std"] = float(np.std(arr))
    feats["speed_min"] = float(np.min(arr))
    feats["speed_max"] = float(np.max(arr))
    return feats


def flow_features(values: pd.Series, windows: List[int]) -> Dict[str, float]:
    arr = values.dropna().values
    if len(arr) == 0:
        return {}
    return {
        "flow_mean": float(np.mean(arr)),
        "flow_std": float(np.std(arr)),
        "flow_min": float(np.min(arr)),
        "flow_max": float(np.max(arr)),
    }


# Dispatch table — maps canonical role → feature extractor
ROLE_FEATURE_FUNCTIONS = {
    "vibration": vibration_features,
    "temperature": temperature_features,
    "pressure": pressure_features,
    "current": current_features,
    "speed": speed_features,
    "flow": flow_features,
    "oil_temp": temperature_features,   # same shape as temperature
}


def compute_role_features(
    role: str,
    values: pd.Series,
    windows: List[int],
) -> Dict[str, float]:
    """
    Dispatch to the appropriate extractor.
    Returns {} for unknown roles — these are carried through but not modeled.
    """
    fn = ROLE_FEATURE_FUNCTIONS.get(role)
    if fn is None:
        return {}
    return fn(values, windows)
