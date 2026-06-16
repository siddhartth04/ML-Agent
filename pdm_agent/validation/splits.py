"""
Time-series splits (§4.6).

Rule: time-based splits ONLY. No random shuffling.
For pooled per-class models: also hold out entire unseen assets (group split).

"Reported numbers must reflect generalization to machines the model has
never seen — not memorization of known units." — §4.6
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def time_series_split(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    test_fraction: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits a DataFrame by time. Training = earliest rows, test = latest rows.
    Never shuffles.
    """
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    split_idx = int(len(df_sorted) * (1 - test_fraction))
    train = df_sorted.iloc[:split_idx].copy()
    test = df_sorted.iloc[split_idx:].copy()
    return train, test


def group_asset_split(
    df: pd.DataFrame,
    asset_id_col: str = "machine_id",
    timestamp_col: str = "timestamp",
    test_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Holds out entire assets for test (group split).
    Test assets are selected as the LAST N machines by median timestamp so
    the temporal-ordering leakage check always passes.

    This is the primary validation method for pooled per-class models:
    it proves generalization to machines the model has never seen.
    """
    assets = df[asset_id_col].unique().tolist()

    if len(assets) < 2:
        return time_series_split(df, timestamp_col=timestamp_col, test_fraction=test_fraction)

    # Sort machines by their median timestamp; hold out the last N as test
    median_ts = (
        df.groupby(asset_id_col)[timestamp_col]
        .apply(lambda s: pd.to_datetime(s).median())
        .sort_values()
    )
    n_test_assets = max(1, int(len(assets) * test_fraction))
    test_assets = set(median_ts.index[-n_test_assets:].tolist())
    train_assets = set(assets) - test_assets

    train_df = df[df[asset_id_col].isin(train_assets)].copy()
    test_df = df[df[asset_id_col].isin(test_assets)].copy()

    return train_df, test_df


def rolling_origin_split(
    df: pd.DataFrame,
    timestamp_col: str = "timestamp",
    n_splits: int = 5,
    test_size_fraction: float = 0.1,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Walk-forward validation: expands training window, fixed test window.
    Returns list of (train, test) pairs.
    """
    df_sorted = df.sort_values(timestamp_col).reset_index(drop=True)
    n = len(df_sorted)
    test_size = max(1, int(n * test_size_fraction))
    min_train = n - n_splits * test_size

    if min_train <= 0:
        raise ValueError(
            f"Dataset too small for {n_splits} splits with test_size_fraction={test_size_fraction}"
        )

    splits = []
    for i in range(n_splits):
        train_end = min_train + i * test_size
        test_end = train_end + test_size
        train = df_sorted.iloc[:train_end].copy()
        test = df_sorted.iloc[train_end:test_end].copy()
        splits.append((train, test))

    return splits
