"""
Validation harness (§4.6).

Wires splits + leakage checks + metrics into one reusable object.
Used for: benchmark datasets (C-MAPSS, CWRU), real plant data.
The same harness runs offline (replayed stream) and live (DB connection).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .leakage import LeakageChecker, LeakageReport
from .metrics import PdMMetrics, RULMetrics, compute_pdm_metrics
from .splits import group_asset_split, time_series_split

log = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Full result of one validation run."""
    model_id: str
    dataset_name: str
    split_strategy: str                    # "time" | "group_asset"
    leakage_report: LeakageReport
    metrics: Optional[Union[PdMMetrics, RULMetrics]]
    fold_metrics: List[PdMMetrics] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def passed_leakage(self) -> bool:
        return self.leakage_report.passed

    def summary(self) -> str:
        lines = [
            f"=== Validation: {self.dataset_name} | model={self.model_id} "
            f"| split={self.split_strategy} ===",
            str(self.leakage_report),
        ]
        if self.metrics:
            lines.append(self.metrics.summary())
        for note in self.notes:
            lines.append(f"NOTE: {note}")
        return "\n".join(lines)


class ValidationHarness:
    """
    Orchestrates validation for one model on one dataset.
    Enforces: leakage check before metrics are trusted.
    """

    def __init__(
        self,
        model_id: str = "unknown",
        test_fraction: float = 0.2,
        use_group_split: bool = True,
        seed: int = 42,
        missed_failure_cost: float = 10.0,
        false_alarm_cost: float = 1.0,
        task: str = "classification",   # "classification" | "regression" (RUL)
    ) -> None:
        self._model_id = model_id
        self._test_frac = test_fraction
        self._group_split = use_group_split
        self._seed = seed
        self._mf_cost = missed_failure_cost
        self._fa_cost = false_alarm_cost
        self._task = task
        self._leakage = LeakageChecker()

    def validate(
        self,
        feature_df: pd.DataFrame,
        label_col: str = "label",
        asset_id_col: str = "machine_id",
        timestamp_col: str = "timestamp",
        prob_col: Optional[str] = None,
        model_fn: Optional[Any] = None,    # callable(X_train, y_train) → predict(X_test)
        dataset_name: str = "unknown",
    ) -> ValidationResult:
        """
        Full validation pipeline:
          split → leakage_check → (train model if model_fn given) → metrics.

        If model_fn is None, assumes feature_df already contains predictions
        in a column named 'y_pred'.
        """
        split_strategy = "group_asset" if self._group_split else "time"

        if self._group_split:
            train_df, test_df = group_asset_split(
                feature_df, asset_id_col=asset_id_col,
                timestamp_col=timestamp_col, test_fraction=self._test_frac,
                seed=self._seed,
            )
        else:
            train_df, test_df = time_series_split(
                feature_df, timestamp_col=timestamp_col, test_fraction=self._test_frac
            )

        # Choose the leakage check that matches the split strategy:
        #  - time split  → train timestamps must precede test timestamps
        #  - group split → assets are independent run-to-failure units, so the
        #    relevant guarantee is that no asset appears in both sets (their
        #    cycle-times legitimately overlap). Applying the temporal-ordering
        #    check across disjoint independent assets is a false positive.
        if self._group_split:
            leakage_report = self._leakage.check_group_disjoint(
                train_df, test_df, asset_id_col
            )
        else:
            leakage_report = self._leakage.check_temporal_ordering(
                train_df, test_df, timestamp_col
            )
        if not leakage_report.passed:
            log.error("Leakage detected — aborting validation.\n%s", leakage_report)
            return ValidationResult(
                model_id=self._model_id,
                dataset_name=dataset_name,
                split_strategy=split_strategy,
                leakage_report=leakage_report,
                metrics=None,
                notes=["Validation aborted due to leakage."],
            )

        feature_cols = [
            c for c in feature_df.columns
            if c not in {label_col, asset_id_col, timestamp_col, "y_pred", prob_col}
        ]

        is_regression = self._task == "regression"

        if model_fn is not None:
            X_train = train_df[feature_cols].values
            y_train = train_df[label_col].values
            X_test = test_df[feature_cols].values
            model = model_fn(X_train, y_train)

            # Support both sklearn-style models and our BaseModel plugin interface
            from pdm_agent.models.base import BaseModel as PdMBaseModel
            if isinstance(model, PdMBaseModel):
                batch = model.predict_batch(X_test)
                if is_regression:
                    y_pred = np.array([p.value for p in batch])
                    y_prob = None
                else:
                    y_pred = np.array([int(p.value >= 0.5) for p in batch])
                    y_prob = np.array([p.value for p in batch])
            else:
                y_pred = model.predict(X_test)
                y_prob = (
                    model.predict_proba(X_test)[:, 1]
                    if not is_regression and hasattr(model, "predict_proba")
                    else None
                )
        else:
            y_pred = test_df["y_pred"].values if "y_pred" in test_df.columns else None
            y_prob = test_df[prob_col].values if prob_col and prob_col in test_df.columns else None

        y_true = test_df[label_col].values

        if y_pred is None:
            return ValidationResult(
                model_id=self._model_id,
                dataset_name=dataset_name,
                split_strategy=split_strategy,
                leakage_report=leakage_report,
                metrics=None,
                notes=["No predictions available; supply model_fn or y_pred column."],
            )

        if is_regression:
            from .metrics import compute_regression_metrics
            metrics = compute_regression_metrics(
                y_true=y_true.astype(float), y_pred=np.asarray(y_pred, dtype=float)
            )
            leakage_report2 = LeakageReport(passed=True)
        else:
            metrics = compute_pdm_metrics(
                y_true=y_true.astype(int),
                y_pred=y_pred.astype(int),
                y_prob=y_prob,
                missed_failure_cost=self._mf_cost,
                false_alarm_cost=self._fa_cost,
            )
            leakage_report2 = self._leakage.check_metric_sanity(
                recall=metrics.recall_failure,
                auc=metrics.auc_roc,
            )

        return ValidationResult(
            model_id=self._model_id,
            dataset_name=dataset_name,
            split_strategy=split_strategy,
            leakage_report=leakage_report,
            metrics=metrics,
            notes=leakage_report2.warnings,
        )
