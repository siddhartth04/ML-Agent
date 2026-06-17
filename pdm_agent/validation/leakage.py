"""
Automated leakage detection (§4.6).

Checks before trusting any metric:
  1. Temporal ordering — train timestamps strictly before test timestamps.
  2. Feature post-timestamp use — feature values must not use data after their label timestamp.
  3. Suspiciously good metrics — flag as likely leakage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class LeakageReport:
    passed: bool
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        lines = [f"Leakage check: {status}"]
        for issue in self.issues:
            lines.append(f"  [ISSUE] {issue}")
        for warn in self.warnings:
            lines.append(f"  [WARN] {warn}")
        return "\n".join(lines)


class LeakageChecker:
    """
    Stateless leakage checker.
    All checks raise or return a LeakageReport; they never modify data.
    """

    # Metrics above these values on PdM tasks are suspiciously good
    SUSPICIOUSLY_HIGH_RECALL = 0.99
    SUSPICIOUSLY_HIGH_AUC = 0.999

    def check_temporal_ordering(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        timestamp_col: str = "timestamp",
    ) -> LeakageReport:
        """Train timestamps must all be < minimum test timestamp."""
        issues = []
        if train.empty or test.empty:
            return LeakageReport(passed=True, warnings=["Train or test set is empty."])

        train_max = pd.to_datetime(train[timestamp_col]).max()
        test_min = pd.to_datetime(test[timestamp_col]).min()

        if train_max >= test_min:
            issues.append(
                f"Temporal leakage: latest train timestamp ({train_max}) "
                f">= earliest test timestamp ({test_min}). "
                "Training data bleeds into the test period."
            )
        return LeakageReport(passed=len(issues) == 0, issues=issues)

    def check_group_disjoint(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        asset_id_col: str = "machine_id",
    ) -> LeakageReport:
        """
        For group-asset splits: no asset may appear in both train and test.

        This is the correct leakage guarantee for pooled per-class models where
        each asset is an independent run-to-failure unit. Their absolute
        timestamps may overlap (parallel cycle-time) without any real leakage —
        what matters is that the model is evaluated on entirely unseen machines.
        """
        issues = []
        warnings = []
        if train.empty or test.empty:
            return LeakageReport(passed=True, warnings=["Train or test set is empty."])

        train_assets = set(train[asset_id_col].unique())
        test_assets = set(test[asset_id_col].unique())
        overlap = train_assets & test_assets

        if overlap:
            issues.append(
                f"Group leakage: {len(overlap)} asset(s) appear in both train and "
                f"test sets ({sorted(overlap)[:5]}...). Held-out assets must be unseen."
            )
        else:
            warnings.append(
                f"Group split OK: {len(test_assets)} unseen test asset(s), "
                f"{len(train_assets)} train asset(s), disjoint."
            )
        return LeakageReport(passed=len(issues) == 0, issues=issues, warnings=warnings)

    def check_feature_timestamps(
        self,
        feature_df: pd.DataFrame,
        label_timestamp_col: str = "label_timestamp",
        feature_computed_at_col: Optional[str] = None,
    ) -> LeakageReport:
        """
        Each feature row must have been computable using only data
        available AT the label timestamp, not after.
        If feature_computed_at_col is present, verify it ≤ label_timestamp.
        """
        issues = []
        warnings = []

        if feature_computed_at_col and feature_computed_at_col in feature_df.columns:
            bad = feature_df[
                pd.to_datetime(feature_df[feature_computed_at_col])
                > pd.to_datetime(feature_df[label_timestamp_col])
            ]
            if not bad.empty:
                issues.append(
                    f"{len(bad)} rows have feature_computed_at > label_timestamp "
                    f"(post-timestamp leakage)."
                )
        else:
            warnings.append(
                "feature_computed_at column not found — cannot verify post-timestamp safety. "
                "Ensure point-in-time correctness manually."
            )

        return LeakageReport(passed=len(issues) == 0, issues=issues, warnings=warnings)

    def check_metric_sanity(
        self,
        recall: Optional[float] = None,
        auc: Optional[float] = None,
        precision: Optional[float] = None,
    ) -> LeakageReport:
        """Flags suspiciously high metrics as potential leakage indicators."""
        warnings = []

        if recall is not None and recall > self.SUSPICIOUSLY_HIGH_RECALL:
            warnings.append(
                f"Recall={recall:.4f} is suspiciously high for a PdM task. "
                "Verify no target leakage (future failure flags in features)."
            )
        if auc is not None and auc > self.SUSPICIOUSLY_HIGH_AUC:
            warnings.append(
                f"AUC={auc:.4f} is suspiciously high. Verify no leakage."
            )

        # Accuracy is NOT reported as primary metric — remind if only accuracy given
        if recall is None and auc is None:
            warnings.append(
                "No recall or AUC provided. Accuracy is NOT the primary metric for PdM. "
                "Report recall (failure class), precision, and lead time."
            )

        return LeakageReport(passed=True, warnings=warnings)

    def run_all(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        timestamp_col: str = "timestamp",
        recall: Optional[float] = None,
        auc: Optional[float] = None,
    ) -> LeakageReport:
        issues = []
        warnings = []

        r1 = self.check_temporal_ordering(train, test, timestamp_col)
        issues.extend(r1.issues)
        warnings.extend(r1.warnings)

        r2 = self.check_metric_sanity(recall=recall, auc=auc)
        warnings.extend(r2.warnings)

        passed = len(issues) == 0
        if not passed:
            log.error("Leakage detected:\n%s", "\n".join(issues))
        return LeakageReport(passed=passed, issues=issues, warnings=warnings)
