"""
PdM-specific metrics (§4.6).

Primary: recall on the failure class, precision, lead time distribution.
Secondary: false-alarm rate (trust budget), cost-weighted score.
Accuracy may be reported but is NEVER the optimization target.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


@dataclass
class RULMetrics:
    """
    Regression metrics for RUL tasks (§4.5/§4.6).
    Includes the NASA asymmetric scoring function used on C-MAPSS, which
    penalises LATE predictions (over-estimating RUL) more than early ones.
    """
    rmse: float
    mae: float
    r2: float
    nasa_score: float           # lower is better
    n_total: int = 0
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"RMSE={self.rmse:.2f}  MAE={self.mae:.2f}  R2={self.r2:.3f}  "
            f"NASA_score={self.nasa_score:.1f}  n={self.n_total}"
        ]
        for note in self.notes:
            lines.append(f"  NOTE: {note}")
        return "\n".join(lines)


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> RULMetrics:
    """
    RUL regression metrics. The NASA C-MAPSS score asymmetrically penalises
    late predictions (d = y_pred - y_true): late (d>0) uses exp(d/10)-1,
    early (d<=0) uses exp(-d/13)-1.
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    try:
        r2 = float(r2_score(y_true, y_pred))
    except Exception:
        r2 = float("nan")

    d = y_pred - y_true
    nasa = float(np.sum(np.where(d > 0, np.exp(d / 10.0) - 1.0, np.exp(-d / 13.0) - 1.0)))

    return RULMetrics(rmse=rmse, mae=mae, r2=r2, nasa_score=nasa, n_total=len(y_true))


@dataclass
class PdMMetrics:
    """Structured result of one evaluation run."""
    recall_failure: float                  # recall on the positive (failure) class
    precision_failure: float
    false_alarm_rate: float                # FP / (FP + TN)
    auc_roc: Optional[float] = None
    auc_pr: Optional[float] = None        # area under precision-recall (better for imbalance)
    lead_time_median_s: Optional[float] = None   # median seconds from alert to failure
    lead_time_p10_s: Optional[float] = None
    lead_time_p90_s: Optional[float] = None
    cost_weighted_score: Optional[float] = None
    n_failures: int = 0
    n_total: int = 0
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Recall(failure)={self.recall_failure:.3f}  "
            f"Precision={self.precision_failure:.3f}  "
            f"FAR={self.false_alarm_rate:.3f}  "
            f"n_failures={self.n_failures}/{self.n_total}"
        ]
        if self.auc_roc is not None:
            lines.append(f"AUC-ROC={self.auc_roc:.4f}  AUC-PR={self.auc_pr:.4f}")
        if self.lead_time_median_s is not None:
            lines.append(
                f"Lead time: p10={self.lead_time_p10_s:.0f}s  "
                f"median={self.lead_time_median_s:.0f}s  "
                f"p90={self.lead_time_p90_s:.0f}s"
            )
        for note in self.notes:
            lines.append(f"  NOTE: {note}")
        return "\n".join(lines)


def compute_pdm_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    lead_times_s: Optional[np.ndarray] = None,
    missed_failure_cost: float = 10.0,
    false_alarm_cost: float = 1.0,
) -> PdMMetrics:
    """
    Args:
        y_true:  binary labels (1 = failure within horizon, 0 = normal)
        y_pred:  binary predictions at chosen threshold
        y_prob:  failure probabilities (optional; enables AUC metrics)
        lead_times_s: for true-positive predictions, seconds before actual failure
        missed_failure_cost: relative cost of missing a failure vs. false alarm
        false_alarm_cost: relative cost of a false alarm (trust budget)
    """
    notes = []
    n_total = len(y_true)
    n_failures = int(y_true.sum())

    if n_failures == 0:
        notes.append("No failures in evaluation set — recall is undefined.")
        return PdMMetrics(
            recall_failure=float("nan"),
            precision_failure=float("nan"),
            false_alarm_rate=float("nan"),
            n_failures=0,
            n_total=n_total,
            notes=notes,
        )

    if n_failures < 5:
        notes.append(f"Only {n_failures} failures — metrics are unstable.")

    recall = float(recall_score(y_true, y_pred, zero_division=0))
    precision = float(precision_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    auc_roc, auc_pr = None, None
    if y_prob is not None:
        try:
            auc_roc = float(roc_auc_score(y_true, y_prob))
            auc_pr = float(average_precision_score(y_true, y_prob))
        except Exception:
            notes.append("AUC computation failed (likely single class in split).")

    # Lead time distribution
    lt_median = lt_p10 = lt_p90 = None
    if lead_times_s is not None and len(lead_times_s) > 0:
        lt_median = float(np.median(lead_times_s))
        lt_p10 = float(np.percentile(lead_times_s, 10))
        lt_p90 = float(np.percentile(lead_times_s, 90))

    # Cost-weighted score: penalizes missed failures more than false alarms
    cost = (fn * missed_failure_cost + fp * false_alarm_cost) / max(n_total, 1)
    cost_score = 1.0 - min(cost / missed_failure_cost, 1.0)

    return PdMMetrics(
        recall_failure=recall,
        precision_failure=precision,
        false_alarm_rate=far,
        auc_roc=auc_roc,
        auc_pr=auc_pr,
        lead_time_median_s=lt_median,
        lead_time_p10_s=lt_p10,
        lead_time_p90_s=lt_p90,
        cost_weighted_score=cost_score,
        n_failures=n_failures,
        n_total=n_total,
        notes=notes,
    )
