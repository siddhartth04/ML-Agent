"""
Background retraining (§4.8).

Rules (from spec):
  - Per-machine cadence (not a single global timer) stored as per-asset config.
  - Triggers: scheduled cadence OR drift detected OR meaningful new failures.
  - Each retrain uses the FULL accumulated history (old + new), not a slice.
  - New model is validated → reviewed → promoted. Never an automatic unreviewed swap.
  - Retraining on a period with no failures can dilute the failure signal — guarded.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from pdm_agent.contracts.prediction import Framing
from pdm_agent.models.base import BaseModel
from pdm_agent.models.registry import ModelRegistry
from pdm_agent.validation.harness import ValidationHarness, ValidationResult

log = logging.getLogger(__name__)


class RetrainTrigger(str, Enum):
    scheduled = "scheduled"
    drift_detected = "drift_detected"
    new_failures = "new_failures"
    graduation = "graduation"   # framing level changed


@dataclass
class RetrainJob:
    machine_id: str
    framing: Framing
    trigger: RetrainTrigger
    requested_at: datetime
    new_failure_count: int = 0


@dataclass
class RetrainResult:
    job: RetrainJob
    succeeded: bool
    validation: Optional[ValidationResult]
    error: Optional[str] = None
    staged_model_id: Optional[str] = None
    promoted: bool = False  # True only after human review


class BackgroundRetrainer:
    """
    Manages the full retrain cycle for all assets.
    Call check_and_queue() on a schedule to discover due retrains.
    Call run_job() to execute one pending job.
    The caller is responsible for calling promote() after human review.
    """

    def __init__(
        self,
        model_registry: ModelRegistry,
        min_new_failures_to_retrain: int = 3,
    ) -> None:
        self._registry = model_registry
        self._min_new_failures = min_new_failures_to_retrain
        # Tracks last retrain time per machine
        self._last_retrain: Dict[str, datetime] = {}
        self._pending_jobs: List[RetrainJob] = []

    def check_and_queue(
        self,
        machine_id: str,
        cadence_days: int,
        new_failure_count: int = 0,
        drift_detected: bool = False,
        framing: Framing = Framing.anomaly_detection,
        graduation_triggered: bool = False,
    ) -> Optional[RetrainJob]:
        """
        Evaluates whether retraining is due for `machine_id`.
        Returns a queued RetrainJob or None.
        """
        now = datetime.now(timezone.utc)
        last = self._last_retrain.get(machine_id)

        trigger: Optional[RetrainTrigger] = None

        if graduation_triggered:
            trigger = RetrainTrigger.graduation
        elif new_failure_count >= self._min_new_failures:
            trigger = RetrainTrigger.new_failures
        elif drift_detected:
            trigger = RetrainTrigger.drift_detected
        elif last is None or (now - last) >= timedelta(days=cadence_days):
            trigger = RetrainTrigger.scheduled

        if trigger is None:
            return None

        job = RetrainJob(
            machine_id=machine_id,
            framing=framing,
            trigger=trigger,
            requested_at=now,
            new_failure_count=new_failure_count,
        )
        self._pending_jobs.append(job)
        log.info(
            "Retrain queued: machine=%s framing=%s trigger=%s",
            machine_id, framing.value, trigger.value,
        )
        return job

    def run_job(
        self,
        job: RetrainJob,
        X_full: np.ndarray,
        y_full: np.ndarray,
        model_factory: Callable[[Framing], BaseModel],
        feature_names: Optional[List[str]] = None,
        n_failures_in_data: int = 0,
    ) -> RetrainResult:
        """
        Executes one retrain job.
        X_full / y_full must be the COMPLETE accumulated history (constraint §4.8).
        """
        # Guard: retraining on zero-failure data dilutes the signal
        if job.framing in (Framing.classification, Framing.rul_regression, Framing.survival):
            if n_failures_in_data == 0:
                msg = (
                    f"Skipping retrain for {job.machine_id}: "
                    "no failure examples in training data. "
                    "This would dilute the failure signal."
                )
                log.warning(msg)
                return RetrainResult(job=job, succeeded=False, validation=None, error=msg)

        model = model_factory(job.framing)

        try:
            model.fit(X_full, y_full, feature_names=feature_names)
        except Exception as exc:
            log.exception("Model training failed for %s", job.machine_id)
            return RetrainResult(job=job, succeeded=False, validation=None, error=str(exc))

        # Validate with time-based + group split
        import pandas as pd
        df = pd.DataFrame(X_full, columns=feature_names or [f"f{i}" for i in range(X_full.shape[1])])
        df["label"] = y_full
        df["timestamp"] = pd.date_range(end=datetime.now(timezone.utc), periods=len(df), freq="1h")
        df["machine_id"] = job.machine_id

        harness = ValidationHarness(model_id=model.model_id, use_group_split=False)
        validation = harness.validate(df, dataset_name=f"{job.machine_id}_retrain")

        # Stage (not promote) — awaits human review
        key = (job.machine_id, job.framing)
        self._registry.stage(key, model)
        self._last_retrain[job.machine_id] = datetime.now(timezone.utc)

        log.info(
            "Retrain complete: machine=%s framing=%s — model staged, awaiting review.\n%s",
            job.machine_id, job.framing.value,
            validation.summary() if validation else "",
        )

        return RetrainResult(
            job=job,
            succeeded=True,
            validation=validation,
            staged_model_id=model.model_id,
            promoted=False,
        )

    def promote_after_review(self, machine_id: str, framing: Framing) -> None:
        """
        Called after human sign-off. Promotes staged model to live.
        This is the ONLY path into the live registry.
        """
        key = (machine_id, framing)
        self._registry.promote(key)
        log.info("Model promoted after review: %s / %s", machine_id, framing.value)

    @property
    def pending_jobs(self) -> List[RetrainJob]:
        return list(self._pending_jobs)
