"""
Label-graduation loop (§4.11) [v2].

Consumes execution.outcomes from Kinesis Kafka (or replayed files).
Every completed work order, confirmed failure, or false-alarm dismissal
becomes a labeled training example — point-in-time correct (constraint §5).

Closed loop:
  Detection → Explanation → Action (work order) → Outcome (this loop)
  → better labels → better model → graduation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional

from pdm_agent.config.settings import get_settings
from pdm_agent.routing.framing_router import FramingLevel, FramingRouter, LabelSummary

log = logging.getLogger(__name__)


class OutcomeType(str, Enum):
    confirmed_failure = "confirmed_failure"
    false_alarm = "false_alarm"            # model predicted failure, operator dismissed it
    preventive_maintenance = "preventive_maintenance"
    part_replacement = "part_replacement"
    planned_shutdown = "planned_shutdown"


@dataclass
class WorkOrderOutcome:
    """
    One completed work order / field event from Kinesis execution.outcomes.
    Point-in-time: event_time is when the failure/action occurred.
    """
    outcome_id: str
    machine_id: str
    outcome_type: OutcomeType
    event_time: datetime           # time of the failure / maintenance action
    ingested_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    notes: str = ""
    component: Optional[str] = None
    failure_mode: Optional[str] = None


@dataclass
class LabeledExample:
    """
    One supervised training example constructed from an outcome + feature history.
    Used to re-train classification and RUL models.
    """
    machine_id: str
    window_end: datetime           # feature window ends here (≤ event_time)
    label: int                     # 1 = failure, 0 = normal / false alarm hard negative
    outcome_type: OutcomeType
    rul_seconds: Optional[float] = None    # seconds remaining until failure at window_end
    is_hard_negative: bool = False         # False-alarm windows — critical for precision
    feature_snapshot: Optional[Dict] = None  # saved feature vector for training


class LabelGraduationLoop:
    """
    Processes work-order outcomes and tracks per-asset label accumulation.
    When a machine crosses a graduation threshold, it returns the new FramingLevel.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._router = FramingRouter()
        # Per-asset label summary
        self._label_summaries: Dict[str, LabelSummary] = {}
        # Labeled examples ready for training
        self._labeled_examples: Dict[str, List[LabeledExample]] = {}

    def process_outcome(
        self,
        outcome: WorkOrderOutcome,
        feature_snapshot: Optional[Dict] = None,
    ) -> Optional[FramingLevel]:
        """
        Process one work-order outcome.

        Returns the new FramingLevel if graduation occurred, else None.
        Side effect: appends a LabeledExample to internal store.
        """
        mid = outcome.machine_id
        if mid not in self._label_summaries:
            self._label_summaries[mid] = LabelSummary()
        if mid not in self._labeled_examples:
            self._labeled_examples[mid] = []

        summary = self._label_summaries[mid]
        old_level = self._router.decide(summary).level

        is_positive = outcome.outcome_type in (
            OutcomeType.confirmed_failure,
            OutcomeType.part_replacement,
        )
        is_false_alarm = outcome.outcome_type == OutcomeType.false_alarm

        if is_positive:
            summary.confirmed_failure_count += 1
        if is_false_alarm:
            summary.false_alarm_count += 1

        # Heuristic: every 2 confirmed failures separated by a recovery = 1 RTF cycle
        if summary.confirmed_failure_count >= 2:
            summary.run_to_failure_cycle_count = summary.confirmed_failure_count // 2

        # Build labeled example
        if feature_snapshot is not None or is_positive or is_false_alarm:
            example = LabeledExample(
                machine_id=mid,
                window_end=outcome.event_time,
                label=1 if is_positive else 0,
                outcome_type=outcome.outcome_type,
                is_hard_negative=is_false_alarm,
                feature_snapshot=feature_snapshot,
            )
            self._labeled_examples[mid].append(example)
            log.debug(
                "Labeled example added: machine=%s label=%d type=%s",
                mid, example.label, outcome.outcome_type.value,
            )

        # Check graduation
        new_level = self._router.decide(summary).level
        if new_level != old_level:
            log.info(
                "GRADUATION: %s advanced %s → %s",
                mid, old_level.value, new_level.value,
            )
            return new_level

        return None

    def get_label_summary(self, machine_id: str) -> LabelSummary:
        return self._label_summaries.get(machine_id, LabelSummary())

    def get_labeled_examples(self, machine_id: str) -> List[LabeledExample]:
        return self._labeled_examples.get(machine_id, [])

    def get_all_labeled_examples_for_class(
        self,
        machine_ids: List[str],
    ) -> List[LabeledExample]:
        """
        Pool labels across same-class assets — the escape from cold-start (§4.5 scope rationale).
        Governance: within-customer only by default.
        """
        examples: List[LabeledExample] = []
        for mid in machine_ids:
            examples.extend(self._labeled_examples.get(mid, []))
        return examples

    def replay_from_kafka(
        self,
        bootstrap_servers: str,
        topic: str,
        group_id: str = "pdm-agent-labels",
        max_messages: Optional[int] = None,
    ) -> int:
        """
        Replay execution.outcomes from Kafka and process each outcome.
        Returns number of outcomes processed.
        """
        import json
        try:
            from confluent_kafka import Consumer  # type: ignore
        except ImportError:
            log.error("confluent-kafka not installed. Cannot replay from Kafka.")
            return 0

        consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": group_id,
                "auto.offset.reset": "earliest",
            }
        )
        consumer.subscribe([topic])
        count = 0

        try:
            while True:
                if max_messages and count >= max_messages:
                    break
                msg = consumer.poll(1.0)
                if msg is None:
                    break   # topic exhausted
                if msg.error():
                    log.warning("Kafka error: %s", msg.error())
                    continue
                try:
                    obj = json.loads(msg.value().decode("utf-8"))
                    outcome = WorkOrderOutcome(
                        outcome_id=obj.get("outcome_id", f"auto_{count}"),
                        machine_id=obj["machine_id"],
                        outcome_type=OutcomeType(obj.get("outcome_type", "confirmed_failure")),
                        event_time=datetime.fromisoformat(obj["event_time"]),
                    )
                    self.process_outcome(outcome)
                    count += 1
                except Exception as exc:
                    log.warning("Skipping malformed outcome: %s", exc)
        finally:
            consumer.close()

        return count
