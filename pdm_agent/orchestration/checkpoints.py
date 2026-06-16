"""
Human-in-the-loop checkpoints (§4.10).

Minimum checkpoints per spec:
  (a)  Confirm semantic tag→role mapping
  (a2) Confirm asset→equipment-class mapping [v2]
  (b)  Confirm problem framing per machine
  (c)  Sanity-check labels
  (d)  Sign off before any prediction becomes a maintenance action

Design these in from the start — cheap now, painful to retrofit.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


class CheckpointType(str, Enum):
    tag_role_mapping = "tag_role_mapping"
    asset_class_mapping = "asset_class_mapping"
    problem_framing = "problem_framing"
    label_sanity = "label_sanity"
    prediction_to_action = "prediction_to_action"


@dataclass
class CheckpointResult:
    checkpoint_type: CheckpointType
    approved: bool
    reviewed_by: str = "system"
    reviewed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    overrides: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


class HumanCheckpoint:
    """
    Presents a checkpoint payload to the operator and captures their decision.

    In production this integrates with the Kinesis UI / notification system.
    The default implementation prints to console and reads stdin — swap this
    for a web-hook or message-bus callback in the real deployment.
    """

    def __init__(self, interactive: bool = True) -> None:
        self._interactive = interactive
        self._history: List[CheckpointResult] = []

    def request(
        self,
        checkpoint_type: CheckpointType,
        payload: Dict[str, Any],
        auto_approve: bool = False,
    ) -> CheckpointResult:
        """
        Present the checkpoint and return the operator's decision.

        Args:
            checkpoint_type: which of the five mandatory checkpoints
            payload: the data the operator needs to review
            auto_approve: bypass human interaction (only for testing / CI)
        """
        if auto_approve or not self._interactive:
            result = CheckpointResult(
                checkpoint_type=checkpoint_type,
                approved=True,
                reviewed_by="auto",
            )
            self._history.append(result)
            log.info("Checkpoint auto-approved: %s", checkpoint_type.value)
            return result

        # ── Console UI ─────────────────────────────────────────────────
        print(f"\n{'='*60}")
        print(f"CHECKPOINT: {checkpoint_type.value.upper()}")
        print(f"{'='*60}")
        self._pretty_print(payload)
        print()

        overrides: Dict[str, Any] = {}
        while True:
            answer = input("Approve? [y/n/edit]: ").strip().lower()
            if answer == "y":
                approved = True
                break
            elif answer == "n":
                approved = False
                break
            elif answer == "edit":
                for key in payload:
                    new_val = input(f"  Override {key} (enter to keep): ").strip()
                    if new_val:
                        overrides[key] = new_val
                approved = True
                break

        notes = input("Notes (optional): ").strip()
        result = CheckpointResult(
            checkpoint_type=checkpoint_type,
            approved=approved,
            reviewed_by="operator",
            overrides=overrides,
            notes=notes,
        )
        self._history.append(result)
        log.info(
            "Checkpoint %s: %s (by %s)",
            checkpoint_type.value,
            "APPROVED" if approved else "REJECTED",
            result.reviewed_by,
        )
        return result

    def _pretty_print(self, payload: Dict[str, Any], indent: int = 2) -> None:
        prefix = " " * indent
        for k, v in payload.items():
            if isinstance(v, dict):
                print(f"{prefix}{k}:")
                self._pretty_print(v, indent + 2)
            elif isinstance(v, list):
                print(f"{prefix}{k}:")
                for item in v:
                    print(f"{prefix}  - {item}")
            else:
                print(f"{prefix}{k}: {v}")

    @property
    def history(self) -> List[CheckpointResult]:
        return list(self._history)
