"""
Canonical internal record (§4.1) — the single representation that every
downstream module receives. Readers parse their format into this type;
nothing downstream knows about the source format.

Record shape (long/tidy time-series):
  (machine_id, timestamp, sensor_tag, value, unit?, source_meta)
"""

from __future__ import annotations

import abc
from datetime import datetime
from typing import Any, Dict, Iterator, Optional

from pydantic import BaseModel, Field


class CanonicalRecord(BaseModel):
    """
    One sensor reading in the normalized internal representation.
    Immutable once created — mutations require building a new record.
    """
    machine_id: str
    timestamp: datetime                        # original measurement timestamp (UTC)
    ingested_at: Optional[datetime] = None     # wall-clock time the record entered the system
    sensor_tag: str                            # raw tag name from the source
    value: float
    unit: Optional[str] = None
    source_meta: Dict[str, Any] = Field(default_factory=dict)
    # source_meta carries: source_format, file_path, topic, offset, etc.

    class Config:
        frozen = True


class BaseReader(abc.ABC):
    """
    Plugin interface for ingestion sources.
    Each concrete reader's only job: parse its native format into CanonicalRecord.
    Nothing downstream changes when a new reader is added.
    """

    @abc.abstractmethod
    def read(self, source: Any) -> Iterator[CanonicalRecord]:
        """
        Yield CanonicalRecord objects from `source`.
        `source` semantics depend on the reader (file path, DB URL, Kafka topic, …).
        Must preserve original timestamps and record ingestion_at where available.
        """
        ...

    def read_all(self, source: Any) -> list[CanonicalRecord]:
        return list(self.read(source))
