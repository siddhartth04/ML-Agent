"""
KafkaReader [v2] — consumes telemetry.normalized (and execution.outcomes for labels)
from Kinesis Kafka topics. Natively integrates the PdM agent into the Kinesis platform.

Offline/file readers remain available for benchmarking and CSV-export customers.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Optional

from .base import BaseReader, CanonicalRecord

log = logging.getLogger(__name__)


class KafkaReader(BaseReader):
    """
    Wraps confluent_kafka.Consumer.
    Lazy import so the package is optional (offline users don't need Kafka).
    """

    def __init__(
        self,
        bootstrap_servers: str,
        topic: str,
        group_id: str = "pdm-agent",
        auto_offset_reset: str = "earliest",
        poll_timeout_s: float = 1.0,
        max_messages: Optional[int] = None,       # None = run until stopped
        value_deserializer: Optional[Callable] = None,
        machine_id_field: str = "machine_id",
        timestamp_field: str = "timestamp",
        tag_field: str = "sensor_tag",
        value_field: str = "value",
        unit_field: str = "unit",
    ) -> None:
        self._servers = bootstrap_servers
        self._topic = topic
        self._group = group_id
        self._offset_reset = auto_offset_reset
        self._poll_timeout = poll_timeout_s
        self._max_messages = max_messages
        self._deser = value_deserializer or (lambda b: json.loads(b.decode("utf-8")))
        self._mid_f = machine_id_field
        self._ts_f = timestamp_field
        self._tag_f = tag_field
        self._val_f = value_field
        self._unit_f = unit_field

    def _make_consumer(self):
        try:
            from confluent_kafka import Consumer  # type: ignore
        except ImportError as e:
            raise ImportError(
                "confluent-kafka is required for KafkaReader. "
                "Install it with: pip install confluent-kafka"
            ) from e

        return Consumer(
            {
                "bootstrap.servers": self._servers,
                "group.id": self._group,
                "auto.offset.reset": self._offset_reset,
                "enable.auto.commit": True,
            }
        )

    def read(self, source: Any = None) -> Iterator[CanonicalRecord]:
        """
        `source` is ignored (Kafka config is in the constructor).
        Yields until max_messages is reached or the consumer is interrupted.
        """
        consumer = self._make_consumer()
        consumer.subscribe([self._topic])
        count = 0
        ingested_at_base = datetime.now(timezone.utc)

        try:
            while True:
                if self._max_messages is not None and count >= self._max_messages:
                    break
                msg = consumer.poll(self._poll_timeout)
                if msg is None:
                    continue
                if msg.error():
                    log.warning("Kafka error: %s", msg.error())
                    continue

                ingested_at = datetime.now(timezone.utc)
                try:
                    obj = self._deser(msg.value())
                    ts_raw = obj[self._ts_f]
                    if isinstance(ts_raw, (int, float)):
                        ts = datetime.fromtimestamp(ts_raw, tz=timezone.utc)
                    else:
                        ts = datetime.fromisoformat(str(ts_raw))
                        if ts.tzinfo is None:
                            ts = ts.replace(tzinfo=timezone.utc)

                    yield CanonicalRecord(
                        machine_id=str(obj[self._mid_f]),
                        timestamp=ts,
                        ingested_at=ingested_at,
                        sensor_tag=str(obj[self._tag_f]),
                        value=float(obj[self._val_f]),
                        unit=obj.get(self._unit_f),
                        source_meta={
                            "source_format": "kafka",
                            "topic": self._topic,
                            "partition": msg.partition(),
                            "offset": msg.offset(),
                        },
                    )
                    count += 1
                except (KeyError, ValueError, json.JSONDecodeError) as exc:
                    log.warning("Skipping malformed Kafka message: %s", exc)
        finally:
            consumer.close()
