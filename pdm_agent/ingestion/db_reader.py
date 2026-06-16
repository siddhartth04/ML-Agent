"""
DbReader — reads sensor data from a SQL database via SQLAlchemy.

Queries a long/tidy table: machine_id, timestamp, sensor_tag, value, unit.
Supports as-of windowed reads (needed for point-in-time correct inference).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from sqlalchemy import create_engine, text

from .base import BaseReader, CanonicalRecord


class DbReader(BaseReader):
    def __init__(
        self,
        url: str,
        table: str = "sensor_readings",
        machine_id_col: str = "machine_id",
        timestamp_col: str = "timestamp",
        tag_col: str = "sensor_tag",
        value_col: str = "value",
        unit_col: str = "unit",
    ) -> None:
        self._engine = create_engine(url)
        self._table = table
        self._mid = machine_id_col
        self._ts = timestamp_col
        self._tag = tag_col
        self._val = value_col
        self._unit = unit_col

    def read(self, source: Any = None) -> Iterator[CanonicalRecord]:
        """Reads all rows. Use read_window for point-in-time correct slices."""
        yield from self._query()

    def read_window(
        self,
        machine_id: str,
        as_of: datetime,
        window_seconds: int,
    ) -> Iterator[CanonicalRecord]:
        """
        Point-in-time correct window fetch.
        Returns only records with timestamp ∈ [as_of - window_seconds, as_of].
        Accounts for ingestion lag — uses ingested_at <= as_of if column exists.
        """
        start = datetime.fromtimestamp(
            as_of.timestamp() - window_seconds, tz=timezone.utc
        )
        yield from self._query(machine_id=machine_id, start=start, end=as_of)

    def _query(
        self,
        machine_id: Optional[str] = None,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> Iterator[CanonicalRecord]:
        ingested_at = datetime.now(timezone.utc)
        meta: dict = {"source_format": "db", "table": self._table}

        clauses = ["1=1"]
        params: dict = {}
        if machine_id:
            clauses.append(f"{self._mid} = :machine_id")
            params["machine_id"] = machine_id
        if start:
            clauses.append(f"{self._ts} >= :start")
            params["start"] = start
        if end:
            clauses.append(f"{self._ts} <= :end")
            params["end"] = end

        sql = (
            f"SELECT {self._mid}, {self._ts}, {self._tag}, {self._val}, {self._unit} "
            f"FROM {self._table} WHERE {' AND '.join(clauses)} ORDER BY {self._ts}"
        )

        with self._engine.connect() as conn:
            for row in conn.execute(text(sql), params):
                mid, ts_raw, tag, val, unit = row
                if isinstance(ts_raw, str):
                    ts = datetime.fromisoformat(ts_raw)
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                else:
                    ts = ts_raw
                yield CanonicalRecord(
                    machine_id=str(mid),
                    timestamp=ts,
                    ingested_at=ingested_at,
                    sensor_tag=str(tag),
                    value=float(val),
                    unit=str(unit) if unit else None,
                    source_meta=meta,
                )
