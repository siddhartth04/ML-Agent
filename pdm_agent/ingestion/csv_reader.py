"""
CsvReader — parses wide or long CSV exports into CanonicalRecord.

Supports two layouts:
  * long:  machine_id | timestamp | sensor_tag | value [| unit]
  * wide:  machine_id | timestamp | tag1 | tag2 | …  (one column per sensor)

Layout is auto-detected; override via constructor.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from .base import BaseReader, CanonicalRecord


class CsvReader(BaseReader):
    def __init__(
        self,
        machine_id_col: str = "machine_id",
        timestamp_col: str = "timestamp",
        tag_col: Optional[str] = "sensor_tag",   # None → wide layout
        value_col: str = "value",
        unit_col: Optional[str] = "unit",
        timestamp_format: Optional[str] = None,  # None → fromisoformat
        default_machine_id: Optional[str] = None,
    ) -> None:
        self._mid_col = machine_id_col
        self._ts_col = timestamp_col
        self._tag_col = tag_col
        self._val_col = value_col
        self._unit_col = unit_col
        self._ts_fmt = timestamp_format
        self._default_mid = default_machine_id

    def _parse_ts(self, raw: str) -> datetime:
        raw = raw.strip()
        if self._ts_fmt:
            dt = datetime.strptime(raw, self._ts_fmt)
        else:
            dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    # Common timestamp column name variants (checked case-insensitively)
    _TS_ALIASES = [
        "timestamp", "time", "datetime", "date_time", "ts",
        "date", "recorded_at", "event_time", "time_stamp",
    ]

    def _resolve_ts_col(self, fieldnames: list[str]) -> str:
        """Return the actual header that matches the configured or auto-detected timestamp column."""
        if self._ts_col in fieldnames:
            return self._ts_col
        lower_map = {f.lower(): f for f in fieldnames}
        for alias in self._TS_ALIASES:
            if alias in lower_map:
                return lower_map[alias]
        raise KeyError(
            f"No timestamp column found. Tried {self._ts_col!r} and aliases {self._TS_ALIASES}. "
            f"Columns present: {fieldnames}"
        )

    def read(self, source: Any) -> Iterator[CanonicalRecord]:
        path = Path(source)
        ingested_at = datetime.now(timezone.utc)
        meta = {"source_format": "csv", "file_path": str(path)}

        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            ts_col = self._resolve_ts_col(list(reader.fieldnames or []))
            for row in reader:
                ts = self._parse_ts(row[ts_col])
                mid = row.get(self._mid_col, self._default_mid) or self._default_mid or "unknown"

                if self._tag_col and self._tag_col in row:
                    # long layout
                    yield CanonicalRecord(
                        machine_id=mid,
                        timestamp=ts,
                        ingested_at=ingested_at,
                        sensor_tag=row[self._tag_col].strip(),
                        value=float(row[self._val_col]),
                        unit=row.get(self._unit_col) if self._unit_col else None,
                        source_meta=meta,
                    )
                else:
                    # wide layout — one record per sensor column per row
                    skip = {self._mid_col, self._ts_col, self._unit_col}
                    for col, val in row.items():
                        if col in skip or not val.strip():
                            continue
                        try:
                            float_val = float(val)
                        except ValueError:
                            continue
                        yield CanonicalRecord(
                            machine_id=mid,
                            timestamp=ts,
                            ingested_at=ingested_at,
                            sensor_tag=col.strip(),
                            value=float_val,
                            source_meta=meta,
                        )
