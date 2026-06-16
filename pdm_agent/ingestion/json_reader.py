"""
JsonReader — parses JSON / NDJSON sensor exports into CanonicalRecord.

Supports:
  * A JSON array of objects
  * Newline-delimited JSON (NDJSON / jsonlines)
  * A single object with a key that holds the records array
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, List, Optional

from .base import BaseReader, CanonicalRecord


class JsonReader(BaseReader):
    def __init__(
        self,
        machine_id_field: str = "machine_id",
        timestamp_field: str = "timestamp",
        tag_field: str = "sensor_tag",
        value_field: str = "value",
        unit_field: Optional[str] = "unit",
        records_key: Optional[str] = None,       # key in root object holding the array
        default_machine_id: Optional[str] = None,
    ) -> None:
        self._mid_f = machine_id_field
        self._ts_f = timestamp_field
        self._tag_f = tag_field
        self._val_f = value_field
        self._unit_f = unit_field
        self._records_key = records_key
        self._default_mid = default_machine_id

    def _parse_ts(self, raw: Any) -> datetime:
        if isinstance(raw, (int, float)):
            dt = datetime.fromtimestamp(raw, tz=timezone.utc)
        else:
            dt = datetime.fromisoformat(str(raw))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def _parse_records(self, data: Any) -> List[dict]:
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            if self._records_key and self._records_key in data:
                return data[self._records_key]
            # try common envelope keys
            for key in ("records", "data", "readings", "telemetry"):
                if key in data:
                    return data[key]
        return [data]

    def read(self, source: Any) -> Iterator[CanonicalRecord]:
        path = Path(source)
        ingested_at = datetime.now(timezone.utc)
        meta = {"source_format": "json", "file_path": str(path)}

        with open(path, encoding="utf-8") as f:
            content = f.read().strip()

        # NDJSON detection
        if content.startswith("{") and "\n" in content:
            lines = [ln for ln in content.splitlines() if ln.strip()]
            records = [json.loads(ln) for ln in lines]
        else:
            raw = json.loads(content)
            records = self._parse_records(raw)

        for obj in records:
            mid = obj.get(self._mid_f, self._default_mid) or "unknown"
            ts = self._parse_ts(obj[self._ts_f])
            yield CanonicalRecord(
                machine_id=str(mid),
                timestamp=ts,
                ingested_at=ingested_at,
                sensor_tag=str(obj[self._tag_f]),
                value=float(obj[self._val_f]),
                unit=str(obj[self._unit_f]) if self._unit_f and self._unit_f in obj else None,
                source_meta=meta,
            )
