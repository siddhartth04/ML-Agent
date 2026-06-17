"""
NASA C-MAPSS benchmark loader (§4.6).

C-MAPSS: Commercial Modular Aero-Propulsion System Simulation.
Dataset: https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data

Used to validate the RUL regression pipeline end-to-end before touching real plant data.
Replayed row-by-row in timestamp order through the same feature layer as live data,
to validate streaming / point-in-time logic offline.

Download instructions:
  1. wget -O data/CMAPSSData.zip https://data.nasa.gov/api/views/ff5v-kuh6/rows.csv?accessType=DOWNLOAD
     OR download manually from NASA Prognostics Data Repository
  2. Unzip into data/cmapss/
  3. Files expected: train_FD001.txt, test_FD001.txt, RUL_FD001.txt (and FD002–FD004)
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from pdm_agent.ingestion.base import CanonicalRecord

log = logging.getLogger(__name__)

_CMAPSS_COLUMNS = [
    "unit", "cycle",
    "op_setting_1", "op_setting_2", "op_setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10",
    "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21",
]

_SENSOR_ROLES = {
    "sensor_2": "temperature",   # LPC outlet temperature
    "sensor_3": "temperature",   # HPC outlet temperature
    "sensor_4": "temperature",   # LPT outlet temperature
    "sensor_7": "pressure",      # HPC outlet static pressure
    "sensor_8": "pressure",      # physical fan speed
    "sensor_9": "speed",         # core speed
    "sensor_11": "pressure",     # HPC outlet pressure
    "sensor_12": "flow",         # fuel flow ratio
    "sensor_14": "pressure",     # corrected fan speed
    "sensor_15": "temperature",  # corrected core speed
    "sensor_20": "vibration",    # bypass ratio
    "sensor_21": "temperature",  # bleed enthalpy
}


class CMAPSSLoader:
    """
    Loads C-MAPSS data and replays it as CanonicalRecord + RUL labels.

    The replay is row-by-row in cycle order — same as a live streaming feed —
    to validate point-in-time feature computation before touching real data.
    """

    def __init__(self, data_dir: Path = Path("data/cmapss"), subset: str = "FD001") -> None:
        self._dir = data_dir
        self._subset = subset

    def load_train(self) -> pd.DataFrame:
        """Returns training DataFrame with RUL column computed from cycle data."""
        path = self._dir / f"train_{self._subset}.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"C-MAPSS training file not found: {path}\n"
                "Download from NASA Prognostics Data Repository."
            )
        df = self._read_cmapss_txt(path)

        # Compute RUL: max_cycle - current_cycle for each engine unit
        max_cycles = df.groupby("unit")["cycle"].max()
        df["rul"] = df.apply(lambda r: max_cycles[r["unit"]] - r["cycle"], axis=1)
        return df

    @staticmethod
    def _read_cmapss_txt(path: Path) -> pd.DataFrame:
        """
        Robustly parse a C-MAPSS .txt file.

        The files are whitespace-delimited with a trailing space on each line,
        which naively yields a spurious 27th column and, when 26 names are
        supplied, makes pandas use the first field as the index (shifting every
        column). We therefore parse all whitespace-separated fields first, keep
        the leading 26, and only then assign names.
        """
        raw = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
        raw = raw.iloc[:, : len(_CMAPSS_COLUMNS)]
        raw.columns = _CMAPSS_COLUMNS
        raw["unit"] = raw["unit"].astype(int)
        raw["cycle"] = raw["cycle"].astype(int)
        return raw

    def load_test(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Returns (test_df, true_rul_series)."""
        test_path = self._dir / f"test_{self._subset}.txt"
        rul_path = self._dir / f"RUL_{self._subset}.txt"

        if not test_path.exists():
            raise FileNotFoundError(f"C-MAPSS test file not found: {test_path}")

        df = self._read_cmapss_txt(test_path)
        true_rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul"]).squeeze()
        return df, true_rul

    def replay_as_records(
        self,
        df: Optional[pd.DataFrame] = None,
        epoch_start: datetime = datetime(2020, 1, 1, tzinfo=timezone.utc),
        cycle_duration_minutes: int = 30,
    ) -> Iterator[CanonicalRecord]:
        """
        Yields CanonicalRecord objects in temporal order.
        Each cycle is assigned a synthetic timestamp (epoch_start + cycle * duration).
        This is the same code path as a live Kafka or DB stream — validating PIT correctness.
        """
        if df is None:
            df = self.load_train()

        sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
        meta_base = {"source_format": "cmapss_replay", "subset": self._subset}

        for _, row in df.sort_values(["unit", "cycle"]).iterrows():
            unit_id = f"cmapss_unit_{int(row['unit'])}"
            ts = epoch_start + timedelta(minutes=cycle_duration_minutes * int(row["cycle"]))

            for sensor in sensor_cols:
                if pd.isna(row[sensor]):
                    continue
                yield CanonicalRecord(
                    machine_id=unit_id,
                    timestamp=ts,
                    sensor_tag=sensor,
                    value=float(row[sensor]),
                    source_meta={**meta_base, "cycle": int(row["cycle"])},
                )

    @property
    def sensor_role_map(self) -> Dict[str, str]:
        return dict(_SENSOR_ROLES)


def run_cmapss_benchmark(
    data_dir: Path = Path("data/cmapss"),
    subset: str = "FD001",
) -> None:
    """
    End-to-end RUL benchmark:
      Load → feature layer → model → validation → print metrics.
    """
    from pdm_agent.features.pipeline import FeaturePipeline
    from pdm_agent.models.rul.gradient_boosting import GBRULModel
    from pdm_agent.validation.harness import ValidationHarness

    log.info("Running C-MAPSS benchmark: subset=%s", subset)
    loader = CMAPSSLoader(data_dir=data_dir, subset=subset)
    train_df = loader.load_train()

    # Build features per unit using the shared feature pipeline
    pipeline = FeaturePipeline(
        role_map=loader.sensor_role_map,
        physics_enabled=False,  # C-MAPSS is turbofan, not rotating bearing
    )
    records_by_unit: Dict[str, List[CanonicalRecord]] = {}
    epoch_start = datetime(2020, 1, 1, tzinfo=timezone.utc)

    for rec in loader.replay_as_records(df=train_df, epoch_start=epoch_start):
        records_by_unit.setdefault(rec.machine_id, []).append(rec)

    rows = []
    for unit_id, unit_records in records_by_unit.items():
        unit_df = train_df[train_df["unit"] == int(unit_id.split("_")[-1])]
        for cycle, group in unit_df.groupby("cycle"):
            ts = epoch_start + timedelta(minutes=30 * cycle)
            unit_recs = [r for r in unit_records if r.timestamp <= ts]
            if not unit_recs:
                continue
            frame = pipeline.compute(unit_recs, as_of=ts)
            if not frame.feature_vector:
                continue
            row = dict(frame.feature_vector)
            row["rul"] = float(group["rul"].iloc[0])
            row["machine_id"] = unit_id
            row["timestamp"] = ts
            rows.append(row)

    feature_df = pd.DataFrame(rows).fillna(0)
    log.info("Feature matrix: %s rows × %s cols", len(feature_df), len(feature_df.columns) - 3)

    harness = ValidationHarness(
        model_id="gb_rul_cmapss",
        use_group_split=True,
        test_fraction=0.2,
        task="regression",
    )

    def model_factory(X_tr, y_tr):
        m = GBRULModel()
        m.fit(X_tr, y_tr)
        return m

    result = harness.validate(
        feature_df,
        label_col="rul",
        dataset_name=f"C-MAPSS {subset}",
        model_fn=model_factory,
    )
    print(result.summary())
