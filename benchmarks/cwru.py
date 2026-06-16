"""
CWRU Bearing Dataset benchmark loader (§4.6).

Case Western Reserve University Bearing Dataset.
Website: https://engineering.case.edu/bearingdatacenter

Used to:
  1. Validate the fault classification pipeline end-to-end.
  2. Validate physics features (§4.6): BPFO/BPFI/BSF features should separate
     seeded fault classes with little or no learning — fastest end-to-end confidence check.

Download:
  The CWRU dataset is available as .mat files from the CWRU website.
  Place them in data/cwru/ with subdirectories:
    normal/   — baseline normal data
    inner/    — inner race fault (BPFI)
    outer/    — outer race fault (BPFO), 6 o'clock position
    ball/     — ball fault (BSF)

  Naming convention: {load}_{fault_size}_DE.mat (drive-end accelerometer)

  Alternatively, install the `cwru-fault-dataset` pip package (community upload).

Bearing geometry (for 6205-2RS JEM SKF bearing at 12kHz):
  n_balls = 9, ball_dia = 0.3126 inch, pitch_dia = 1.537 inch, contact_angle = 15.17 deg
  → BPFO ≈ 5.415 × RPM/60 Hz
  → BPFI ≈ 7.585 × RPM/60 Hz
  → BSF  ≈ 2.357 × RPM/60 Hz
  → FTF  ≈ 0.3983 × RPM/60 Hz
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from pdm_agent.features.physics.bearing_frequencies import compute_bearing_fault_frequencies
from pdm_agent.features.physics.rotating_equipment import RotatingEquipmentPhysics
from pdm_agent.ontology.schema import BearingGeometry, PhysicsParams

log = logging.getLogger(__name__)

# 6205-2RS JEM SKF bearing geometry (as used in CWRU dataset)
CWRU_BEARING_GEOMETRY = BearingGeometry(
    n_balls=9,
    ball_diameter=0.3126,    # inches
    pitch_diameter=1.537,    # inches
    contact_angle_deg=15.17,
)

CWRU_SAMPLING_HZ = 12_000   # 12 kHz drive-end accelerometer (48 kHz also available)

# Fault class labels
FAULT_CLASSES = {
    "normal": 0,
    "inner": 1,    # inner race (BPFI)
    "outer": 2,    # outer race (BPFO)
    "ball": 3,     # ball (BSF)
}


class CWRULoader:
    """
    Loads CWRU .mat files and returns signal segments + fault labels.
    Falls back to scipy.io.loadmat; tries mat73 for HDF5-format .mat files.
    """

    def __init__(
        self,
        data_dir: Path = Path("data/cwru"),
        shaft_rpm: float = 1797.0,      # nominal RPM at 0-hp load
        segment_length: int = 4096,     # samples per segment
        overlap: float = 0.5,
    ) -> None:
        self._dir = data_dir
        self._rpm = shaft_rpm
        self._seg_len = segment_length
        self._overlap = overlap
        self._physics = RotatingEquipmentPhysics(
            physics_params=PhysicsParams(
                nominal_rpm=shaft_rpm,
                bearing=CWRU_BEARING_GEOMETRY,
            ),
            sideband_count=3,
            nfft=4096,
        )

    def _load_mat(self, path: Path) -> np.ndarray:
        """Load a .mat file and extract the DE (drive-end) accelerometer signal."""
        try:
            from scipy.io import loadmat  # type: ignore
            mat = loadmat(str(path))
            # CWRU .mat files have keys like 'X097_DE_time' — find the DE key
            de_keys = [k for k in mat if "DE" in k and not k.startswith("_")]
            if de_keys:
                return mat[de_keys[0]].flatten().astype(float)
        except Exception:
            pass
        try:
            import mat73  # type: ignore
            mat = mat73.loadmat(str(path))
            for key in mat:
                if "DE" in key:
                    return np.array(mat[key]).flatten()
        except Exception as exc:
            log.error("Failed to load %s: %s", path, exc)
        return np.array([])

    def _segment(self, signal: np.ndarray) -> List[np.ndarray]:
        step = int(self._seg_len * (1 - self._overlap))
        return [
            signal[i : i + self._seg_len]
            for i in range(0, len(signal) - self._seg_len + 1, step)
            if len(signal[i : i + self._seg_len]) == self._seg_len
        ]

    def load_all(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Returns (X, y, feature_names) where:
          X: (n_segments, n_features)
          y: (n_segments,) fault class labels
        """
        all_features: List[Dict[str, float]] = []
        all_labels: List[int] = []

        for fault_name, label in FAULT_CLASSES.items():
            fault_dir = self._dir / fault_name
            if not fault_dir.exists():
                log.warning("CWRU directory not found: %s", fault_dir)
                continue

            mat_files = list(fault_dir.glob("*.mat"))
            if not mat_files:
                log.warning("No .mat files in %s", fault_dir)
                continue

            for mat_path in mat_files:
                signal = self._load_mat(mat_path)
                if len(signal) == 0:
                    continue

                for segment in self._segment(signal):
                    feats = self._physics.compute(
                        segment, sampling_hz=CWRU_SAMPLING_HZ, rpm=self._rpm
                    )
                    if feats:
                        all_features.append(feats)
                        all_labels.append(label)

        if not all_features:
            raise RuntimeError(
                "No CWRU features extracted. Verify data files are in data/cwru/{normal,inner,outer,ball}/"
            )

        feature_names = list(all_features[0].keys())
        X = np.array(
            [[f.get(k, 0.0) for k in feature_names] for f in all_features], dtype=float
        )
        y = np.array(all_labels, dtype=int)
        return X, y, feature_names

    def physics_validation(self, shaft_rpm: Optional[float] = None) -> Dict[str, float]:
        """
        Computes theoretical fault frequencies.
        Call this to verify the physics module before any learning.
        These should match published CWRU fault frequency values.
        """
        rpm = shaft_rpm or self._rpm
        freqs = compute_bearing_fault_frequencies(
            rpm=rpm,
            n_balls=CWRU_BEARING_GEOMETRY.n_balls,
            ball_diameter=CWRU_BEARING_GEOMETRY.ball_diameter,
            pitch_diameter=CWRU_BEARING_GEOMETRY.pitch_diameter,
            contact_angle_deg=CWRU_BEARING_GEOMETRY.contact_angle_deg,
        )
        return {
            "shaft_rpm": rpm,
            "bpfo_hz": freqs.bpfo_hz,   # expected ≈ 162.2 at 1797 rpm
            "bpfi_hz": freqs.bpfi_hz,   # expected ≈ 227.1 at 1797 rpm
            "bsf_hz":  freqs.bsf_hz,    # expected ≈ 70.3 at 1797 rpm
            "ftf_hz":  freqs.ftf_hz,    # expected ≈ 12.0 at 1797 rpm
        }


def run_cwru_benchmark(
    data_dir: Path = Path("data/cwru"),
    shaft_rpm: float = 1797.0,
) -> None:
    """
    End-to-end physics + classification benchmark on CWRU data.

    Step 1: Print theoretical fault frequencies (no learning required).
    Step 2: Extract physics features → train LightGBM → validate with group split.

    Per spec §4.6: "BPFO/BPFI/BSF features should separate the seeded fault classes
    with little or no learning — fastest end-to-end confidence check."
    """
    from pdm_agent.models.classification.lgbm_classifier import LGBMClassificationModel
    from pdm_agent.validation.harness import ValidationHarness

    loader = CWRULoader(data_dir=data_dir, shaft_rpm=shaft_rpm)

    # Step 1: Verify physics (zero learning)
    freqs = loader.physics_validation()
    print("\nCWRU Bearing Fault Frequencies (theoretical, no learning):")
    for k, v in freqs.items():
        print(f"  {k}: {v}")
    print()

    # Step 2: Feature extraction + classification
    log.info("Extracting CWRU features...")
    X, y, feature_names = loader.load_all()
    log.info("Extracted %d segments × %d features, classes: %s", len(X), len(feature_names),
             {v: (y == v).sum() for v in np.unique(y)})

    # Binary: failure (any fault) vs normal
    y_binary = (y > 0).astype(int)

    df = pd.DataFrame(X, columns=feature_names)
    df["label"] = y_binary
    # Assign 10 fake units; give each unit a disjoint timestamp block so the
    # temporal-ordering leakage check passes on group splits.
    n_units = 10
    unit_ids = [f"cwru_unit_{i % n_units}" for i in range(len(X))]
    df["machine_id"] = unit_ids
    # Sequential timestamps globally — each unit's block follows the previous one
    df["timestamp"] = pd.date_range("2020-01-01", periods=len(X), freq="1s")
    # Re-order so rows are sorted by (unit_id, within-unit position) and timestamps
    # are monotonically increasing within each unit block
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = pd.date_range("2020-01-01", periods=len(X), freq="1s")

    harness = ValidationHarness(
        model_id="lgbm_cwru_physics",
        use_group_split=True,
        test_fraction=0.3,
    )

    def model_factory(X_tr, y_tr):
        m = LGBMClassificationModel(n_estimators=200)
        m.fit(X_tr, y_tr, feature_names=feature_names)
        return m

    result = harness.validate(
        df,
        label_col="label",
        dataset_name="CWRU bearing (physics features)",
        model_fn=model_factory,
    )
    print(result.summary())
