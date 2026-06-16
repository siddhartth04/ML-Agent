"""
Deterministic bearing fault frequency computation (§4.4.2, §2.10).

Formulas derived from rolling-element bearing kinematics (ISO 15243):
  BPFO = (n/2) * rpm/60 * (1 - d/D * cos(α))        outer race
  BPFI = (n/2) * rpm/60 * (1 + d/D * cos(α))        inner race
  BSF  = (D/(2d)) * rpm/60 * (1 - (d/D * cos(α))²)  ball spin
  FTF  = (1/2) * rpm/60 * (1 - d/D * cos(α))        cage (fundamental train)

Where:
  n  = number of rolling elements (balls)
  d  = ball diameter
  D  = pitch diameter
  α  = contact angle (degrees)
  rpm = shaft speed

These features:
  (a) need ZERO training data
  (b) are fully explainable ("energy at BPFO ⇒ outer race wear")
  (c) transfer across customers unchanged — only asset geometry differs
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class BearingFrequencies:
    """
    Fault frequencies in Hz for one bearing at a given shaft speed.
    None means the frequency cannot be computed (missing geometry).
    """
    shaft_rpm: float
    bpfo_hz: Optional[float]   # ball-pass frequency, outer race
    bpfi_hz: Optional[float]   # ball-pass frequency, inner race
    bsf_hz: Optional[float]    # ball spin frequency
    ftf_hz: Optional[float]    # fundamental train frequency (cage)

    def as_dict(self) -> dict:
        return {
            "shaft_rpm": self.shaft_rpm,
            "bpfo_hz": self.bpfo_hz,
            "bpfi_hz": self.bpfi_hz,
            "bsf_hz": self.bsf_hz,
            "ftf_hz": self.ftf_hz,
        }


def compute_bearing_fault_frequencies(
    rpm: float,
    n_balls: int,
    ball_diameter: float,
    pitch_diameter: float,
    contact_angle_deg: float,
) -> BearingFrequencies:
    """
    Computes all four characteristic defect frequencies for one bearing.

    Args:
        rpm: shaft rotational speed [rev/min]
        n_balls: number of rolling elements
        ball_diameter: rolling element diameter [mm or any consistent unit]
        pitch_diameter: bearing pitch diameter [same unit as ball_diameter]
        contact_angle_deg: contact angle in degrees

    Returns:
        BearingFrequencies with frequencies in Hz.
    """
    if rpm <= 0 or pitch_diameter <= 0 or n_balls <= 0:
        return BearingFrequencies(
            shaft_rpm=rpm, bpfo_hz=None, bpfi_hz=None, bsf_hz=None, ftf_hz=None
        )

    shaft_hz = rpm / 60.0
    alpha_rad = math.radians(contact_angle_deg)
    ratio = (ball_diameter / pitch_diameter) * math.cos(alpha_rad)

    bpfo = (n_balls / 2.0) * shaft_hz * (1.0 - ratio)
    bpfi = (n_balls / 2.0) * shaft_hz * (1.0 + ratio)
    bsf  = (pitch_diameter / (2.0 * ball_diameter)) * shaft_hz * (1.0 - ratio ** 2)
    ftf  = 0.5 * shaft_hz * (1.0 - ratio)

    return BearingFrequencies(
        shaft_rpm=rpm,
        bpfo_hz=round(bpfo, 4),
        bpfi_hz=round(bpfi, 4),
        bsf_hz=round(bsf, 4),
        ftf_hz=round(ftf, 4),
    )
