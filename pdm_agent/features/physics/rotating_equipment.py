"""
Physics features for rotating equipment (§4.4.2).

Computes spectral features at and around bearing fault frequencies
(BPFO / BPFI / BSF / FTF) and running-speed harmonics (1×/2×/3×)
using Hilbert envelope + FFT analysis.

Same code path used in training (batch) and inference (latest window) — §4.4.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
from scipy.signal import hilbert  # type: ignore

from pdm_agent.ontology.schema import PhysicsParams
from .bearing_frequencies import BearingFrequencies, compute_bearing_fault_frequencies


class RotatingEquipmentPhysics:
    """
    Computes physics-derived features for one bearing/shaft system.

    All methods are pure functions of the input signal + asset geometry.
    No model state, no learned parameters.
    """

    def __init__(
        self,
        physics_params: PhysicsParams,
        sideband_count: int = 3,
        bandwidth_hz: float = 5.0,    # ±bandwidth around each fault frequency
        nfft: int = 4096,
    ) -> None:
        self._params = physics_params
        self._sidebands = sideband_count
        self._bw = bandwidth_hz
        self._nfft = nfft

    def compute(
        self,
        vibration_signal: np.ndarray,
        sampling_hz: float,
        rpm: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Returns a flat dict of named physics features.
        Absent geometry → those feature keys are omitted (not zero-filled).

        Args:
            vibration_signal: raw time-domain vibration [g or m/s²]
            sampling_hz: sampling frequency of the signal
            rpm: shaft speed at measurement time; falls back to nominal_rpm
        """
        features: Dict[str, float] = {}

        effective_rpm = rpm or self._params.nominal_rpm
        if effective_rpm is None or effective_rpm <= 0:
            return features  # cannot compute without shaft speed

        shaft_hz = effective_rpm / 60.0

        # Running-speed harmonics (imbalance, misalignment, looseness)
        env_spectrum, freqs = self._envelope_spectrum(vibration_signal, sampling_hz)
        for harmonic in [1, 2, 3]:
            freq = harmonic * shaft_hz
            energy = self._band_energy(env_spectrum, freqs, freq, self._bw)
            features[f"{harmonic}x_energy"] = energy

        # Bearing fault frequencies
        bg = self._params.bearing
        if bg is not None:
            bearing_freqs = compute_bearing_fault_frequencies(
                rpm=effective_rpm,
                n_balls=bg.n_balls,
                ball_diameter=bg.ball_diameter,
                pitch_diameter=bg.pitch_diameter,
                contact_angle_deg=bg.contact_angle_deg,
            )
            features.update(
                self._bearing_features(env_spectrum, freqs, bearing_freqs, shaft_hz)
            )

        # Broadband RMS of envelope (overall health indicator)
        features["envelope_rms"] = float(np.sqrt(np.mean(np.abs(vibration_signal) ** 2)))
        features["crest_factor"] = float(
            np.max(np.abs(vibration_signal)) / (features["envelope_rms"] + 1e-10)
        )
        features["kurtosis"] = self._kurtosis(vibration_signal)

        return features

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _envelope_spectrum(
        self, signal: np.ndarray, fs: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hilbert transform → envelope → FFT magnitude spectrum."""
        analytic = hilbert(signal)
        envelope = np.abs(analytic)
        spectrum = np.abs(np.fft.rfft(envelope, n=self._nfft))
        freqs = np.fft.rfftfreq(self._nfft, d=1.0 / fs)
        return spectrum, freqs

    def _band_energy(
        self,
        spectrum: np.ndarray,
        freqs: np.ndarray,
        center_hz: float,
        bandwidth_hz: float,
    ) -> float:
        """Sum of spectral energy in [center-bw, center+bw]."""
        mask = (freqs >= center_hz - bandwidth_hz) & (freqs <= center_hz + bandwidth_hz)
        return float(np.sum(spectrum[mask] ** 2))

    def _bearing_features(
        self,
        spectrum: np.ndarray,
        freqs: np.ndarray,
        bf: BearingFrequencies,
        shaft_hz: float,
    ) -> Dict[str, float]:
        feats: Dict[str, float] = {}
        fault_map = {
            "bpfo": bf.bpfo_hz,
            "bpfi": bf.bpfi_hz,
            "bsf": bf.bsf_hz,
            "ftf": bf.ftf_hz,
        }
        for name, freq in fault_map.items():
            if freq is None:
                continue
            feats[f"{name}_energy"] = self._band_energy(spectrum, freqs, freq, self._bw)
            # Sideband energy: sum around freq ± k*shaft_hz for k in 1..sideband_count
            sb_total = 0.0
            for k in range(1, self._sidebands + 1):
                for sign in (-1, 1):
                    sb_freq = freq + sign * k * shaft_hz
                    if sb_freq > 0:
                        sb_total += self._band_energy(spectrum, freqs, sb_freq, self._bw)
            feats[f"{name}_sideband_energy"] = sb_total
        return feats

    @staticmethod
    def _kurtosis(signal: np.ndarray) -> float:
        mean = np.mean(signal)
        std = np.std(signal) + 1e-10
        return float(np.mean(((signal - mean) / std) ** 4))
