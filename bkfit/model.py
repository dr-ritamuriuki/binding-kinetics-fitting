"""The 1:1 Langmuir binding model, and sensorgrams generated from it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Kinetics:
    ka: float          # association rate constant, 1/(M s)
    kd: float          # dissociation rate constant, 1/s
    rmax: float        # response at saturation

    @property
    def KD(self) -> float:
        return self.kd / self.ka

    def __post_init__(self):
        if self.ka <= 0 or self.kd <= 0 or self.rmax <= 0:
            raise ValueError("ka, kd and Rmax must all be positive")


def langmuir_1to1(t: np.ndarray, conc: float, ka: float, kd: float, rmax: float,
                  t_switch: float) -> np.ndarray:
    """Response over time for one concentration, association then dissociation.

    During association the response approaches an equilibrium set by the
    concentration; after the switch to buffer it decays at kd alone. Writing it
    analytically rather than integrating keeps the fit fast and exact.
    """
    t = np.asarray(t, dtype=float)
    kobs = ka * conc + kd
    req = rmax * ka * conc / kobs

    assoc = req * (1.0 - np.exp(-kobs * np.minimum(t, t_switch)))
    r_at_switch = req * (1.0 - np.exp(-kobs * t_switch))
    dissoc = r_at_switch * np.exp(-kd * np.maximum(t - t_switch, 0.0))

    return np.where(t <= t_switch, assoc, dissoc)


def simulate_series(kin: Kinetics, concentrations: np.ndarray,
                    t_switch: float = 180.0, t_end: float = 600.0,
                    dt: float = 1.0, noise_ru: float = 1.5,
                    drift_ru_per_s: float = 0.0, bulk_ru: float = 0.0,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A concentration series of sensorgrams, with the artefacts real traces carry.

    `drift_ru_per_s` is baseline drift, `bulk_ru` the refractive-index jump at
    injection start and end. Both are things a fit has to survive; neither is
    part of the binding model.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, t_end + dt, dt)
    curves = []
    for c in concentrations:
        y = langmuir_1to1(t, c, kin.ka, kin.kd, kin.rmax, t_switch)
        y = y + drift_ru_per_s * t
        if bulk_ru:
            y = y + bulk_ru * ((t >= 0) & (t <= t_switch)).astype(float)
        y = y + rng.normal(0.0, noise_ru, t.size)
        curves.append(y)
    return t, np.vstack(curves)
