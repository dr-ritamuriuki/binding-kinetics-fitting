"""Whether a fit should be believed.

A least-squares routine returns numbers whatever you feed it. These checks are
the ones that decide whether those numbers mean anything: they encode what a
sensorgram has to show before a rate constant can be read off it.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Check:
    name: str
    message: str
    test: Callable[..., bool]      # True means the fit FAILS this check


def _dissociation_observed(fit, t, curves, concentrations, t_switch) -> bool:
    """Less than 5% decay in the dissociation phase leaves kd unidentifiable."""
    after = t > t_switch
    if not after.any():
        return True
    top = curves[-1]
    start = top[after][0]
    end = top[after][-1]
    if start <= 0:
        return True
    return (start - end) / start < 0.05


def _saturation_approached(fit, t, curves, concentrations, t_switch) -> bool:
    """Without a curve reaching a good fraction of Rmax, Rmax and ka trade off."""
    return float(np.max(curves)) < 0.20 * fit.rmax


def _concentrations_span_kd(fit, t, curves, concentrations, t_switch) -> bool:
    """The series should bracket KD; one far to one side pins nothing down."""
    return not (concentrations.min() <= 10 * fit.KD and
                concentrations.max() >= 0.1 * fit.KD)


def _residuals_small(fit, t, curves, concentrations, t_switch) -> bool:
    """Systematic misfit shows up as residual RMS large next to the signal."""
    signal = float(np.max(curves) - np.min(curves))
    return signal > 0 and fit.residual_rms > 0.08 * signal


def _rates_inside_window(fit, t, curves, concentrations, t_switch) -> bool:
    """Rates outside the instrument's window are extrapolation, not measurement."""
    return not (1e3 <= fit.ka <= 1e8 and 1e-6 <= fit.kd <= 1.0)


def _interval_tight(fit, t, curves, concentrations, t_switch) -> bool:
    """A KD whose interval spans more than a decade is not a measurement."""
    lo, hi = fit.ci.get("KD", (0.0, float("inf")))
    return lo <= 0 or hi / lo > 10.0


QUALITY_CHECKS: tuple[Check, ...] = (
    Check("dissociation_observed", "less than 5% decay after the switch to buffer; "
          "kd is not identifiable from this trace", _dissociation_observed),
    Check("saturation_approached", "no curve reaches 20% of fitted Rmax; "
          "Rmax and ka are trading off", _saturation_approached),
    Check("concentrations_span_KD", "the concentration series does not bracket KD",
          _concentrations_span_kd),
    Check("residuals_small", "residual RMS is large next to the signal; "
          "the 1:1 model may be the wrong one", _residuals_small),
    Check("rates_in_instrument_window", "fitted rates fall outside the range an "
          "instrument can resolve", _rates_inside_window),
    Check("interval_within_a_decade", "the KD interval spans more than a decade",
          _interval_tight),
)


def assess_fit(fit, t, curves, concentrations, t_switch) -> tuple[bool, list[str]]:
    """Return (usable, warnings). A fit with any warning should not be reported bare."""
    curves = np.atleast_2d(np.asarray(curves, dtype=float))
    concentrations = np.asarray(concentrations, dtype=float)
    warnings = [c.message for c in QUALITY_CHECKS
                if c.test(fit, t, curves, concentrations, t_switch)]
    return (not warnings), warnings
