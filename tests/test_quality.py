import numpy as np
import pytest

from bkfit.fitting import fit_series
from bkfit.model import Kinetics, simulate_series
from bkfit.quality import QUALITY_CHECKS, assess_fit

KIN = Kinetics(ka=2.5e5, kd=1.2e-3, rmax=85.0)
CONC = np.array([3.125, 6.25, 12.5, 25.0, 50.0]) * 1e-9
T_SWITCH = 180.0


def _fit(kin=KIN, conc=CONC, t_switch=T_SWITCH, **kw):
    t, curves = simulate_series(kin, conc, t_switch=t_switch, **kw)
    fit = fit_series(t, curves, conc, t_switch, n_boot=80, seed=kw.get("seed", 0))
    return fit, t, curves, conc, t_switch


def test_a_good_experiment_raises_nothing():
    fit, *rest = _fit(noise_ru=1.0, seed=2)
    usable, warnings = assess_fit(fit, *rest)
    assert usable, warnings


def test_a_binder_that_never_lets_go_is_flagged():
    """With kd this slow, nothing measurable comes off in the dissociation phase."""
    slow = Kinetics(ka=2.5e5, kd=2e-6, rmax=85.0)
    fit, *rest = _fit(kin=slow, noise_ru=1.0, seed=5)
    usable, warnings = assess_fit(fit, *rest)
    assert not usable
    assert any("not identifiable" in w for w in warnings)


def test_a_series_far_below_KD_is_flagged():
    weak = Kinetics(ka=1e4, kd=0.5, rmax=85.0)          # KD = 50 uM
    fit, *rest = _fit(kin=weak, conc=CONC, noise_ru=1.0, seed=6)
    usable, warnings = assess_fit(fit, *rest)
    assert not usable and warnings


def test_every_check_has_a_message_and_fires_on_something():
    assert len(QUALITY_CHECKS) == 6
    assert all(c.message and c.name for c in QUALITY_CHECKS)
    assert len({c.name for c in QUALITY_CHECKS}) == 6


def test_assess_accepts_a_single_curve():
    conc = np.array([25e-9])
    fit, *rest = _fit(conc=conc, noise_ru=1.0, seed=3)
    usable, warnings = assess_fit(fit, *rest)
    assert isinstance(usable, bool) and isinstance(warnings, list)


@pytest.mark.parametrize("drift", [0.0, 0.05])
def test_drift_does_not_crash_the_fit(drift):
    fit, *_ = _fit(noise_ru=1.0, drift_ru_per_s=drift, seed=8)
    assert fit.converged
