import numpy as np
import pytest

from bkfit.fitting import fit_series
from bkfit.model import Kinetics, langmuir_1to1, simulate_series

KIN = Kinetics(ka=2.5e5, kd=1.2e-3, rmax=85.0)
CONC = np.array([3.125, 6.25, 12.5, 25.0, 50.0]) * 1e-9
T_SWITCH = 180.0


def test_kinetics_rejects_impossible_constants():
    for bad in ({"ka": 0}, {"kd": -1}, {"rmax": 0}):
        kw = {"ka": 1e5, "kd": 1e-3, "rmax": 50.0} | bad
        with pytest.raises(ValueError):
            Kinetics(**kw)


def test_KD_is_kd_over_ka():
    assert KIN.KD == pytest.approx(1.2e-3 / 2.5e5)


def test_response_rises_then_falls():
    t = np.arange(0, 601, 1.0)
    y = langmuir_1to1(t, 25e-9, KIN.ka, KIN.kd, KIN.rmax, T_SWITCH)
    assert y[0] == pytest.approx(0.0, abs=1e-9)
    assert y[int(T_SWITCH)] > y[10]
    assert y[-1] < y[int(T_SWITCH)]


def test_response_never_exceeds_rmax():
    t = np.arange(0, 5001, 5.0)
    y = langmuir_1to1(t, 1e-5, KIN.ka, KIN.kd, KIN.rmax, 4000.0)
    assert y.max() <= KIN.rmax * 1.001


def test_higher_concentration_binds_more():
    t = np.arange(0, 181, 1.0)
    low = langmuir_1to1(t, 1e-9, KIN.ka, KIN.kd, KIN.rmax, T_SWITCH)
    high = langmuir_1to1(t, 50e-9, KIN.ka, KIN.kd, KIN.rmax, T_SWITCH)
    assert high[-1] > low[-1]


def test_a_clean_series_recovers_the_truth():
    t, curves = simulate_series(KIN, CONC, noise_ru=1.0, seed=1)
    fit = fit_series(t, curves, CONC, T_SWITCH, n_boot=60, seed=1)
    assert fit.converged
    assert fit.KD == pytest.approx(KIN.KD, rel=0.10)
    assert fit.ka == pytest.approx(KIN.ka, rel=0.10)
    assert fit.kd == pytest.approx(KIN.kd, rel=0.10)


def test_the_interval_brackets_the_truth():
    t, curves = simulate_series(KIN, CONC, noise_ru=2.0, seed=4)
    fit = fit_series(t, curves, CONC, T_SWITCH, n_boot=150, seed=4)
    lo, hi = fit.ci["KD"]
    assert lo < KIN.KD < hi


def test_noisier_data_gives_a_wider_interval():
    out = []
    for noise in (0.5, 6.0):
        t, curves = simulate_series(KIN, CONC, noise_ru=noise, seed=9)
        fit = fit_series(t, curves, CONC, T_SWITCH, n_boot=120, seed=9)
        lo, hi = fit.ci["KD"]
        out.append(hi - lo)
    assert out[1] > out[0]


def test_a_mismatched_series_is_rejected():
    t, curves = simulate_series(KIN, CONC, seed=0)
    with pytest.raises(ValueError, match="one curve"):
        fit_series(t, curves, CONC[:3], T_SWITCH, n_boot=5)


def test_zero_concentration_is_rejected():
    t, curves = simulate_series(KIN, CONC, seed=0)
    bad = CONC.copy()
    bad[0] = 0.0
    with pytest.raises(ValueError, match="positive"):
        fit_series(t, curves, bad, T_SWITCH, n_boot=5)


def test_the_same_seed_gives_the_same_sensorgrams():
    a = simulate_series(KIN, CONC, seed=7)[1]
    b = simulate_series(KIN, CONC, seed=7)[1]
    assert np.array_equal(a, b)
