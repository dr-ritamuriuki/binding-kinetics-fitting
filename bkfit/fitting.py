"""Global fitting of a concentration series to one set of rate constants."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .model import langmuir_1to1


@dataclass
class FitResult:
    ka: float
    kd: float
    rmax: float
    KD: float
    ci: dict[str, tuple[float, float]] = field(default_factory=dict)
    residual_rms: float = 0.0
    n_points: int = 0
    converged: bool = True
    message: str = ""

    def __str__(self) -> str:
        def rng(k):
            lo, hi = self.ci.get(k, (float("nan"), float("nan")))
            return f"[{lo:.3g}, {hi:.3g}]"
        return (f"ka = {self.ka:.3g} 1/Ms {rng('ka')}\n"
                f"kd = {self.kd:.3g} 1/s  {rng('kd')}\n"
                f"KD = {self.KD:.3g} M    {rng('KD')}\n"
                f"residual RMS = {self.residual_rms:.2f} RU over {self.n_points} points")


def _residuals(theta, t, curves, concentrations, t_switch):
    log_ka, log_kd, rmax = theta
    ka, kd = 10.0 ** log_ka, 10.0 ** log_kd
    out = []
    for y, c in zip(curves, concentrations):
        out.append(y - langmuir_1to1(t, c, ka, kd, rmax, t_switch))
    return np.concatenate(out)


def fit_series(t: np.ndarray, curves: np.ndarray, concentrations: np.ndarray,
               t_switch: float, n_boot: int = 200, seed: int = 0) -> FitResult:
    """Fit every curve in the series to one ka, kd and Rmax.

    Rates are fitted in log space: they span orders of magnitude, and a solver
    stepping linearly through 1e5 wastes its whole budget near zero. Confidence
    intervals come from a residual bootstrap rather than the covariance matrix,
    because sensorgram residuals are correlated in time and the asymptotic
    interval comes out far too narrow.
    """
    curves = np.atleast_2d(np.asarray(curves, dtype=float))
    concentrations = np.asarray(concentrations, dtype=float)
    if curves.shape[0] != concentrations.size:
        raise ValueError("one curve is needed per concentration")
    if np.any(concentrations <= 0):
        raise ValueError("concentrations must be positive")

    rmax0 = float(np.max(curves))
    x0 = np.array([5.0, -3.0, max(rmax0, 1.0)])
    bounds = ([2.0, -6.0, 1e-3], [8.0, 0.0, 10.0 * max(rmax0, 1.0)])

    sol = least_squares(_residuals, x0, bounds=bounds, max_nfev=4000,
                        args=(t, curves, concentrations, t_switch))
    ka, kd, rmax = 10.0 ** sol.x[0], 10.0 ** sol.x[1], sol.x[2]
    resid = sol.fun
    rms = float(np.sqrt(np.mean(resid ** 2)))

    rng = np.random.default_rng(seed)
    boots = {"ka": [], "kd": [], "KD": []}
    per_curve = resid.reshape(curves.shape)
    for _ in range(n_boot):
        resampled = curves + rng.permutation(per_curve.ravel()).reshape(curves.shape)
        try:
            b = least_squares(_residuals, sol.x, bounds=bounds, max_nfev=800,
                              args=(t, resampled, concentrations, t_switch))
        except ValueError:
            continue
        bka, bkd = 10.0 ** b.x[0], 10.0 ** b.x[1]
        boots["ka"].append(bka)
        boots["kd"].append(bkd)
        boots["KD"].append(bkd / bka)

    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
          for k, v in boots.items() if len(v) > 10}

    return FitResult(ka=ka, kd=kd, rmax=rmax, KD=kd / ka, ci=ci,
                     residual_rms=rms, n_points=int(resid.size),
                     converged=bool(sol.success), message=str(sol.message))
