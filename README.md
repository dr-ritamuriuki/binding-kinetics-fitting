# bkfit — 1:1 binding kinetics from SPR and BLI sensorgrams

Fit a concentration series to one set of rate constants, put an honest interval on the
result, and refuse the runs that cannot support one.

This is the analysis step behind the SPR and BLI work in my doctoral project, where
nanobody hits from phage display were confirmed on Biacore (CM5 chips) and Octet before
anything was called a binder.

**On the data in this repository.** The sensorgrams are simulated by `bkfit/model.py`,
with noise, baseline drift and bulk refractive-index shifts. Instrument traces are not
mine to publish, and simulation gives something better for testing a fitting routine:
known rate constants, so the fit can be scored instead of admired. The functions take
ordinary time and response arrays, so exported traces drop straight in.

[![CI](https://github.com/dr-ritamuriuki/binding-kinetics-fitting/actions/workflows/ci.yml/badge.svg)](https://github.com/dr-ritamuriuki/binding-kinetics-fitting/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## The fit

Every curve in the series is fitted to one ka, one kd and one Rmax — a global fit, because
fitting each concentration separately gives you five answers and no way to choose.

![Global fit](figures/fig1_global_fit.png)

On this series the fit recovers ka within 0.4% and KD within 1.2% of the values used to
generate it, with residuals that are flat and centred. Residuals that curve are the first
sign that 1:1 is the wrong model.

Two implementation choices that matter:

**Rates are fitted in log space.** ka and kd span orders of magnitude. A solver stepping
linearly through 1e5 spends its whole budget near zero and converges on nothing.

**Intervals come from a residual bootstrap, not the covariance matrix.** Sensorgram
residuals are correlated in time, consecutive points are not independent draws, and the
asymptotic interval that assumes they are comes out far too narrow. A bootstrap that
resamples residuals gives an interval you can quote.

![KD recovery](figures/fig2_kd_recovery.png)

Across four orders of magnitude in KD, with the concentration series centred on each one,
the fitted value tracks the truth and the interval covers it.

## Refusing to report

This is the part that matters more than the fitting. `least_squares` returns numbers
whatever you give it, and reports `success: True` while doing so.

![Quality checks](figures/fig3_quality_checks.png)

Three runs, all of which converge:

| Run | True KD | Fitted KD | Verdict |
|---|---|---|---|
| Well-designed series | 4.8 nM | 4.86 nM | reportable |
| Binder that never lets go | 8 pM | 4 pM | 2 warnings |
| Series far below KD | 50 µM | 1.67 nM | 3 warnings |

The third is the one to look at. The fit is wrong by more than four orders of magnitude,
and nothing in the solver's output says so. What says so is a check that asks whether the
experiment could have answered the question: the concentrations never approach KD, so the
curves never leave the linear regime, and ka and Rmax trade off freely against each other.

The six checks ask whether:

- more than 5% of the signal came off during the dissociation phase, or kd is unidentifiable
- any curve reached 20% of the fitted Rmax, or Rmax and ka are trading off
- the concentration series brackets KD
- the residuals are small next to the signal, or the model is wrong
- the fitted rates fall inside what an instrument can resolve
- the KD interval spans less than a decade

A fit with any warning is still returned, with the warnings attached. Suppressing the
number teaches nobody anything; reporting it bare is how a wrong KD reaches a slide.

## Use it

```bash
git clone https://github.com/dr-ritamuriuki/binding-kinetics-fitting.git
cd binding-kinetics-fitting
make install
make test        # 18 tests
make figures     # regenerates every figure and results.json
```

```python
import numpy as np
from bkfit import fit_series, assess_fit

concentrations = np.array([3.125, 6.25, 12.5, 25.0, 50.0]) * 1e-9
fit = fit_series(t, curves, concentrations, t_switch=180.0)
usable, warnings = assess_fit(fit, t, curves, concentrations, 180.0)

print(fit)
for w in warnings:
    print("warning:", w)
```

```
ka = 2.51e+05 1/Ms [2.49e+05, 2.53e+05]
kd = 0.00119 1/s  [0.00118, 0.0012]
KD = 4.74e-09 M   [4.68e-09, 4.79e-09]
residual RMS = 1.51 RU over 3005 points
```

## Layout

| Module | Does |
|---|---|
| `bkfit/model.py` | The 1:1 Langmuir model, analytic; and simulated series with noise, drift and bulk shift |
| `bkfit/fitting.py` | Global least-squares fit in log space, with a residual bootstrap |
| `bkfit/quality.py` | The six checks that decide whether a fit may be reported |

The model here is 1:1 only. Avidity, heterogeneous ligand and mass-transport-limited
binding need their own models, and the residual check is what tells you that you have one
of those rather than a bad fit to the right one.

## Licence

MIT — see [LICENSE](LICENSE).

**Rita Muriuki** · PhD Computational Biology and Bioinformatics ·
[ORCID 0009-0006-6752-0715](https://orcid.org/0009-0006-6752-0715) ·
[LinkedIn](https://www.linkedin.com/in/rita-kendi-muriuki-8a1b34455/)
