#!/usr/bin/env python3
"""Reproduce the figures and results.json in the README."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bkfit.fitting import fit_series
from bkfit.model import Kinetics, langmuir_1to1, simulate_series
from bkfit.quality import assess_fit

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
TEAL, BLUE, CORAL, PURPLE = "#0a8f80", "#3a63d0", "#e0562f", "#8b4bb5"
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#e6e6e6"
KIN = Kinetics(ka=2.5e5, kd=1.2e-3, rmax=85.0)
CONC = np.array([3.125, 6.25, 12.5, 25.0, 50.0]) * 1e-9
T_SWITCH = 180.0

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9.5, "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
})


def fig_fit(path):
    """The series, the global fit over it, and what is left over."""
    t, curves = simulate_series(KIN, CONC, noise_ru=1.5, seed=3)
    fit = fit_series(t, curves, CONC, T_SWITCH, n_boot=200, seed=3)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(6.6, 4.8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    for y, c in zip(curves, CONC):
        ax.plot(t, y, color=MUTED, linewidth=0.8, alpha=0.55, zorder=2)
        model = langmuir_1to1(t, c, fit.ka, fit.kd, fit.rmax, T_SWITCH)
        ax.plot(t, model, color=TEAL, linewidth=1.8, zorder=3)
        ax.annotate(f"{c * 1e9:g} nM", (t[-1], model[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
        axr.plot(t, y - model, color=MUTED, linewidth=0.7, alpha=0.6)

    ax.axvline(T_SWITCH, color=CORAL, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("buffer", (T_SWITCH, ax.get_ylim()[1]), xytext=(5, -12),
                textcoords="offset points", fontsize=8.5, color=CORAL)
    ax.set_ylabel("response (RU)")
    ax.set_xlim(0, t[-1] * 1.09)
    ax.set_title("Global 1:1 fit across the concentration series",
                 loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax.annotate(f"$k_a$ = {fit.ka:.2e} 1/Ms\n$k_d$ = {fit.kd:.2e} 1/s\n"
                f"$K_D$ = {fit.KD * 1e9:.2f} nM",
                (0.02, 0.97), xycoords="axes fraction", va="top", fontsize=9, color=INK)
    axr.axhline(0, color=TEAL, linewidth=1)
    axr.set_ylabel("residual")
    axr.set_xlabel("time (s)")
    fig.savefig(path)
    plt.close(fig)
    return fit


def fig_recovery(path):
    """Does the fit find the right KD across four orders of magnitude?"""
    true_kd, got, los, his = [], [], [], []
    for kd in (1.0e-4, 3.0e-4, 1.2e-3, 5.0e-3, 2.0e-2):
        kin = Kinetics(ka=2.5e5, kd=kd, rmax=85.0)
        conc = np.geomspace(0.1 * kin.KD, 10 * kin.KD, 5)
        t, curves = simulate_series(kin, conc, noise_ru=1.5, seed=12)
        fit = fit_series(t, curves, conc, T_SWITCH, n_boot=150, seed=12)
        lo, hi = fit.ci.get("KD", (fit.KD, fit.KD))
        true_kd.append(kin.KD)
        got.append(fit.KD)
        los.append(fit.KD - lo)
        his.append(hi - fit.KD)

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    lim = [min(true_kd) * 0.4, max(true_kd) * 2.5]
    ax.plot(lim, lim, color=GRID, linewidth=1.4, zorder=1)
    ax.errorbar(true_kd, got, yerr=[los, his], fmt="o", color=TEAL,
                markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                ecolor=INK, elinewidth=1.1, capsize=4, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("true $K_D$ (M)")
    ax.set_ylabel("fitted $K_D$ (M), 95% interval")
    ax.set_title("Recovery across four orders of magnitude",
                 loc="left", fontsize=10.5, fontweight="bold", pad=10)
    fig.savefig(path)
    plt.close(fig)
    return [{"true_KD": f"{a:.3g}", "fitted_KD": f"{b:.3g}",
             "ratio": round(b / a, 3)} for a, b in zip(true_kd, got)]


def fig_quality(path):
    """Three experiments: one good, two that should not be reported bare."""
    cases = []
    good = Kinetics(ka=2.5e5, kd=1.2e-3, rmax=85.0)
    t, curves = simulate_series(good, CONC, noise_ru=1.5, seed=2)
    f = fit_series(t, curves, CONC, T_SWITCH, n_boot=100, seed=2)
    cases.append(("well-designed run", good, CONC, t, curves, f))

    slow = Kinetics(ka=2.5e5, kd=2e-6, rmax=85.0)
    t2, c2 = simulate_series(slow, CONC, noise_ru=1.5, seed=5)
    f2 = fit_series(t2, c2, CONC, T_SWITCH, n_boot=100, seed=5)
    cases.append(("no measurable dissociation", slow, CONC, t2, c2, f2))

    weak = Kinetics(ka=1e4, kd=0.5, rmax=85.0)
    t3, c3 = simulate_series(weak, CONC, noise_ru=1.5, seed=6)
    f3 = fit_series(t3, c3, CONC, T_SWITCH, n_boot=100, seed=6)
    cases.append(("series far below $K_D$", weak, CONC, t3, c3, f3))

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.1), sharey=True)
    report = []
    for ax, (label, kin, conc, tt, cc, ff) in zip(axes, cases):
        usable, warnings = assess_fit(ff, tt, cc, conc, T_SWITCH)
        for y, c in zip(cc, conc):
            ax.plot(tt, y, color=MUTED, linewidth=0.7, alpha=0.5)
            ax.plot(tt, langmuir_1to1(tt, c, ff.ka, ff.kd, ff.rmax, T_SWITCH),
                    color=TEAL if usable else CORAL, linewidth=1.5)
        ax.axvline(T_SWITCH, color=GRID, linewidth=1.2)
        ax.set_title(label, loc="left", fontsize=9.5,
                     color=INK if usable else CORAL, fontweight="bold")
        ax.set_xlabel("time (s)")
        ax.annotate("reportable" if usable else f"{len(warnings)} warning(s)",
                    (0.03, 0.93), xycoords="axes fraction", va="top",
                    fontsize=8.5, color=TEAL if usable else CORAL)
        report.append({"case": label, "usable": usable, "warnings": warnings,
                       "fitted_KD": f"{ff.KD:.3g}", "true_KD": f"{kin.KD:.3g}"})
    axes[0].set_ylabel("response (RU)")
    fig.suptitle("The checks refuse two runs a least-squares fit is happy with",
                 x=0.07, ha="left", fontsize=10.5, fontweight="bold")
    fig.savefig(path)
    plt.close(fig)
    return report


def main() -> int:
    fit = fig_fit(OUT / "fig1_global_fit.png")
    recovery = fig_recovery(OUT / "fig2_kd_recovery.png")
    quality = fig_quality(OUT / "fig3_quality_checks.png")

    lo, hi = fit.ci["KD"]
    summary = {
        "example_fit": {
            "true_ka": f"{KIN.ka:.3g}", "fitted_ka": f"{fit.ka:.3g}",
            "true_kd": f"{KIN.kd:.3g}", "fitted_kd": f"{fit.kd:.3g}",
            "true_KD": f"{KIN.KD:.3g}", "fitted_KD": f"{fit.KD:.3g}",
            "KD_ci": [f"{lo:.3g}", f"{hi:.3g}"],
            "KD_error_percent": round(abs(fit.KD - KIN.KD) / KIN.KD * 100, 2),
            "residual_rms_RU": round(fit.residual_rms, 2),
        },
        "recovery": recovery,
        "quality_cases": quality,
    }
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
