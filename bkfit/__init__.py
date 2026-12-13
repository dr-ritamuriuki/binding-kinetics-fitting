"""Fitting 1:1 binding kinetics to SPR and BLI sensorgrams.

Author: Rita Muriuki
"""
__version__ = "0.2.0"
__author__ = "Rita Muriuki"

from .fitting import FitResult, fit_series
from .model import langmuir_1to1, simulate_series
from .quality import QUALITY_CHECKS, assess_fit

__all__ = [
           "QUALITY_CHECKS",
           "FitResult",
           "assess_fit",
           "fit_series",
           "langmuir_1to1",
           "simulate_series",
]
