"""Rounding that makes generated numbers identical across operating systems.

ODE integration, libm and BLAS differ between Windows, Linux and macOS in the last few bits
(~1e-12 relative). Left alone, those bits reach tree split thresholds and MLP trajectories and
change trained models. Every feature and every label is therefore rounded once, where it is
created, to a resolution far finer than PMU accuracy (IEEE C37.118 allows 5e-3 Hz).
"""
from __future__ import annotations

import math

# Features: absolute decimals, then significant digits (see quantize_feature).
FEATURE_ABS_DECIMALS = 9
FEATURE_SIG_DIGITS = 6
# Labels: the nadir differs across platforms by <1e-12 Hz, so 1e-9 Hz keeps full precision. The time
# of nadir sits on a flat minimum and differs by up to ~1e-6 s, so it is rounded to 0.1 ms (two
# orders finer than one 50 fps PMU frame).
TARGET_HZ_DECIMALS = 9
TARGET_TIME_DECIMALS = 4


def quantize_feature(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        return xf
    xf = round(xf, FEATURE_ABS_DECIMALS)
    if xf == 0.0:
        return 0.0
    return float(f"{xf:.{FEATURE_SIG_DIGITS}g}")


def quantize_target(x: float, decimals: int) -> float:
    xf = float(x)
    return round(xf, decimals) if math.isfinite(xf) else xf
