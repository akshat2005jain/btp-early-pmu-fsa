"""Features and labels are rounded where they are created, so results match across operating systems."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from pmu_fsa.quantize import (
    TARGET_HZ_DECIMALS,
    TARGET_TIME_DECIMALS,
    quantize_feature,
    quantize_target,
)

ROOT = Path(__file__).resolve().parents[1]


def test_quantizers_round_and_pass_non_finite_through():
    assert quantize_feature(49.123456789) == 49.1235
    assert quantize_feature(1e-12) == 0.0
    assert quantize_target(49.89565864659773, TARGET_HZ_DECIMALS) == 49.895658647
    assert quantize_target(3.140091341508, TARGET_TIME_DECIMALS) == 3.1401
    assert math.isnan(quantize_target(float("nan"), TARGET_TIME_DECIMALS))
    assert quantize_feature(float("inf")) == float("inf")


def test_shipped_labels_are_quantized():
    df = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
    for col, dec in (
        ("ground_truth_nadir", TARGET_HZ_DECIMALS),
        ("active_loss_mw", TARGET_HZ_DECIMALS),
        ("ground_truth_t_nadir", TARGET_TIME_DECIMALS),
        ("lead_time_s", TARGET_TIME_DECIMALS),
    ):
        vals = df[col].dropna()
        assert (vals.round(dec) - vals).abs().max() < 10.0 ** -(dec + 3), col
