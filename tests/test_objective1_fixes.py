"""Regression tests for scientific, evaluation, provenance, and configuration invariants."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_grouped_cv_uses_canonical_target_scaled_mlp_and_svr():
    from pmu_fsa.evaluation.grouped_cv import GroupedCVEvaluator
    from pmu_fsa.models.regressors import MLPNadirRegressor, SVRNadirRegressor

    ev = GroupedCVEvaluator(seed=42)
    regs = {k: m for k, _, m in ev._make_regressors(ridge_alpha=1.0, fold_seed=42)}
    assert isinstance(regs["mlp"], MLPNadirRegressor)
    assert isinstance(regs["svr"], SVRNadirRegressor)

    # Verify fitting MLPNadirRegressor wraps target scaling via TransformedTargetRegressor
    rng = np.random.default_rng(42)
    X = rng.normal(size=(40, 14))
    y = 49.5 + 0.1 * X[:, 0] - 0.05 * X[:, 1]
    regs["mlp"].fit(X, y)
    assert hasattr(regs["mlp"], "model_")
    assert type(regs["mlp"].model_).__name__ == "TransformedTargetRegressor"
    preds = regs["mlp"].predict(X)
    assert np.all(np.isfinite(preds))
    assert float(np.mean(np.abs(preds - y))) < 0.05


def test_noise_stress_grid_includes_1e4_and_rocof_reports_5pt_and_26pt():
    from pmu_fsa.evaluation.noise_stress import MeasurementNoiseBenchmark, RIDGE_NOISE_ALPHA_GRID

    assert 1e-4 in RIDGE_NOISE_ALPHA_GRID
    cmp = MeasurementNoiseBenchmark.compare_ols_vs_endpoint_rocof(noise_std=0.03, n_trials=60, seed=42)
    assert cmp["n_points_instantaneous"] == 5
    assert cmp["n_points_window"] == 26
    assert cmp["analytical_reduction_5pt_pct"] == pytest.approx(95.0, abs=1e-6)
    assert cmp["analytical_reduction_26pt_pct"] == pytest.approx(99.97, abs=0.01)
    assert 0.02 < cmp["variance_ratio_5pt"] < 0.10
    assert cmp["var_ols"] < cmp["var_ols_5pt"] < cmp["var_endpoint"]


def test_window_sensitivity_supports_calibrated_ridge_and_train_val_pool():
    from pmu_fsa.evaluation.sensitivity import WindowSensitivityBenchmark

    rng = np.random.default_rng(42)
    ts = np.linspace(0.0, 5.0, 251)
    scenarios = []
    parts = ["train"] * 10 + ["val"] * 4 + ["test"] * 4
    for i, part in enumerate(parts):
        drop = 0.20 + 0.04 * i
        t_post = np.maximum(0.0, ts - 1.0)
        f_sys = 50.0 - drop * np.sin(np.minimum(t_post / 2.2, 1.0) * (np.pi / 2.0))
        f_bus = f_sys[:, None] + rng.normal(0.0, 1e-4, size=(len(ts), 39))
        v_ang = rng.normal(0.0, 0.05, size=(len(ts), 39))
        nadir = float(np.min(f_sys[ts >= 1.0]))
        t_nadir = float(ts[ts >= 1.0][int(np.argmin(f_sys[ts >= 1.0]))])
        scenarios.append({
            "timestamps": ts,
            "pmu_sys_frequency": f_sys,
            "bus_frequencies": f_bus,
            "voltage_magnitudes": np.ones_like(f_bus),
            "voltage_angles": v_ang,
            "metadata": {
                "scenario_id": f"scen_syn_{i:02d}",
                "partition": part,
                "ood_type": "id",
                "t_disturb": 1.0,
                "ground_truth_nadir": nadir,
                "ground_truth_t_nadir": t_nadir,
                "is_secure": int(nadir >= 49.50),
            },
        })

    bench = WindowSensitivityBenchmark(
        window_lengths=[0.5, 1.0],
        regressor_type="linear",
        classifier_type="calibrated_ridge",
        threshold=49.5,
        random_state=42,
        calibration_method="platt",
        use_train_val_pool=True,
    )
    res = bench.run(scenarios)
    assert len(res["results"]) == 2
    assert all(np.isfinite(r["mae"]) and np.isfinite(r["brier_score"]) for r in res["results"])


def test_detect_cpu_brand_never_unknown():
    from pmu_fsa.evaluation.latency import detect_cpu_brand

    brand = detect_cpu_brand()
    assert isinstance(brand, str) and brand.strip() != ""
    assert brand.strip().lower() != "unknown"


def test_build_summary_prefers_manifest_check15_over_stale_raw_sim(tmp_path: Path):
    import build_summary as bs

    # Create a fake stale raw_sim directory with 999 saturated files (should be ignored!)
    stale_dir = tmp_path / "raw_sim"
    stale_dir.mkdir()
    np.savez(stale_dir / "scen_fake.npz", generator_powers=np.zeros((5, 10)), metadata=json.dumps({"any_unit_saturated": True}))

    manifest = {
        "checks": {
            "15_turbine_limits_and_nadir_arrest": {
                "passed": True,
                "saturated_scenario_count": 272,
                "max_pm_excess_pu": 0.007944,
            }
        }
    }
    sat_count, max_ex = bs._scan_raw_sim_saturation(stale_dir, manifest)
    assert sat_count == 272
    assert max_ex == pytest.approx(0.007944, abs=1e-6)


def test_experiment_config_loads_all_default_yaml_keys_without_warning():
    from pmu_fsa.pipeline.run_experiments import ExperimentConfig

    cfg_path = PROJECT_ROOT / "configs" / "default_50hz.yaml"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = ExperimentConfig.from_file(cfg_path)
    unknown_warns = [w for w in caught if "Unrecognized" in str(w.message)]
    assert not unknown_warns, f"Unexpected unrecognized config key warnings: {unknown_warns}"
    assert cfg.manifest_file == "data/manifest.json"
    assert cfg.dataset_report_file == "results/dataset_quality_report.md"
    assert cfg.calibration == "platt"
    assert cfg.train_ratio == pytest.approx(0.55)
    assert cfg.val_ratio == pytest.approx(0.25)
    assert cfg.test_ratio == pytest.approx(0.20)


def test_train_models_respects_requested_platt_calibration(tmp_path: Path):
    """train_models.py --calibration platt must save Platt as calibrated_gb.joblib even if Isotonic has lower val Brier."""
    import joblib
    import train_models as tm

    feat_npz = PROJECT_ROOT / "data" / "processed" / "features.npz"
    if not feat_npz.exists():
        pytest.skip("features.npz not present")

    out_models = tmp_path / "models"
    out_tables = tmp_path / "tables"
    rc = tm.main([
        "--features", str(feat_npz),
        "--models", "calibrated_gb", "calibrated_ridge",
        "--output-dir", str(out_models),
        "--tables-dir", str(out_tables),
        "--calibration", "platt",
        "--seed", "42",
        "--quiet",
    ])
    assert rc == 0
    cal_gb = joblib.load(out_models / "calibrated_gb.joblib")
    cal_ridge = joblib.load(out_models / "calibrated_ridge.joblib")
    assert getattr(cal_gb, "effective_method_", getattr(cal_gb, "method", None)) == "platt"
    assert getattr(cal_ridge, "effective_method_", getattr(cal_ridge, "method", None)) == "platt"
