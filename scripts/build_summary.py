#!/usr/bin/env python3
"""Build canonical results/summary.json single source of truth from pipeline artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

from pmu_fsa.evaluation.latency import detect_cpu_brand
from pmu_fsa.evaluation.noise_stress import MeasurementNoiseBenchmark
from pmu_fsa.models.calibration_metrics import compute_calibration_metrics
from pmu_fsa.pipeline.run_experiments import ExperimentConfig
from pmu_fsa.provenance import git_state, source_tree_sha256
from pmu_fsa.simulation.ieee39_data import GENERATOR_DATA, LOAD_DATA
from pmu_fsa.simulation.renewables import (
    DEFAULT_DISPLACED_BUSES,
    RenewablePenetrationConfig,
    compute_effective_inertias,
)


# Required CSV tables in results/tables/ and optional structurally-empty cells
# (cells that are legitimately blank due to cross-task or single-row metrics).
REQUIRED_TABLES: Tuple[str, ...] = (
    "nadir_regression.csv",
    "security_classification.csv",
    "calibration_comparison.csv",
    "partition_summary.csv",
    "dataset_composition.csv",
    "window_sensitivity.csv",
    "window_sensitivity_ood.csv",
    "window_sensitivity_ood_common.csv",
    "window_sensitivity_ridge.csv",
    "window_sensitivity_ridge_ood.csv",
    "ood_generalization.csv",
    "ood_generalization_ridge.csv",
    "ood_model_comparison.csv",
    "ood_regime_breakdown.csv",
    "statistical_tests_regression.csv",
    "statistical_tests_regression_ridge.csv",
    "statistical_tests_regression_ood.csv",
    "statistical_tests_classification.csv",
    "latency_profile.csv",
    "latency_stages.csv",
    "latency_model_comparison.csv",
    "latency_trials.csv",
    "measurement_noise.csv",
    "measurement_noise_ridge.csv",
    "threshold_sweep.csv",
    "frequency_threshold_sensitivity.csv",
    "feature_ablations.csv",
    "feature_importance.csv",
    "window_feature_importance.csv",
    "subgroup_performance.csv",
    "learning_curve.csv",
    "multiseed_stability.csv",
    "multiseed_rank_stability.csv",
    "reserve_adequacy_sweep.csv",
    "rating_basis_sensitivity.csv",
    "reserve_adequacy_models.csv",
    "measurement_noise_matched.csv",
    "threshold_sweep_safety.csv",
    "threshold_selection_validation.csv",
    "grouped_cv_summary.csv",
    "grouped_cv_folds.csv",
    "reliability_bins.csv",
    "coi_vs_pmu_gap.csv",
    "detection_delay_sweep.csv",
    "uncertainty_coverage.csv",
    "hyperparameter_tuning.csv",
)

# Columns that may legitimately contain empty/missing entries in specific CSV schemas
STRUCTURALLY_SPARSE_COLUMNS: Dict[str, Set[str]] = {
    "feature_ablations.csv": {"delta_id_mae_vs_50fps"},
    "multiseed_stability.csv": {
        "mae_mean",
        "mae_std",
        "rmse_mean",
        "rmse_std",
        "r2_mean",
        "f1_mean",
        "f1_std",
        "ece_mean",
        "ece_std",
    },
    "window_sensitivity.csv": {"excluded_scenario_ids"},
    "window_sensitivity_ood.csv": {"excluded_scenario_ids"},
    "window_sensitivity_ood_common.csv": {"excluded_scenario_ids"},
    "window_sensitivity_ridge.csv": {"excluded_scenario_ids"},
    "window_sensitivity_ridge_ood.csv": {"excluded_scenario_ids"},
    "grouped_cv_summary.csv": {
        "pooled_mae_hz",
        "fold_mae_mean_hz",
        "fold_mae_std_hz",
        "fold_mae_ci95_low_hz",
        "fold_mae_ci95_high_hz",
        "worst_fold_mae_hz",
        "pooled_rmse_hz",
        "pooled_r2",
        "pooled_bias_hz",
        "pooled_p95_ae_hz",
        "pooled_brier",
        "fold_brier_mean",
        "fold_brier_std",
        "fold_brier_ci95_low",
        "fold_brier_ci95_high",
        "worst_fold_brier",
        "pooled_ece",
        "pooled_f1",
        "pooled_fnr_insecure",
        "total_missed_insecure",
        "worst_fold_missed",
    },
    "grouped_cv_folds.csv": {
        "nested_ridge_alpha",
        "mae_hz",
        "rmse_hz",
        "r2",
        "brier",
        "ece",
        "f1",
        "missed_insecure",
    },
}

REGRESSOR_NAME_TO_KEY: Dict[str, str] = {
    "Constant Mean Baseline": "mean",
    "Physics SFR (Closed-Form)": "physics_sfr",
    "Poly Swing Surrogate": "analytical",
    "Analytical Swing-Equation Baseline": "analytical",
    "Ridge Linear Regression": "linear",
    "Decision Tree (CART)": "dt",
    "Random Forest": "rf",
    "Gradient Boosting (GBDT)": "gbdt",
    "HistGradientBoosting (sklearn)": "lgbm",
    "HistGradientBoosting": "lgbm",
    "GBDT (HGB)": "lgbm",
    "LightGBM (sklearn_hist_gbdt)": "lgbm",
    "LightGBM": "lgbm",
    "MLP Regressor": "mlp",
    "SVR (RBF)": "svr",
}

CLASSIFIER_NAME_TO_KEY: Dict[str, str] = {
    "Logistic Regression": "logistic_clf",
    "Decision Tree": "dt_clf",
    "Random Forest": "rf_clf",
    "Uncalibrated GBDT": "gbdt_clf",
    "HistGradientBoosting (sklearn)": "lgbm_clf",
    "HistGradientBoosting Classifier": "lgbm_clf",
    "LightGBM Classifier": "lgbm_clf",
    "Proposed Calibrated GBDT (Platt)": "calibrated_gb_platt",
    "Proposed Calibrated GBDT (Isotonic)": "calibrated_gb_iso",
    "Calibrated Ridge (Platt)": "calibrated_ridge_platt",
    "Calibrated Ridge (Isotonic)": "calibrated_ridge_iso",
}

OOD_REGIME_NAME_TO_KEY: Dict[str, str] = {
    "ID Held-Out Test": "id_test",
    "OOD-RES (40-50%)": "ood_res",
    "OOD-Load (0.70, 0.80)": "ood_load",
    "OOD-Combined (RES + Load)": "ood_combined",
    "OOD-All": "ood_all",
}

SUBGROUP_NAME_TO_KEY: Dict[str, str] = {
    "RES 10%": "res_10",
    "RES 20%": "res_20",
    "RES 30%": "res_30",
    "Small (<400 MW)": "outage_small",
    "Medium (400-700 MW)": "outage_medium",
    "Large (>700 MW)": "outage_large",
    "Load 0.90x": "load_0_90",
    "Load 1.00x": "load_1_00",
    "Load 1.10x": "load_1_10",
}


def _check_finite(val: float, context: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value ({val!r}) encountered at {context}")
    return 0.0 if fval == 0.0 else fval


def _read_checked_csv(tables_dir: Path, filename: str) -> pd.DataFrame:
    path = tables_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Required results table missing: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Required results table is empty: {path}")

    sparse_cols = STRUCTURALLY_SPARSE_COLUMNS.get(filename, set())
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            arr = series.to_numpy(dtype=float)
            if np.any(np.isinf(arr)):
                raise ValueError(f"Inf found in {path} column '{col}'")
            if col not in sparse_cols and np.any(np.isnan(arr)):
                raise ValueError(f"NaN found in {path} column '{col}'")
        else:
            for idx, item in enumerate(series):
                if isinstance(item, float) and (math.isnan(item) or math.isinf(item)):
                    if col not in sparse_cols:
                        raise ValueError(f"Missing/non-finite cell in {path} row {idx} col '{col}'")
                elif isinstance(item, str) and item.strip().lower() in {"nan", "inf", "-inf", "+inf"}:
                    raise ValueError(f"String NaN/Inf literal in {path} row {idx} col '{col}'")
    return df


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def _read_checked_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON artifact missing: {path}")
    text = path.read_text(encoding="utf-8")
    data = json.loads(text, parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _git_output(project_root: Path, args: List[str], default: str = "unknown") -> str:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return default


def _clean_cpu_label(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.replace("(R)", "").replace("(TM)", "")).strip()


def _detect_cpu_brand(project_root: Path) -> str:
    eval_md = project_root / "results" / "evaluation_report.md"
    if eval_md.exists():
        m = re.search(r"\*\*Hardware / OS\*\*:\s*`([^`]+)`", eval_md.read_text(encoding="utf-8"))
        if m:
            raw = _clean_cpu_label(m.group(1))
            if raw and raw.lower() != "unknown":
                return raw
    brand = _clean_cpu_label(detect_cpu_brand())
    if brand and brand.lower() != "unknown":
        return brand
    return f"{platform.system()} {platform.machine()} ({os.cpu_count() or 1}-core CPU)"


def _collect_test_counts(
    project_root: Path,
    test_count_override: Optional[int] = None,
    unit_test_count_override: Optional[int] = None,
    e2e_test_count_override: Optional[int] = None,
) -> Dict[str, int]:
    if test_count_override is not None:
        total = int(test_count_override)
        if total < 0:
            raise ValueError(f"test_count must be >= 0, got {total}")
        if unit_test_count_override is not None and e2e_test_count_override is not None:
            unit = int(unit_test_count_override)
            e2e = int(e2e_test_count_override)
        elif e2e_test_count_override is not None:
            e2e = int(e2e_test_count_override)
            unit = max(0, total - e2e)
        elif unit_test_count_override is not None:
            unit = int(unit_test_count_override)
            e2e = max(0, total - unit)
        else:
            e2e = 0
            unit = total
        return {"test_count": total, "unit_test_count": unit, "e2e_test_count": e2e}

    env = dict(os.environ)
    src_path = str(project_root / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    cmd = [sys.executable, "-m", "pytest", "tests/", "--collect-only", "-q"]
    res = subprocess.run(
        cmd,
        cwd=str(project_root),
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"pytest --collect-only failed (exit {res.returncode}):\n{res.stdout}\n{res.stderr}"
        )

    node_lines = [
        line.strip()
        for line in res.stdout.splitlines()
        if "::" in line and line.strip().startswith("tests/")
    ]
    total = len(node_lines)
    e2e = sum(1 for line in node_lines if line.startswith("tests/e2e/"))
    unit = total - e2e
    if total == 0:
        m = re.search(r"(\d+)\s+tests?\s+collected", res.stdout)
        if not m:
            raise RuntimeError(f"Could not parse test count from pytest output:\n{res.stdout}")
        total = int(m.group(1))
        unit = total
        e2e = 0
    return {"test_count": total, "unit_test_count": unit, "e2e_test_count": e2e}


def _rating_envelope(load_scale: float, reserve_margin: Optional[float]) -> Dict[str, Any]:
    """Pre-fault dispatch vs. nameplate at one load scale (no simulation: power flow only).

    rated_headroom_mw = sum_i (Pmax_i - Pm0_i) with Pmax_i = min((1+m)Pm0_i, S_i).
    n_minus_1_covered_within_rating is True when the other units' rated headroom is at least
    the largest unit's pre-fault output, i.e. a full trip of that unit can be replaced in MW.
    """
    import warnings as _w
    from pmu_fsa.simulation.dynamic_engine import DynamicSimulator

    with _w.catch_warnings():
        _w.simplefilter("ignore", UserWarning)
        sim = DynamicSimulator(load_scaling=float(load_scale), reserve_margin=reserve_margin)
    pm0 = np.abs(sim.Pm0) * 100.0
    head = (sim.Pmax - np.abs(sim.Pm0)) * 100.0
    i_big = int(np.argmax(pm0))
    head_excl = float(np.sum(head) - head[i_big])
    return {
        "load_scale": float(load_scale),
        "dispatch_mw": round(float(np.sum(pm0)), 1),
        "nameplate_total_mva": round(float(np.sum(sim.S_mva)), 1),
        "rated_headroom_mw": round(float(np.sum(head)), 1),
        "largest_unit_bus": int(sim.gen_buses[i_big]),
        "largest_unit_mw": round(float(pm0[i_big]), 1),
        "headroom_excl_largest_mw": round(head_excl, 1),
        "n_minus_1_covered_within_rating": bool(head_excl >= float(pm0[i_big]) - 1e-6),
        "units_over_rating": [int(b) for b in sim.pm0_over_rating_buses],
        "n_units_over_rating": len(sim.pm0_over_rating_buses),
    }


def _scan_raw_sim_saturation(raw_sim_dir: Path, manifest: Dict[str, Any]) -> Tuple[int, float]:
    check15 = manifest.get("checks", {}).get("15_turbine_limits_and_nadir_arrest", {})
    if not check15:
        raise ValueError("data/manifest.json is missing check '15_turbine_limits_and_nadir_arrest'")
    max_pm_excess = _check_finite(check15.get("max_pm_excess_pu", float("nan")), "manifest.check15.max_pm_excess_pu")

    # Prefer canonical tracked manifest Check 15 over potentially stale gitignored raw_sim/.
    if "saturated_scenario_count" in check15:
        return int(check15["saturated_scenario_count"]), max_pm_excess

    if raw_sim_dir.exists():
        sim_files = sorted(raw_sim_dir.glob("*.npz"))
        if not sim_files:
            raise FileNotFoundError(f"raw_sim_dir exists but has no .npz files: {raw_sim_dir}")
        manifest_ids = {str(r["scenario_id"]) for r in manifest.get("scenario_records", []) if "scenario_id" in r}
        sim_stems = {fp.stem for fp in sim_files}
        if manifest_ids and sim_stems != manifest_ids:
            raise ValueError(
                f"Stale raw_sim_dir {raw_sim_dir} does not match manifest scenario IDs "
                f"({len(sim_stems)} files vs {len(manifest_ids)} in manifest); regenerate simulations."
            )
        sat_count = 0
        for fp in sim_files:
            with np.load(fp, allow_pickle=True) as d:
                pm = np.asarray(d["generator_powers"], dtype=float)
                ts = np.asarray(d["timestamps"], dtype=float)
                meta_raw = d["metadata"].item()
                meta = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
                pmax_post = np.asarray(meta["Pmax_post_pu"], dtype=float)
                t_disturb = float(meta.get("t_disturb", 1.0))
                post_mask = ts >= (t_disturb - 1e-12)
                online = pmax_post > 0.0
                if np.any(pm[post_mask][:, online] >= pmax_post[online] - 1e-4):
                    sat_count += 1
        return sat_count, max_pm_excess

    raise FileNotFoundError(
        f"Cannot compute saturated_scenario_count: {raw_sim_dir} is missing and "
        "manifest check 15 does not record saturated_scenario_count."
    )


def _parse_ci_pair(ci_str: str, context: str) -> Tuple[float, float]:
    m = re.match(r"^\s*\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]\s*$", str(ci_str))
    if not m:
        raise ValueError(f"Malformed 95% CI string {ci_str!r} at {context}")
    return _check_finite(float(m.group(1)), f"{context}.low"), _check_finite(float(m.group(2)), f"{context}.high")


def _window_key(w: float) -> str:
    return f"w{w:.1f}".replace(".", "_")


def _parse_window_table(df: pd.DataFrame, table_label: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        w = _check_finite(row["window_obs"], f"{table_label}.window_obs")
        wk = _window_key(w)
        mae_hz = _check_finite(row["mae"], f"{table_label}.{wk}.mae")
        out[wk] = {
            "window_obs_s": w,
            "mae_hz": mae_hz,
            "mae_mhz": round(mae_hz * 1000.0, 4),
            "rmse_hz": _check_finite(row["rmse"], f"{table_label}.{wk}.rmse"),
            "bias_hz": _check_finite(row["bias"], f"{table_label}.{wk}.bias"),
            "median_ae_hz": _check_finite(row["median_ae"], f"{table_label}.{wk}.median_ae"),
            "p95_ae_hz": _check_finite(row["p95_ae"], f"{table_label}.{wk}.p95_ae"),
            "r2": _check_finite(row["r2"], f"{table_label}.{wk}.r2"),
            "f1": _check_finite(row["f1"], f"{table_label}.{wk}.f1"),
            "precision": _check_finite(row["precision"], f"{table_label}.{wk}.precision"),
            "recall": _check_finite(row["recall"], f"{table_label}.{wk}.recall"),
            "pr_auc": _check_finite(row["pr_auc"], f"{table_label}.{wk}.pr_auc"),
            "roc_auc": _check_finite(row["roc_auc"], f"{table_label}.{wk}.roc_auc"),
            "brier_score": _check_finite(row["brier_score"], f"{table_label}.{wk}.brier_score"),
            "ece": _check_finite(row["ece"], f"{table_label}.{wk}.ece"),
            "fnr_insecure": _check_finite(row["fnr_insecure"], f"{table_label}.{wk}.fnr_insecure"),
            "fpr_secure": _check_finite(row["fpr_secure"], f"{table_label}.{wk}.fpr_secure"),
            "missed_insecure_count": int(row["missed_insecure_count"]),
            "n_causal": int(row["n_causal"]),
            "n_excluded": int(row["n_excluded"]),
            "n_total": int(row["n_total"]),
            "causal_valid_ratio": _check_finite(row["causal_valid_ratio"], f"{table_label}.{wk}.causal_valid_ratio"),
            "t_lead_mean_s": _check_finite(row["t_lead"], f"{table_label}.{wk}.t_lead"),
            "t_lead_median_s": _check_finite(row["t_lead_median"], f"{table_label}.{wk}.t_lead_median"),
            "t_lead_min_s": _check_finite(row["t_lead_min"], f"{table_label}.{wk}.t_lead_min"),
        }
    return out


def _parse_stat_table(df: pd.DataFrame, table_label: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        base = str(row["baseline_model"]).strip()
        delta = _check_finite(row["delta_ref_minus_base"], f"{table_label}.{base}.delta")
        entry: Dict[str, Any] = {
            "reference_model": str(row["reference_model"]).strip(),
            "baseline_model": base,
            "n_paired": int(row["n_paired"]),
            "metric": str(row["metric"]).strip(),
            "reference_score": _check_finite(row["reference_score"], f"{table_label}.{base}.reference_score"),
            "baseline_score": _check_finite(row["baseline_score"], f"{table_label}.{base}.baseline_score"),
            "delta": delta,
            "ci95_low": _check_finite(row["ci95_low"], f"{table_label}.{base}.ci95_low"),
            "ci95_high": _check_finite(row["ci95_high"], f"{table_label}.{base}.ci95_high"),
            "p_perm": _check_finite(row["p_value_permutation"], f"{table_label}.{base}.p_perm"),
            "p_holm": _check_finite(row["p_holm_adjusted"], f"{table_label}.{base}.p_holm"),
            "p_boot": _check_finite(row["p_value_bootstrap"], f"{table_label}.{base}.p_boot"),
            "p_wilcoxon": _check_finite(row["p_value_wilcoxon"], f"{table_label}.{base}.p_wilcoxon"),
            "significant_unadjusted_005": bool(row["significant_unadjusted_005"]),
            "significant_holm_005": bool(row["significant_holm_005"]),
            "practical_significance": str(row["practical_significance"]),
        }
        # Display labels derived from the Holm flag so documents cannot mislabel significance.
        p_txt = format(entry["p_holm"], ".4f")
        entry["p_holm_label_md"] = f"**{p_txt}**" if entry["significant_holm_005"] else f"{p_txt} (n.s.)"
        entry["p_holm_label_star"] = f"{p_txt}*" if entry["significant_holm_005"] else f"{p_txt} (NS)"
        entry["p_holm_label_html"] = (
            f"<strong>{p_txt}</strong>" if entry["significant_holm_005"] else f"{p_txt} (n.s.)"
        )
        if entry["metric"] == "mae":
            entry["delta_mae_hz"] = delta
            entry["delta_mae_mhz"] = round(delta * 1000.0, 2)
            entry["reference_score_mhz"] = round(entry["reference_score"] * 1000.0, 2)
            entry["baseline_score_mhz"] = round(entry["baseline_score"] * 1000.0, 2)
        out[base] = entry
    return out


def _parse_noise_table(df: pd.DataFrame, table_label: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        std_hz = _check_finite(row["noise_std_hz"], f"{table_label}.noise_std_hz")
        std_mhz = int(round(std_hz * 1000.0))
        key = f"s{std_mhz}"
        mae_hz = _check_finite(row["mae"], f"{table_label}.{key}.mae")
        out[key] = {
            "noise_std_hz": std_hz,
            "noise_std_mhz": std_mhz,
            "mae_hz": mae_hz,
            "mae_mhz": round(mae_hz * 1000.0, 4),
            "rmse_hz": _check_finite(row["rmse"], f"{table_label}.{key}.rmse"),
            "bias_hz": _check_finite(row["bias"], f"{table_label}.{key}.bias"),
            "median_ae_hz": _check_finite(row["median_ae"], f"{table_label}.{key}.median_ae"),
            "p95_ae_hz": _check_finite(row["p95_ae"], f"{table_label}.{key}.p95_ae"),
            "r2": _check_finite(row["r2"], f"{table_label}.{key}.r2"),
            "f1": _check_finite(row["f1"], f"{table_label}.{key}.f1"),
            "precision": _check_finite(row["precision"], f"{table_label}.{key}.precision"),
            "recall": _check_finite(row["recall"], f"{table_label}.{key}.recall"),
            "brier_score": _check_finite(row["brier_score"], f"{table_label}.{key}.brier_score"),
            "ece": _check_finite(row["ece"], f"{table_label}.{key}.ece"),
            "fnr_insecure": _check_finite(row["fnr_insecure"], f"{table_label}.{key}.fnr_insecure"),
            "missed_insecure_count": int(round(float(row["missed_insecure_count"]))),
            "prob_stability_mad": _check_finite(row["prob_stability_mad"], f"{table_label}.{key}.prob_stability_mad"),
        }
    return out


def _compute_model_diagnostics(
    features_npz_path: Path,
    models_dir: Path,
    threshold_hz: float,
) -> Dict[str, Any]:
    """Compute exact P99/max regression error, confusion matrices, interval coverage, and 532 held-out calibration."""
    if not features_npz_path.exists():
        raise FileNotFoundError(f"Required features archive missing: {features_npz_path}")

    with np.load(features_npz_path, allow_pickle=True) as d:
        X = np.asarray(d["X"], dtype=float)
        y_nadir = np.asarray(d["y_nadir"], dtype=float)
        y_sec = (
            np.asarray(d["y_secure"], dtype=int)
            if "y_secure" in d
            else (y_nadir >= threshold_hz).astype(int)
        )
        partitions = np.asarray(d["partitions"], dtype=str)
        ood_types = np.asarray(d["ood_types"], dtype=str)
        feat_names = [str(f) for f in d["feature_names"]]

    if np.any(~np.isfinite(X)) or np.any(~np.isfinite(y_nadir)):
        raise ValueError(f"Non-finite values detected in {features_npz_path}")

    X_df = pd.DataFrame(X, columns=feat_names)
    train_mask = partitions == "train"
    test_mask = partitions == "test"
    ood_mask = partitions == "ood_test"
    held_mask = test_mask | ood_mask

    clean_feature_rank = int(np.linalg.matrix_rank(X[train_mask]))

    # Regression tail diagnostics (P99 & max absolute error) on ID test
    reg_tail: Dict[str, Dict[str, float]] = {}
    X_test_df = X_df.loc[test_mask]
    y_test = y_nadir[test_mask]
    for rk in ("mean", "physics_sfr", "analytical", "linear", "dt", "rf", "gbdt", "lgbm", "mlp", "svr"):
        fp = models_dir / f"{rk}.joblib"
        if not fp.exists():
            if rk in ("mlp", "svr"):
                continue
            raise FileNotFoundError(f"Required regressor model missing: {fp}")
        model = joblib.load(fp)
        preds = np.asarray(model.predict(X_test_df), dtype=float).ravel()
        abs_err = np.abs(y_test - preds)
        reg_tail[rk] = {
            "test_p99_ae_hz": round(_check_finite(float(np.percentile(abs_err, 99)), f"reg_tail.{rk}.p99"), 6),
            "test_max_ae_hz": round(_check_finite(float(np.max(abs_err)), f"reg_tail.{rk}.max"), 6),
        }

    # Classification confusion counts & legacy MCE on ID test
    clf_conf: Dict[str, Dict[str, Any]] = {}
    y_test_sec = y_sec[test_mask]
    for ck in (
        "logistic_clf",
        "dt_clf",
        "rf_clf",
        "gbdt_clf",
        "lgbm_clf",
        "calibrated_gb_platt",
        "calibrated_gb_iso",
        "calibrated_ridge_platt",
        "calibrated_ridge_iso",
    ):
        fp = models_dir / f"{ck}.joblib"
        if not fp.exists():
            raise FileNotFoundError(f"Required classifier model missing: {fp}")
        clf = joblib.load(fp)
        probs = np.asarray(clf.predict_proba(X_test_df)[:, 1], dtype=float).ravel()
        yhat = (probs >= 0.5).astype(int)
        tp = int(np.sum((y_test_sec == 1) & (yhat == 1)))
        tn = int(np.sum((y_test_sec == 0) & (yhat == 0)))
        fp_c = int(np.sum((y_test_sec == 0) & (yhat == 1)))
        fn_c = int(np.sum((y_test_sec == 1) & (yhat == 0)))
        cm_te = compute_calibration_metrics(y_test_sec, probs, n_bins=10, threshold=threshold_hz)
        clf_conf[ck] = {
            "tp": tp,
            "tn": tn,
            "fp": fp_c,
            "fn": fn_c,
            "missed_insecure": fp_c,
            "false_alarms": fn_c,
            "mce": round(_check_finite(cm_te["mce"], f"clf_conf.{ck}.mce"), 4),
        }

    # 95% prediction interval coverage & widths per regime from calibrated_gb_platt
    cal_platt = joblib.load(models_dir / "calibrated_gb_platt.joblib")
    cal_iso = joblib.load(models_dir / "calibrated_gb_iso.joblib")
    cal_ridge_platt = joblib.load(models_dir / "calibrated_ridge_platt.joblib")
    cal_ridge_iso = joblib.load(models_dir / "calibrated_ridge_iso.joblib")
    gbdt_clf = joblib.load(models_dir / "gbdt_clf.joblib")

    regime_masks = {
        "id_test": test_mask,
        "ood_all": ood_mask,
        "ood_res": ood_types == "ood_res",
        "ood_load": ood_types == "ood_load",
        "ood_combined": ood_types == "ood_combined",
    }
    interval_regimes: Dict[str, Dict[str, Any]] = {}
    id_width_ref: Optional[float] = None
    for rname, rmask in regime_masks.items():
        _, lo, hi = cal_platt.predict_nadir_intervals(X_df.loc[rmask], confidence_level=0.95)
        lo = np.asarray(lo, dtype=float).ravel()
        hi = np.asarray(hi, dtype=float).ravel()
        y_sub = y_nadir[rmask]
        cov = _check_finite(float(np.mean((y_sub >= lo) & (y_sub <= hi))), f"intervals.{rname}.cov")
        width = _check_finite(float(np.mean(hi - lo)), f"intervals.{rname}.width")
        if rname == "id_test":
            id_width_ref = width
        interval_regimes[rname] = {
            "n": int(np.sum(rmask)),
            "coverage": round(cov, 6),
            "coverage_pct": round(cov * 100.0, 2),
            "mean_width_hz": round(width, 4),
        }

    assert id_width_ref is not None and id_width_ref > 0.0
    for rname, rec in interval_regimes.items():
        pct_change = ((rec["mean_width_hz"] - id_width_ref) / id_width_ref) * 100.0
        rec["width_change_vs_id_pct"] = round(pct_change, 1) + 0.0

    # Pooled held-out (test + ood_test, N=532) calibration metrics (matches Fig 08)
    X_held_df = X_df.loc[held_mask]
    y_held_sec = y_sec[held_mask]
    heldout_all: Dict[str, Any] = {"n": int(np.sum(held_mask))}
    for cname, cobj in (
        ("gbdt_clf", gbdt_clf),
        ("calibrated_gb_platt", cal_platt),
        ("calibrated_gb_iso", cal_iso),
        ("calibrated_ridge_platt", cal_ridge_platt),
        ("calibrated_ridge_iso", cal_ridge_iso),
    ):
        probs_h = np.asarray(cobj.predict_proba(X_held_df)[:, 1], dtype=float).ravel()
        cm = compute_calibration_metrics(y_held_sec, probs_h, n_bins=10, threshold=threshold_hz)
        heldout_all[cname] = {
            "brier": round(_check_finite(cm["brier_score"], f"heldout.{cname}.brier"), 4),
            "ece": round(_check_finite(cm["ece"], f"heldout.{cname}.ece"), 4),
            "mce": round(_check_finite(cm["mce"], f"heldout.{cname}.mce"), 4),
        }

    return {
        "clean_feature_rank": clean_feature_rank,
        "reg_tail": reg_tail,
        "clf_conf": clf_conf,
        "interval_regimes": interval_regimes,
        "heldout_all": heldout_all,
    }


def _parse_multiseed_rank_spearman(project_root: Path) -> float:
    eval_md = project_root / "results" / "evaluation_report.md"
    if eval_md.exists():
        m = re.search(r"multi-seed rank Spearman\s*=\s*`([-+0-9.]+)`", eval_md.read_text(encoding="utf-8"))
        if m:
            return _check_finite(float(m.group(1)), "evaluation_report.multiseed_rank_spearman")
    raise FileNotFoundError(
        f"Could not read multi-seed rank Spearman from {eval_md}; run scripts/evaluate_all.py first."
    )


def validate_summary(obj: Any, path: str = "summary") -> None:
    """Recursively verify summary contains no NaN, Inf, or None values."""
    if obj is None:
        raise ValueError(f"Null/None value forbidden in summary at '{path}'")
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite float ({obj!r}) forbidden in summary at '{path}'")
        return
    if isinstance(obj, str):
        return
    if isinstance(obj, dict):
        if not obj:
            raise ValueError(f"Empty mapping at '{path}'")
        for k, v in obj.items():
            validate_summary(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            validate_summary(v, f"{path}[{i}]")
        return
    raise TypeError(f"Unsupported non-JSON type {type(obj).__name__} at '{path}'")


def build_summary(
    project_root: Path = PROJECT_ROOT,
    config_path: Optional[Path] = None,
    test_count: Optional[int] = None,
    unit_test_count: Optional[int] = None,
    e2e_test_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Aggregate all generated manifests, CSV tables, and live artifact counts into one dict."""
    project_root = Path(project_root).resolve()
    cfg_path = Path(config_path) if config_path is not None else (project_root / "configs" / "default_50hz.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Required config file missing: {cfg_path}")
    cfg = ExperimentConfig.from_file(cfg_path)

    tables_dir = project_root / cfg.tables_dir
    figures_dir = project_root / cfg.figures_dir
    models_dir = project_root / cfg.models_dir
    manifest_path = project_root / getattr(cfg, "manifest_file", "data/manifest.json")
    raw_sim_dir = project_root / cfg.raw_sim_dir
    features_npz_path = project_root / cfg.processed_data_dir / "features.npz"

    manifest = _read_checked_json(manifest_path)
    training_metrics_path = models_dir / "training_metrics.json"
    training_metrics = _read_checked_json(training_metrics_path)
    model_manifest_path = models_dir / "model_manifest.json"
    if model_manifest_path.exists():
        extra_model_meta = _read_checked_json(model_manifest_path)
    else:
        extra_model_meta = {}

    # Load and strictly validate every required CSV table
    tables: Dict[str, pd.DataFrame] = {
        name: _read_checked_csv(tables_dir, name) for name in REQUIRED_TABLES
    }

    # --- 1. Environment ---
    h39_s = 500.0 if cfg.macro_intertie else 42.0
    gen_data_regional = [
        {**g, "H": h39_s if g["bus"] == 39 else float(g["H"])} for g in GENERATOR_DATA
    ]
    h_tot_base_s = round(sum(float(g["H"]) for g in gen_data_regional), 1)
    h_tot_ren10_s = round(
        sum(compute_effective_inertias(gen_data_regional, RenewablePenetrationConfig(p_ren=0.10)).values()),
        1,
    )
    h_tot_ren50_s = round(
        sum(compute_effective_inertias(gen_data_regional, RenewablePenetrationConfig(p_ren=0.50)).values()),
        1,
    )

    sim_cfg = manifest.get("simulation_config", {})
    reserve_margin_val = cfg.reserve_margin
    if reserve_margin_val is None:
        reserve_margin_out: Any = "unlimited"
        reserve_margin_pct: Any = "unlimited"
    else:
        reserve_margin_out = round(_check_finite(float(reserve_margin_val), "config.reserve_margin"), 4)
        reserve_margin_pct = round(reserve_margin_out * 100.0, 1)

    environment: Dict[str, Any] = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "matplotlib_version": matplotlib.__version__,
        "joblib_version": joblib.__version__,
        "platform": platform.platform(),
        "cpu_brand": _detect_cpu_brand(project_root),
        "git_commit_short": _git_output(project_root, ["rev-parse", "--short", "HEAD"]),
        "git_commit_full": _git_output(project_root, ["rev-parse", "HEAD"]),
        "git_branch": _git_output(project_root, ["rev-parse", "--abbrev-ref", "HEAD"]),
        "git_source_dirty": git_state(project_root)["git_source_dirty"],
        "source_tree_sha256": source_tree_sha256(project_root),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reserve_margin": reserve_margin_out,
        "reserve_margin_pct": reserve_margin_pct,
        "nominal_freq_hz": round(_check_finite(float(cfg.f_nominal), "config.f_nominal"), 4),
        "security_threshold_hz": round(_check_finite(float(cfg.security_threshold_hz), "config.security_threshold_hz"), 4),
        "pmu_fps": int(cfg.fps),
        "t_disturb_s": round(_check_finite(float(cfg.t_disturb), "config.t_disturb"), 4),
        "t_sim_s": round(_check_finite(float(cfg.t_max), "config.t_max"), 4),
        "t_obs_primary_s": round(_check_finite(float(cfg.t_obs), "config.t_obs"), 4),
        "seed": int(cfg.seed),
        "h39_s": round(h39_s, 1),
        "h_tot_base_s": h_tot_base_s,
        "h_tot_ren10_s": h_tot_ren10_s,
        "h_tot_ren50_s": h_tot_ren50_s,
        "governor_droop_r_pu": round(float(sim_cfg.get("synchronous_governor_droop_r_pu", 0.05)), 4),
        "governor_tg_s": round(float(sim_cfg.get("synchronous_governor_tg_s", 4.2)), 2),
    }

    # --- 2. Dataset ---
    checks = manifest["checks"]
    checks_total = len(checks)
    checks_passed = sum(1 for c in checks.values() if bool(c.get("passed", False)))
    sat_count, max_pm_excess_pu = _scan_raw_sim_saturation(raw_sim_dir, manifest)
    check14 = checks["14_pre_nadir_causality_audit"]
    check15 = checks["15_turbine_limits_and_nadir_arrest"]

    lead_time_all: Dict[str, Dict[str, Any]] = {}
    for w_str, w_rec in check14["windows"].items():
        w_float = float(w_str.rstrip("s"))
        wk = _window_key(w_float)
        n_tot_w = int(w_rec["n_total"])
        n_caus_w = int(w_rec["n_causal"])
        lead_time_all[wk] = {
            "window_obs_s": w_float,
            "n_total": n_tot_w,
            "n_causal": n_caus_w,
            "n_violating": int(w_rec["n_violating"]),
            "causal_pct": round(100.0 * n_caus_w / max(1, n_tot_w), 2),
            "mean_s": _check_finite(w_rec["mean_lead_time_s"], f"manifest.check14.{wk}.mean_lead_time_s"),
            "median_s": _check_finite(w_rec["median_lead_time_s"], f"manifest.check14.{wk}.median_lead_time_s"),
            "min_s": _check_finite(w_rec["min_lead_time_s"], f"manifest.check14.{wk}.min_lead_time_s"),
            "max_s": _check_finite(w_rec["max_lead_time_s"], f"manifest.check14.{wk}.max_lead_time_s"),
        }

    # Partition & split stats from partition_summary.csv + dataset_composition.csv + manifest
    df_part = tables["partition_summary.csv"]
    df_comp = tables["dataset_composition.csv"]
    comp_by_part = {str(r["Partition"]).strip(): r for _, r in df_comp.iterrows()}

    part_row_map: Dict[str, pd.Series] = {}
    for _, row in df_part.iterrows():
        p_val = str(row["Partition"]).strip()
        r_val = str(row["Regime"]).strip()
        if p_val in ("train", "val", "test"):
            part_row_map[p_val] = row
        elif r_val in ("ood_res", "ood_load", "ood_combined"):
            part_row_map[r_val] = row
        elif r_val == "all_ood":
            part_row_map["ood_all"] = row
        elif p_val == "total":
            part_row_map["total"] = row

    scenario_records = manifest.get("scenario_records", [])
    if not scenario_records:
        raise ValueError("data/manifest.json missing scenario_records")

    def _split_stats_from_records(recs: List[Dict[str, Any]], total_n: int) -> Dict[str, Any]:
        if not recs:
            raise ValueError("Empty scenario subset when computing split statistics")
        nadirs = np.array([float(r["ground_truth_nadir_hz"]) for r in recs], dtype=float)
        tnadirs = np.array([float(r["ground_truth_t_nadir_s"]) for r in recs], dtype=float)
        t0s = np.array([float(r.get("t_disturb_s", 1.0)) for r in recs], dtype=float)
        sec = int(sum(1 for r in recs if int(r["is_secure"]) == 1))
        n_s = len(recs)
        insec = n_s - sec
        return {
            "count": n_s,
            "share_pct": round(100.0 * n_s / max(1, total_n), 2),
            "secure_count": sec,
            "insecure_count": insec,
            "secure_pct": round(100.0 * sec / max(1, n_s), 1),
            "insecure_pct": round(100.0 * insec / max(1, n_s), 1),
            "mean_nadir_hz": round(float(np.mean(nadirs)), 4),
            "min_nadir_hz": round(float(np.min(nadirs)), 4),
            "median_nadir_hz": round(float(np.median(nadirs)), 4),
            "max_nadir_hz": round(float(np.max(nadirs)), 4),
            "mean_lead_time_1s": round(float(np.mean(tnadirs - (t0s + 1.0))), 4),
        }

    total_scenarios = int(manifest["total_scenarios"])
    splits: Dict[str, Dict[str, Any]] = {}
    for s_key in ("train", "val", "test", "ood_res", "ood_load", "ood_combined", "ood_all", "total"):
        row = part_row_map[s_key]
        n_s = int(row["N_Scenarios"])
        sec = int(row["Secure_Count"])
        insec = int(row["Insecure_Count"])
        # Derive exact max/median nadir from scenario_records / dataset_composition
        if s_key in ("train", "val", "test"):
            sub_recs = [r for r in scenario_records if r["partition"] == s_key]
        elif s_key in ("ood_res", "ood_load", "ood_combined"):
            sub_recs = [r for r in scenario_records if r["ood_type"] == s_key]
        elif s_key == "ood_all":
            sub_recs = [r for r in scenario_records if r["partition"] == "ood_test"]
        else:
            sub_recs = list(scenario_records)
        sub_nadirs = np.array([float(r["ground_truth_nadir_hz"]) for r in sub_recs], dtype=float)
        splits[s_key] = {
            "count": n_s,
            "share_pct": round(_check_finite(row["Share_Pct"], f"splits.{s_key}.Share_Pct"), 2),
            "secure_count": sec,
            "insecure_count": insec,
            "secure_pct": round(100.0 * sec / max(1, n_s), 1),
            "insecure_pct": round(100.0 * insec / max(1, n_s), 1),
            "mean_nadir_hz": round(_check_finite(row["Mean_Nadir_Hz"], f"splits.{s_key}.Mean_Nadir_Hz"), 4),
            "min_nadir_hz": round(_check_finite(row["Min_Nadir_Hz"], f"splits.{s_key}.Min_Nadir_Hz"), 4),
            "median_nadir_hz": round(float(np.median(sub_nadirs)), 4),
            "max_nadir_hz": round(float(np.max(sub_nadirs)), 4),
            "mean_lead_time_1s": round(_check_finite(row["Mean_Lead_Time_1s"], f"splits.{s_key}.Mean_Lead_Time_1s"), 4),
        }
        # Cross-verify against dataset_composition.csv for primary partition rows
        comp_key = "ood_test" if s_key == "ood_all" else s_key
        if comp_key in comp_by_part:
            assert int(comp_by_part[comp_key]["N_Scenarios"]) == n_s

    splits["train_val"] = _split_stats_from_records(
        [r for r in scenario_records if r["partition"] in ("train", "val")],
        total_scenarios,
    )
    splits["id"] = _split_stats_from_records(
        [r for r in scenario_records if r["ood_type"] == "id"],
        total_scenarios,
    )

    nadir_dist = manifest["nadir_distribution"]
    t_disturb = float(cfg.t_disturb)
    t_nadir_min = _check_finite(nadir_dist["t_nadir_min_s"], "manifest.nadir_distribution.t_nadir_min_s")
    t_nadir_med = _check_finite(nadir_dist["t_nadir_median_s"], "manifest.nadir_distribution.t_nadir_median_s")
    t_nadir_max = _check_finite(nadir_dist["t_nadir_max_s"], "manifest.nadir_distribution.t_nadir_max_s")

    active_losses = [float(r["active_loss_mw"]) for r in scenario_records]
    p_ren_by_req: Dict[str, float] = {}
    p_ren_pct_by_req: Dict[str, float] = {}
    for r in scenario_records:
        req_pct = int(round(float(r["p_ren_requested"]) * 100.0))
        rk = f"ren{req_pct}"
        if rk not in p_ren_by_req:
            val = float(r["p_ren_realized"])
            p_ren_by_req[rk] = round(val, 5)
            p_ren_pct_by_req[rk] = round(val * 100.0, 2)
    p_ren_realized_vals = sorted(p_ren_by_req.values())
    fig03_recs = [r for r in scenario_records if r["scenario_id"] == "scen_gen32_loss650_ren10_ld100_000"]
    fig03_t_nadir = float(fig03_recs[0]["ground_truth_t_nadir_s"]) if fig03_recs else t_nadir_med

    base_gen_mw = round(sum(float(g["P_mw"]) for g in GENERATOR_DATA), 1)
    base_load_mw = round(sum(float(p) for p, _ in LOAD_DATA.values()), 1)
    base_load_mvar = round(sum(float(q) for _, q in LOAD_DATA.values()), 1)
    displaced_gen_mw = round(sum(float(g["P_mw"]) for g in GENERATOR_DATA if g["bus"] in DEFAULT_DISPLACED_BUSES), 1)

    # Quantify ID test interpolation overlap with train+val (same gen, loss_fraction, RES & +-0.10x load)
    tv_tuples = {
        (
            int(r["disturbed_gen"]),
            round(float(r["loss_fraction"]), 2),
            int(round(float(r["p_ren_requested"]) * 100.0)),
            int(round(float(r["load_scale"]) * 100.0)),
        )
        for r in scenario_records
        if r["partition"] in ("train", "val")
    }
    te_tuples = [
        (
            int(r["disturbed_gen"]),
            round(float(r["loss_fraction"]), 2),
            int(round(float(r["p_ren_requested"]) * 100.0)),
            int(round(float(r["load_scale"]) * 100.0)),
        )
        for r in scenario_records
        if r["partition"] == "test"
    ]
    id_test_same_gen_loss_count = sum(
        1 for (g, lf, _, _) in te_tuples if any(g2 == g and lf2 == lf for (g2, lf2, _, _) in tv_tuples)
    )
    id_test_adj_load_neighbor_count = sum(
        1
        for (g, lf, ren, ld) in te_tuples
        if any(g2 == g and lf2 == lf and ren2 == ren and abs(ld2 - ld) == 10 for (g2, lf2, ren2, ld2) in tv_tuples)
    )
    id_test_adj_load_neighbor_pct = round(100.0 * id_test_adj_load_neighbor_count / max(1, len(te_tuples)), 1)

    dataset: Dict[str, Any] = {
        "total": total_scenarios,
        "id": int(manifest["ood_type_counts"]["id"]),
        "ood": int(manifest["partition_counts"]["ood_test"]),
        "heldout_total": int(manifest["partition_counts"]["test"]) + int(manifest["partition_counts"]["ood_test"]),
        "id_test_same_gen_loss_count": int(id_test_same_gen_loss_count),
        "id_test_adj_load_neighbor_count": int(id_test_adj_load_neighbor_count),
        "id_test_adj_load_neighbor_pct": float(id_test_adj_load_neighbor_pct),
        "n_features": int(manifest["processed_files"]["features.npz"]["n_features"]),
        "base_gen_mw": base_gen_mw,
        "base_load_mw": base_load_mw,
        "base_load_mvar": base_load_mvar,
        "displaced_gen_mw": displaced_gen_mw,
        "active_loss_min_mw": round(min(active_losses), 1),
        "active_loss_max_mw": round(max(active_losses), 1),
        "p_ren_realized_min_pct": round(min(p_ren_realized_vals) * 100.0, 2),
        "p_ren_realized_max_pct": round(max(p_ren_realized_vals) * 100.0, 2),
        "p_ren_realized_levels": p_ren_by_req,
        "p_ren_realized_levels_pct": p_ren_pct_by_req,
        "aggregate_sha256": str(manifest["dataset_aggregate_sha256"]),
        "validation_checks_passed": checks_passed,
        "validation_checks_total": checks_total,
        "all_checks_passed": bool(manifest["all_passed"]),
        "max_pm_excess_pu": max_pm_excess_pu,
        "max_pm_excess_tolerance_pu": float(check15["tolerance_pu"]),
        "max_pm_over_nameplate_mw": float(check15["max_pm_over_nameplate_mw"]),
        "nameplate_violations": int(check15["nameplate_violations"]),
        "turbine_limit_violations": int(check15["turbine_limit_violations"]),
        "non_arresting_count": int(check15["non_arresting_count"]),
        "saturated_scenario_count": int(sat_count),
        "check14_exclusions_t2_0s": int(check14["windows"]["2.0s"]["n_violating"]),
        "causal_count_t1_0s": int(check14["windows"]["1.0s"]["n_causal"]),
        "causal_pct_t1_0s": round(100.0 * int(check14["windows"]["1.0s"]["n_causal"]) / max(1, total_scenarios), 2),
        "causal_count_t2_0s": int(check14["windows"]["2.0s"]["n_causal"]),
        "causal_pct_t2_0s": round(100.0 * int(check14["windows"]["2.0s"]["n_causal"]) / max(1, total_scenarios), 2),
        "fig03_example_t_nadir_s": round(fig03_t_nadir, 2),
        "nadir": {
            "min_hz": round(_check_finite(nadir_dist["min_hz"], "dataset.nadir.min_hz"), 4),
            "max_hz": round(_check_finite(nadir_dist["max_hz"], "dataset.nadir.max_hz"), 4),
            "mean_hz": round(_check_finite(nadir_dist["mean_hz"], "dataset.nadir.mean_hz"), 4),
            "median_hz": round(_check_finite(nadir_dist["median_hz"], "dataset.nadir.median_hz"), 4),
        },
        "t_nadir": {
            "min_s": round(t_nadir_min, 2),
            "median_s": round(t_nadir_med, 2),
            "max_s": round(t_nadir_max, 2),
            "post_trip_min_s": round(t_nadir_min - t_disturb, 2),
            "post_trip_median_s": round(t_nadir_med - t_disturb, 2),
            "post_trip_max_s": round(t_nadir_max - t_disturb, 2),
        },
        "lead_time_all": lead_time_all,
        "splits": splits,
    }

    # --- 3. Model diagnostics from saved .joblib + features.npz ---
    diag = _compute_model_diagnostics(
        features_npz_path=features_npz_path,
        models_dir=models_dir,
        threshold_hz=float(cfg.security_threshold_hz),
    )

    # --- 4. Regression ---
    df_reg = tables["nadir_regression.csv"]
    val_reg_metrics = training_metrics.get("val_metrics", {}).get("regression", {})
    reg_models: Dict[str, Dict[str, Any]] = {}
    for _, row in df_reg.iterrows():
        disp = str(row["Model"]).strip()
        if disp not in REGRESSOR_NAME_TO_KEY:
            raise ValueError(f"Unmapped regressor display name in nadir_regression.csv: {disp!r}")
        key = REGRESSOR_NAME_TO_KEY[disp]
        val_mae = _check_finite(row["Val MAE (Hz)"], f"regression.{key}.Val MAE (Hz)")
        test_mae = _check_finite(row["MAE (Hz)"], f"regression.{key}.MAE (Hz)")
        test_rmse = _check_finite(row["RMSE (Hz)"], f"regression.{key}.RMSE (Hz)")
        test_p95 = _check_finite(row["P95 AE (Hz)"], f"regression.{key}.P95 AE (Hz)")
        ci_lo, ci_hi = _parse_ci_pair(row["95% Bootstrap CI (Hz)"], f"regression.{key}.ci95")
        vr = val_reg_metrics.get(key, {})
        reg_models[key] = {
            "display_name": disp,
            "val_mae_hz": val_mae,
            "val_mae_mhz": round(val_mae * 1000.0, 4),
            "val_rmse_hz": round(_check_finite(vr.get("rmse", test_rmse), f"regression.{key}.val_rmse"), 5),
            "val_r2": round(_check_finite(vr.get("r2", float(row["R2"])), f"regression.{key}.val_r2"), 5),
            "test_mae_hz": test_mae,
            "test_mae_mhz": round(test_mae * 1000.0, 4),
            "test_rmse_hz": test_rmse,
            "test_rmse_mhz": round(test_rmse * 1000.0, 4),
            "test_bias_hz": _check_finite(row["Bias (Hz)"], f"regression.{key}.Bias (Hz)"),
            "test_median_ae_hz": _check_finite(row["Median AE (Hz)"], f"regression.{key}.Median AE (Hz)"),
            "test_p95_ae_hz": test_p95,
            "test_p95_ae_mhz": round(test_p95 * 1000.0, 4),
            "test_p99_ae_hz": diag["reg_tail"][key]["test_p99_ae_hz"],
            "test_max_ae_hz": diag["reg_tail"][key]["test_max_ae_hz"],
            "test_r2": _check_finite(row["R2"], f"regression.{key}.R2"),
            "ci95_low_hz": ci_lo,
            "ci95_high_hz": ci_hi,
            "infer_ms": _check_finite(row["Inference (ms/scen)"], f"regression.{key}.infer_ms"),
        }

    win_gbdt_id = _parse_window_table(tables["window_sensitivity.csv"], "window_sensitivity")
    win_gbdt_ood = _parse_window_table(tables["window_sensitivity_ood.csv"], "window_sensitivity_ood")
    win_gbdt_ood_common = _parse_window_table(tables["window_sensitivity_ood_common.csv"], "window_sensitivity_ood_common")
    win_ridge_id = _parse_window_table(tables["window_sensitivity_ridge.csv"], "window_sensitivity_ridge")
    win_ridge_ood = _parse_window_table(tables["window_sensitivity_ridge_ood.csv"], "window_sensitivity_ridge_ood")

    gbdt_id_red = (
        (win_gbdt_id["w0_5"]["mae_hz"] - win_gbdt_id["w1_0"]["mae_hz"])
        / win_gbdt_id["w0_5"]["mae_hz"]
        * 100.0
    )
    gbdt_ood_red = (
        (win_gbdt_ood["w0_5"]["mae_hz"] - win_gbdt_ood["w1_0"]["mae_hz"])
        / win_gbdt_ood["w0_5"]["mae_hz"]
        * 100.0
    )

    subgroups: Dict[str, Dict[str, Any]] = {}
    for _, row in tables["subgroup_performance.csv"].iterrows():
        s_name = str(row["Subgroup"]).strip()
        if s_name not in SUBGROUP_NAME_TO_KEY:
            raise ValueError(f"Unmapped subgroup name: {s_name!r}")
        sk = SUBGROUP_NAME_TO_KEY[s_name]
        mae_hz = _check_finite(row["MAE_Hz"], f"subgroup.{sk}.MAE_Hz")
        subgroups[sk] = {
            "axis": str(row["Axis"]).strip(),
            "label": s_name,
            "n": int(row["N"]),
            "mae_hz": mae_hz,
            "mae_mhz": round(mae_hz * 1000.0, 4),
            "rmse_hz": _check_finite(row["RMSE_Hz"], f"subgroup.{sk}.RMSE_Hz"),
            "bias_hz": _check_finite(row["Bias_Hz"], f"subgroup.{sk}.Bias_Hz"),
            "f1": _check_finite(row["F1"], f"subgroup.{sk}.F1"),
            "fnr_insecure": _check_finite(row["FNR_insecure"], f"subgroup.{sk}.FNR_insecure"),
            "missed_insecure": int(row["Missed_Insecure"]),
            "brier": _check_finite(row["Brier"], f"subgroup.{sk}.Brier"),
            "ece": _check_finite(row["ECE"], f"subgroup.{sk}.ECE"),
        }

    learning_curve: Dict[str, Dict[str, Any]] = {}
    for _, row in tables["learning_curve.csv"].iterrows():
        frac = _check_finite(row["train_fraction"], "learning_curve.train_fraction")
        fk = f"f{int(round(frac * 100))}"
        learning_curve[fk] = {
            "train_fraction": frac,
            "n_train_samples": int(round(float(row["n_train_samples"]))),
            "mae_mean_hz": round(_check_finite(row["mae_mean"], f"learning_curve.{fk}.mae_mean"), 6),
            "mae_std_hz": round(_check_finite(row["mae_std"], f"learning_curve.{fk}.mae_std"), 6),
            "rmse_mean_hz": round(_check_finite(row["rmse_mean"], f"learning_curve.{fk}.rmse_mean"), 6),
            "r2_mean": round(_check_finite(row["r2_mean"], f"learning_curve.{fk}.r2_mean"), 6),
            "f1_mean": round(_check_finite(row["f1_mean"], f"learning_curve.{fk}.f1_mean"), 6),
            "brier_mean": round(_check_finite(row["brier_mean"], f"learning_curve.{fk}.brier_mean"), 6),
            "ece_mean": round(_check_finite(row["ece_mean"], f"learning_curve.{fk}.ece_mean"), 6),
        }

    multiseed: Dict[str, Dict[str, Any]] = {}
    for _, row in tables["multiseed_stability.csv"].iterrows():
        m_name = str(row["model"]).strip()
        entry: Dict[str, Any] = {"n_seeds": int(row["n_seeds"])}
        for col in ("mae_mean", "mae_std", "rmse_mean", "rmse_std", "r2_mean", "f1_mean", "f1_std", "ece_mean", "ece_std"):
            val = row[col]
            if not (isinstance(val, float) and math.isnan(val)) and pd.notna(val):
                entry[col] = round(_check_finite(float(val), f"multiseed.{m_name}.{col}"), 6)
        multiseed[m_name] = entry

    regression: Dict[str, Any] = {
        "val_selected_best_model": str(training_metrics.get("val_selected_best_regressor", "linear")),
        "models": reg_models,
        "windows": {
            "gbdt_id": win_gbdt_id,
            "gbdt_ood": win_gbdt_ood,
            "gbdt_ood_common": win_gbdt_ood_common,
            "ridge_id": win_ridge_id,
            "ridge_ood": win_ridge_ood,
            "gbdt_id_mae_reduction_0_5_to_1_0_pct": round(gbdt_id_red, 1),
            "gbdt_ood_mae_reduction_0_5_to_1_0_pct": round(gbdt_ood_red, 1),
        },
        "subgroups": subgroups,
        "learning_curve": learning_curve,
        "multiseed": multiseed,
    }

    # --- 5. Classification & Calibration ---
    df_clf = tables["security_classification.csv"]
    df_cal = tables["calibration_comparison.csv"]
    val_clf_metrics = training_metrics.get("val_metrics", {}).get("classification", {})
    test_clf_metrics = training_metrics.get("test_metrics", {}).get("classification", {})

    cal_comp_by_model: Dict[str, pd.Series] = {str(r["Model"]).strip(): r for _, r in df_cal.iterrows()}
    clf_models: Dict[str, Dict[str, Any]] = {}
    for _, row in df_clf.iterrows():
        disp = str(row["Model"]).strip()
        if disp not in CLASSIFIER_NAME_TO_KEY:
            raise ValueError(f"Unmapped classifier display name in security_classification.csv: {disp!r}")
        key = CLASSIFIER_NAME_TO_KEY[disp]
        vc = val_clf_metrics.get(key, {})
        tc = test_clf_metrics.get(key, {})
        conf = diag["clf_conf"][key]
        fnr_insec = _check_finite(row["FNR_insecure"], f"classification.{key}.FNR_insecure")
        fpr_sec = _check_finite(row["FPR_secure"], f"classification.{key}.FPR_secure")
        cal_row = cal_comp_by_model.get(disp)
        n_cal = int(cal_row["N_Cal"]) if cal_row is not None else int(tc.get("n_cal", 0))
        fallback_used = bool(cal_row["Fallback_Used"]) if cal_row is not None else bool(tc.get("fallback_used", False))

        entry = {
            "display_name": disp,
            "val_brier": _check_finite(row["Val Brier"], f"classification.{key}.Val Brier"),
            "val_ece": round(_check_finite(vc.get("ece", float(row["ECE"])), f"classification.{key}.val_ece"), 4),
            "brier": _check_finite(row["Brier"], f"classification.{key}.Brier"),
            "ece": _check_finite(row["ECE"], f"classification.{key}.ECE"),
            "mce": (
                _check_finite(row["MCE"], f"classification.{key}.MCE")
                if "MCE" in row.index
                else float(conf["mce"])
            ),
            "f1": _check_finite(row["F1"], f"classification.{key}.F1"),
            "precision": _check_finite(row["Precision"], f"classification.{key}.Precision"),
            "recall": _check_finite(row["Recall"], f"classification.{key}.Recall"),
            "fpr_secure": fpr_sec,
            "fpr_secure_pct": round(fpr_sec * 100.0, 2),
            "fnr_insecure": fnr_insec,
            "fnr_insecure_pct": round(fnr_insec * 100.0, 2),
            "missed_insecure": int(row["Missed_Insecure"]),
            "false_alarms": int(conf["false_alarms"]),
            "tp": int(conf["tp"]),
            "tn": int(conf["tn"]),
            "fp": int(conf["fp"]),
            "fn": int(conf["fn"]),
            "roc_auc": _check_finite(row["ROC-AUC"], f"classification.{key}.ROC-AUC"),
            "pr_auc": _check_finite(row["PR-AUC"], f"classification.{key}.PR-AUC"),
            "n_cal": n_cal,
            "effective_calibration": str(row["Effective_Calibration"]).strip(),
            "fallback_used": fallback_used,
        }
        if key in ("calibrated_gb_platt", "calibrated_ridge_platt"):
            platt_a = _check_finite(tc.get("platt_a", float("nan")), f"classification.{key}.platt_a")
            platt_b = _check_finite(tc.get("platt_b", float("nan")), f"classification.{key}.platt_b")
            entry["platt_a"] = round(platt_a, 4)
            entry["platt_b"] = round(platt_b, 4)
            entry["platt_midpoint_hz"] = round(-platt_b / platt_a, 4)
        if key in ("calibrated_gb_iso", "calibrated_ridge_iso"):
            entry["isotonic_knots"] = int(tc.get("isotonic_knots", 0))
        clf_models[key] = entry

    calibration_comparison: Dict[str, Dict[str, Any]] = {}
    for _, row in df_cal.iterrows():
        model_label = str(row["Model"]).strip()
        method_key = str(row["Calibration_Method"]).strip().lower()
        model_key = CLASSIFIER_NAME_TO_KEY.get(model_label, method_key)
        cal_entry = {
            "model": model_label,
            "calibration_method": method_key,
            "calibration_protocol": str(row["Calibration_Protocol"]).strip(),
            "n_cal": int(row["N_Cal"]),
            "val_brier": _check_finite(row["Val_Brier"], f"cal_comp.{model_key}.Val_Brier"),
            "val_ece": _check_finite(row["Val_ECE"], f"cal_comp.{model_key}.Val_ECE"),
            "test_brier": _check_finite(row["Test_Brier"], f"cal_comp.{model_key}.Test_Brier"),
            "test_ece": _check_finite(row["Test_ECE"], f"cal_comp.{model_key}.Test_ECE"),
            "test_f1": _check_finite(row["Test_F1"], f"cal_comp.{model_key}.Test_F1"),
            "test_fnr_insecure": _check_finite(row["Test_FNR_Insecure"], f"cal_comp.{model_key}.Test_FNR_Insecure"),
            "fallback_used": bool(row["Fallback_Used"]),
        }
        if "Test_MCE" in row.index:
            cal_entry["test_mce"] = _check_finite(row["Test_MCE"], f"cal_comp.{model_key}.Test_MCE")
        elif model_key in clf_models:
            cal_entry["test_mce"] = clf_models[model_key]["mce"]
        calibration_comparison[model_key] = cal_entry
        if model_key in ("gbdt_clf", "calibrated_gb_platt", "calibrated_gb_iso"):
            calibration_comparison[method_key] = dict(cal_entry)

    classification: Dict[str, Any] = {
        "val_selected_best_model": str(training_metrics.get("val_selected_best_classifier", "calibrated_gb_platt")),
        "n_cal": int(training_metrics.get("n_cal", splits["train_val"]["count"])),
        "models": clf_models,
        "calibration_comparison": calibration_comparison,
        "heldout_all": diag["heldout_all"],
    }

    # --- 6. OOD ---
    df_ood_reg = tables["ood_regime_breakdown.csv"]
    df_ood_cmp = tables["ood_model_comparison.csv"]
    cmp_by_regime = {str(r["Regime"]).strip(): r for _, r in df_ood_cmp.iterrows()}
    ood_regimes: Dict[str, Dict[str, Any]] = {}
    for _, row in df_ood_reg.iterrows():
        r_label = str(row["Regime"]).strip()
        if r_label not in OOD_REGIME_NAME_TO_KEY:
            raise ValueError(f"Unmapped OOD regime label: {r_label!r}")
        rk = OOD_REGIME_NAME_TO_KEY[r_label]
        crow = cmp_by_regime[r_label]
        gbdt_mae = _check_finite(row["MAE (Hz)"], f"ood.{rk}.gbdt_mae")
        gbdt_p95 = _check_finite(row["P95 AE (Hz)"], f"ood.{rk}.gbdt_p95")
        ridge_mae = _check_finite(crow["Validation_Selected_Ridge_MAE_Hz"], f"ood.{rk}.ridge_mae")
        f1_val = _check_finite(row["F1"], f"ood.{rk}.F1")
        fnr_val = _check_finite(row["FNR_insecure"], f"ood.{rk}.FNR_insecure")
        regime_rec: Dict[str, Any] = {
            "label": r_label,
            "n": int(row["N"]),
            "gbdt_mae_hz": gbdt_mae,
            "gbdt_mae_mhz": round(gbdt_mae * 1000.0, 4),
            "gbdt_rmse_hz": _check_finite(row["RMSE (Hz)"], f"ood.{rk}.gbdt_rmse"),
            "gbdt_bias_hz": _check_finite(row["Bias (Hz)"], f"ood.{rk}.gbdt_bias"),
            "gbdt_p95_ae_hz": gbdt_p95,
            "gbdt_p95_ae_mhz": round(gbdt_p95 * 1000.0, 4),
            "gbdt_r2": _check_finite(row["R2"], f"ood.{rk}.gbdt_r2"),
            "ridge_mae_hz": ridge_mae,
            "ridge_mae_mhz": round(ridge_mae * 1000.0, 4),
            "ridge_rmse_hz": _check_finite(crow["Validation_Selected_Ridge_RMSE_Hz"], f"ood.{rk}.ridge_rmse"),
            "ridge_r2": _check_finite(crow["Validation_Selected_Ridge_R2"], f"ood.{rk}.ridge_r2"),
            "f1": f1_val,
            "f1_pct": round(f1_val * 100.0, 1),
            "pr_auc": _check_finite(row["PR-AUC"], f"ood.{rk}.PR-AUC"),
            "brier": _check_finite(row["Brier"], f"ood.{rk}.Brier"),
            "ece": _check_finite(row["ECE"], f"ood.{rk}.ECE"),
            "fnr_insecure": fnr_val,
            "fnr_insecure_pct": round(fnr_val * 100.0, 2),
            "missed_insecure": int(row["Missed_Insecure"]),
            "interval_width_hz": _check_finite(row["Interval_Hz"], f"ood.{rk}.Interval_Hz"),
        }
        if "Physics_SFR_MAE_Hz" in crow.index:
            sfr_mae = _check_finite(crow["Physics_SFR_MAE_Hz"], f"ood.{rk}.physics_sfr_mae")
            regime_rec["physics_sfr_mae_hz"] = sfr_mae
            regime_rec["physics_sfr_mae_mhz"] = round(sfr_mae * 1000.0, 4)
            regime_rec["physics_sfr_rmse_hz"] = _check_finite(crow["Physics_SFR_RMSE_Hz"], f"ood.{rk}.physics_sfr_rmse")
            regime_rec["physics_sfr_r2"] = _check_finite(crow["Physics_SFR_R2"], f"ood.{rk}.physics_sfr_r2")
        if "Calibrated_Ridge_Platt_Brier" in crow.index:
            regime_rec["cal_ridge_platt_f1"] = _check_finite(crow["Calibrated_Ridge_Platt_F1"], f"ood.{rk}.cal_ridge_platt_f1")
            regime_rec["cal_ridge_platt_brier"] = _check_finite(crow["Calibrated_Ridge_Platt_Brier"], f"ood.{rk}.cal_ridge_platt_brier")
            regime_rec["cal_ridge_platt_ece"] = _check_finite(crow["Calibrated_Ridge_Platt_ECE"], f"ood.{rk}.cal_ridge_platt_ece")
            regime_rec["cal_ridge_platt_fnr_insecure"] = _check_finite(crow["Calibrated_Ridge_Platt_FNR_Insecure"], f"ood.{rk}.cal_ridge_platt_fnr")
            regime_rec["cal_ridge_platt_missed_insecure"] = int(crow["Calibrated_Ridge_Platt_Missed_Insecure"])
        if "Calibrated_Ridge_Iso_Brier" in crow.index:
            regime_rec["cal_ridge_iso_f1"] = _check_finite(crow["Calibrated_Ridge_Iso_F1"], f"ood.{rk}.cal_ridge_iso_f1")
            regime_rec["cal_ridge_iso_brier"] = _check_finite(crow["Calibrated_Ridge_Iso_Brier"], f"ood.{rk}.cal_ridge_iso_brier")
            regime_rec["cal_ridge_iso_ece"] = _check_finite(crow["Calibrated_Ridge_Iso_ECE"], f"ood.{rk}.cal_ridge_iso_ece")
            regime_rec["cal_ridge_iso_fnr_insecure"] = _check_finite(crow["Calibrated_Ridge_Iso_FNR_Insecure"], f"ood.{rk}.cal_ridge_iso_fnr")
            regime_rec["cal_ridge_iso_missed_insecure"] = int(crow["Calibrated_Ridge_Iso_Missed_Insecure"])
        ood_regimes[rk] = regime_rec

    def _parse_gap_df(df_g: pd.DataFrame, label: str) -> Dict[str, float]:
        out_g: Dict[str, float] = {}
        for _, r in df_g.iterrows():
            mk = str(r["Metric"]).strip().lower()
            out_g[f"{mk}_gap"] = _check_finite(r["Generalization Gap"], f"ood_gap.{label}.{mk}")
        return out_g

    ood_models_canonical: Dict[str, Dict[str, float]] = {}
    if "ood_all" in ood_regimes:
        ood_models_canonical["linear"] = {
            "ood_all_mae_hz": round(float(ood_regimes["ood_all"]["ridge_mae_hz"]), 4),
            "ood_all_mae_mhz": round(float(ood_regimes["ood_all"]["ridge_mae_mhz"]), 2),
        }
    for _, srow in tables["statistical_tests_regression_ood.csv"].iterrows():
        mk_ood = str(srow["baseline_model"]).strip()
        ood_mae_hz = _check_finite(srow["baseline_score"], f"ood.models.{mk_ood}.ood_all_mae_hz")
        ood_models_canonical[mk_ood] = {
            "ood_all_mae_hz": round(ood_mae_hz, 4),
            "ood_all_mae_mhz": round(ood_mae_hz * 1000.0, 2),
        }

    ood: Dict[str, Any] = {
        "regimes": ood_regimes,
        "models": ood_models_canonical,
        "gaps": {
            "gbdt": _parse_gap_df(tables["ood_generalization.csv"], "gbdt"),
            "ridge": _parse_gap_df(tables["ood_generalization_ridge.csv"], "ridge"),
        },
    }

    # --- 7. Statistics ---
    statistics: Dict[str, Any] = {
        "regression_vs_gbdt_id": _parse_stat_table(
            tables["statistical_tests_regression.csv"], "statistical_tests_regression"
        ),
        "regression_vs_ridge_id": _parse_stat_table(
            tables["statistical_tests_regression_ridge.csv"], "statistical_tests_regression_ridge"
        ),
        "regression_vs_ridge_ood": _parse_stat_table(
            tables["statistical_tests_regression_ood.csv"], "statistical_tests_regression_ood"
        ),
        "classification_vs_platt_id": _parse_stat_table(
            tables["statistical_tests_classification.csv"], "statistical_tests_classification"
        ),
    }

    # --- 8. Latency ---
    df_lat_prof = tables["latency_profile.csv"]
    df_lat_stages = tables["latency_stages.csv"]
    df_lat_trials = tables["latency_trials.csv"]
    df_lat_cmp = tables["latency_model_comparison.csv"]

    lp = df_lat_prof.iloc[0]
    stage_prefix_map = {
        "1.": "window_slicing",
        "2.": "feature_extraction",
        "3.": "nadir_regression",
        "4.": "security_classification",
        "5.": "calibration_decision",
        "6.": "total",
        "Reference:": "ode_sim",
    }
    stages: Dict[str, Dict[str, float]] = {}
    for _, row in df_lat_stages.iterrows():
        s_label = str(row["Stage"]).strip()
        s_key = None
        for prefix, mapped in stage_prefix_map.items():
            if s_label.startswith(prefix):
                s_key = mapped
                break
        if s_key is None:
            raise ValueError(f"Unrecognized stage row in latency_stages.csv: {s_label!r}")
        stages[s_key] = {
            "median_ms": _check_finite(row["Median (ms)"], f"latency.{s_key}.median_ms"),
            "mean_ms": _check_finite(row["Mean (ms)"], f"latency.{s_key}.mean_ms"),
            "std_ms": _check_finite(row["Std (ms)"], f"latency.{s_key}.std_ms"),
            "p95_ms": _check_finite(row["P95 (ms)"], f"latency.{s_key}.p95_ms"),
            "p99_ms": _check_finite(row["P99 (ms)"], f"latency.{s_key}.p99_ms"),
        }

    # Combined inference stage (Stages 3+4+5) directly from latency_trials.csv
    infer_arr = df_lat_trials["infer_times_ms"].to_numpy(dtype=float)
    stages["inference"] = {
        "median_ms": round(_check_finite(float(np.median(infer_arr)), "latency.inference.median_ms"), 4),
        "mean_ms": round(_check_finite(float(np.mean(infer_arr)), "latency.inference.mean_ms"), 4),
        "std_ms": round(_check_finite(float(np.std(infer_arr)), "latency.inference.std_ms"), 4),
        "p95_ms": round(_check_finite(float(np.percentile(infer_arr, 95)), "latency.inference.p95_ms"), 4),
        "p99_ms": round(_check_finite(float(np.percentile(infer_arr, 99)), "latency.inference.p99_ms"), 4),
    }

    frame_budget_ms = _check_finite(lp["nominal_pmu_frame_interval_ms"], "latency.frame_budget_ms")
    total_median_ms = stages["total"]["median_ms"]
    total_p95_ms = stages["total"]["p95_ms"]
    total_p99_ms = stages["total"]["p99_ms"]
    frame_fraction_pct = round(100.0 * total_median_ms / frame_budget_ms, 1)
    frame_fraction_p95_pct = round(100.0 * total_p95_ms / frame_budget_ms, 1)
    frame_fraction_p99_pct = round(100.0 * total_p99_ms / frame_budget_ms, 1)
    for s_key, st_rec in stages.items():
        st_rec["frame_fraction_pct"] = round(100.0 * st_rec["median_ms"] / frame_budget_ms, 2)

    variants: Dict[str, Dict[str, float]] = {}
    for _, row in df_lat_cmp.iterrows():
        v_label = str(row["Pipeline_Variant"]).strip()
        v_low = v_label.lower()
        if "conformal" in v_low:
            vk = "calibrated_ridge_platt_lw_conformal"
        elif "calibrated ridge" in v_low:
            vk = "calibrated_ridge_platt"
        elif "validation-selected" in v_low or ("ridge" in v_low and "gbdt" in v_low):
            vk = "ridge_plus_cal_gbdt"
        else:
            vk = "gbdt_plus_cal_gbdt"
        med_t = _check_finite(row["Median_Total_ms"], f"latency.variants.{vk}.median_total_ms")
        p99_t = _check_finite(row["P99_Total_ms"], f"latency.variants.{vk}.p99_total_ms")
        variants[vk] = {
            "median_total_ms": med_t,
            "mean_total_ms": _check_finite(row["Mean_Total_ms"], f"latency.variants.{vk}.mean_total_ms"),
            "p95_total_ms": _check_finite(row["P95_Total_ms"], f"latency.variants.{vk}.p95_total_ms"),
            "p99_total_ms": p99_t,
            "regressor_stage_median_ms": _check_finite(row["Regressor_Stage_Median_ms"], f"latency.variants.{vk}.reg_ms"),
            "frame_fraction_pct": round(100.0 * med_t / frame_budget_ms, 1),
            "frame_fraction_p99_pct": round(100.0 * p99_t / frame_budget_ms, 1),
        }

    latency: Dict[str, Any] = {
        "n_reps": int(lp["n_reps"]),
        "warmup_reps": int(lp["warmup_reps"]),
        "frame_budget_ms": frame_budget_ms,
        "target_budget_ms": 10.0,
        "frame_fraction_pct": frame_fraction_pct,
        "frame_fraction_p95_pct": frame_fraction_p95_pct,
        "frame_fraction_p99_pct": frame_fraction_p99_pct,
        "latency_compliant_under_10ms": bool(lp["latency_compliant_under_10ms"]),
        "stages": stages,
        "variants": variants,
    }

    # --- 9. Intervals (Genuine Finite-Sample Split Conformal & CQR) ---
    df_uc = tables["uncertainty_coverage.csv"]
    conformal_predictors: Dict[str, Dict[str, Any]] = {}
    for _, urow in df_uc.iterrows():
        pk = str(urow["Predictor_Key"]).strip()
        rk = str(urow["Regime_Key"]).strip()
        cov_o = _check_finite(urow["Coverage_Overall"], f"uncertainty_coverage.{pk}.{rk}.cov")
        mw_hz = _check_finite(urow["Mean_Width_Hz"], f"uncertainty_coverage.{pk}.{rk}.width")
        cov10 = _check_finite(urow["Coverage_Near_49_50_010Hz"], f"uncertainty_coverage.{pk}.{rk}.cov10")
        mw10 = _check_finite(urow["Mean_Width_Near_49_50_010Hz"], f"uncertainty_coverage.{pk}.{rk}.w10")
        cov15 = _check_finite(urow["Coverage_Near_49_50_015Hz"], f"uncertainty_coverage.{pk}.{rk}.cov15")
        mw15 = _check_finite(urow["Mean_Width_Near_49_50_015Hz"], f"uncertainty_coverage.{pk}.{rk}.w15")
        p_entry = conformal_predictors.setdefault(
            pk,
            {
                "display_name": str(urow["Method"]).strip(),
                "conformal_family": str(urow["Conformal_Family"]).strip(),
                "n_cal": int(urow["N_Cal"]),
                "regimes": {},
            },
        )
        p_entry["regimes"][rk] = {
            "label": str(urow["Regime"]).strip(),
            "n": int(urow["N_Total"]),
            "coverage": cov_o,
            "coverage_pct": round(cov_o * 100.0, 2),
            "mean_width_hz": mw_hz,
            "mean_width_mhz": round(mw_hz * 1000.0, 2),
            "median_width_hz": _check_finite(urow["Median_Width_Hz"], f"uncertainty_coverage.{pk}.{rk}.med_w"),
            "width_change_vs_id_pct": _check_finite(urow["Width_Change_vs_ID_Pct"], f"uncertainty_coverage.{pk}.{rk}.wchg"),
            "near_49_50_010hz": {
                "n": int(urow["N_Near_49_50_010Hz"]),
                "coverage": cov10,
                "coverage_pct": round(cov10 * 100.0, 2),
                "mean_width_hz": mw10,
            },
            "near_49_50_015hz": {
                "n": int(urow["N_Near_49_50_015Hz"]),
                "coverage": cov15,
                "coverage_pct": round(cov15 * 100.0, 2),
                "mean_width_hz": mw15,
            },
        }
    conf_diag_meta: Dict[str, Any] = {}
    conf_diag_p = models_dir / "conformal_diagnostics.json"
    if conf_diag_p.exists():
        cd_raw = _read_checked_json(conf_diag_p)
        guar_val = round(float(cd_raw.get("finite_sample_guarantee", 0.9577)), 4)
        conf_diag_meta = {
            "protocol": str(cd_raw.get("protocol", "split_conformal_disjoint_val")),
            "n_train_proper": int(cd_raw.get("n_train_proper", 148)),
            "n_cal": int(cd_raw.get("n_cal", 70)),
            "finite_sample_k": int(cd_raw.get("finite_sample_k", 68)),
            "finite_sample_guarantee": guar_val,
            "finite_sample_guarantee_pct": round(guar_val * 100.0, 2),
        }
        if (
            "ridge_lw_conformal" in conformal_predictors
            and "gbdt_lw_conformal" in conformal_predictors
            and "gbdt_cqr" in conformal_predictors
        ):
            w_rlw = conformal_predictors["ridge_lw_conformal"]["regimes"]["id_test"]["mean_width_hz"]
            w_glw = conformal_predictors["gbdt_lw_conformal"]["regimes"]["id_test"]["mean_width_hz"]
            w_cqr = conformal_predictors["gbdt_cqr"]["regimes"]["id_test"]["mean_width_hz"]
            conf_diag_meta["width_ratio_gbdt_lw_vs_ridge_lw"] = round(w_glw / max(1e-9, w_rlw), 1)
            conf_diag_meta["width_ratio_cqr_vs_ridge_lw"] = round(w_cqr / max(1e-9, w_rlw), 1)
    intervals: Dict[str, Any] = {
        "nominal_confidence": 0.95,
        "nominal_confidence_pct": 95,
        "regimes": diag["interval_regimes"],
        "conformal": {
            **conf_diag_meta,
            "predictors": conformal_predictors,
        },
    }

    # --- 10. Noise (Multi-Trial Matched vs. Clean-Trained Mismatch) ---
    noise_gbdt = _parse_noise_table(tables["measurement_noise.csv"], "measurement_noise")
    noise_ridge = _parse_noise_table(tables["measurement_noise_ridge.csv"], "measurement_noise_ridge")
    rocof_cmp = MeasurementNoiseBenchmark.compare_ols_vs_endpoint_rocof(noise_std=0.03, n_trials=100, seed=int(cfg.seed))
    var_ratio = _check_finite(rocof_cmp["variance_ratio"], "noise.rocof.variance_ratio")

    df_nm = tables["measurement_noise_matched.csv"]
    noise_matched: Dict[str, Dict[str, Dict[str, Any]]] = {}
    noise_mismatched: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for _, nrow in df_nm.iterrows():
        proto = str(nrow["protocol"]).strip()
        sp_key = "id_test" if str(nrow["split"]).strip() == "ID Test" else "ood_all"
        mk = str(nrow["model_key"]).strip()
        sk = f"s{int(round(float(nrow['noise_std_mhz'])))}"
        mae_m = _check_finite(nrow["mae_mean_hz"], f"noise_matched.{proto}.{sp_key}.{mk}.{sk}.mae")
        mae_std_hz_val = _check_finite(nrow["mae_std_hz"], f"noise_matched.{sk}.mae_std")
        rec_n = {
            "noise_std_hz": _check_finite(nrow["noise_std_hz"], f"noise_matched.{sk}.hz"),
            "noise_std_mhz": _check_finite(nrow["noise_std_mhz"], f"noise_matched.{sk}.mhz"),
            "n_trials": int(nrow["n_trials"]),
            "mae_mean_hz": mae_m,
            "mae_mean_mhz": round(mae_m * 1000.0, 2),
            "mae_std_hz": mae_std_hz_val,
            "mae_std_mhz": round(mae_std_hz_val * 1000.0, 2),
            "brier_mean": _check_finite(nrow["brier_mean"], f"noise_matched.{sk}.brier"),
            "brier_std": _check_finite(nrow["brier_std"], f"noise_matched.{sk}.brier_std"),
            "ece_mean": _check_finite(nrow["ece_mean"], f"noise_matched.{sk}.ece"),
            "f1_mean": _check_finite(nrow["f1_mean"], f"noise_matched.{sk}.f1"),
            "f1_std": _check_finite(nrow["f1_std"], f"noise_matched.{sk}.f1_std"),
            "fnr_insecure_mean": _check_finite(nrow["fnr_insecure_mean"], f"noise_matched.{sk}.fnr"),
            "missed_insecure_mean": _check_finite(nrow["missed_insecure_mean"], f"noise_matched.{sk}.miss"),
        }
        target_map = noise_matched if proto == "matched_noise" else noise_mismatched
        target_map.setdefault(sp_key, {}).setdefault(mk, {})[sk] = rec_n

    max_noise_key = "s20" if "s20" in noise_gbdt else sorted(noise_gbdt.keys())[-1]
    m_r_id_s20 = noise_matched["id_test"]["calibrated_ridge_platt"]["s20"]["mae_mean_hz"]
    mm_r_id_s20 = noise_mismatched["id_test"]["calibrated_ridge_platt"]["s20"]["mae_mean_hz"]
    m_r_ood_s20 = noise_matched["ood_all"]["calibrated_ridge_platt"]["s20"]["mae_mean_hz"]
    mm_r_ood_s20 = noise_mismatched["ood_all"]["calibrated_ridge_platt"]["s20"]["mae_mean_hz"]
    noise: Dict[str, Any] = {
        "gbdt": noise_gbdt,
        "ridge": noise_ridge,
        "matched": noise_matched,
        "clean_mismatched": noise_mismatched,
        "matched_vs_mismatch_s20_id_ratio": round(mm_r_id_s20 / max(1e-9, m_r_id_s20), 1),
        "matched_vs_mismatch_s20_ood_ratio": round(mm_r_ood_s20 / max(1e-9, m_r_ood_s20), 1),
        "gbdt_min_r2": min(v["r2"] for v in noise_gbdt.values()),
        "gbdt_max_prob_stability_mad": max(v["prob_stability_mad"] for v in noise_gbdt.values()),
        "ridge_vs_gbdt_s20_mae_ratio": round(
            noise_ridge[max_noise_key]["mae_hz"] / max(1e-9, noise_gbdt[max_noise_key]["mae_hz"]), 2
        ),
        "rocof_ols_vs_2pt": {
            "variance_ratio": var_ratio,
            "variance_reduction_pct": round((1.0 - var_ratio) * 100.0, 2),
            "var_ols": _check_finite(rocof_cmp["var_ols"], "noise.rocof.var_ols"),
            "var_endpoint": _check_finite(rocof_cmp["var_endpoint"], "noise.rocof.var_endpoint"),
            "n_points_window": int(rocof_cmp.get("n_points_window", 26)),
            "n_points_instantaneous": int(rocof_cmp.get("n_points_instantaneous", 5)),
            "var_ols_5pt": _check_finite(rocof_cmp.get("var_ols_5pt", 0.0), "noise.rocof.var_ols_5pt"),
            "variance_ratio_5pt": _check_finite(rocof_cmp.get("variance_ratio_5pt", 0.05), "noise.rocof.variance_ratio_5pt"),
            "variance_reduction_5pt_pct": round(
                (1.0 - _check_finite(rocof_cmp.get("variance_ratio_5pt", 0.05), "noise.rocof.variance_ratio_5pt")) * 100.0,
                2,
            ),
            "analytical_reduction_5pt_pct": _check_finite(
                rocof_cmp.get("analytical_reduction_5pt_pct", 95.0), "noise.rocof.analytical_5pt"
            ),
            "analytical_reduction_26pt_pct": _check_finite(
                rocof_cmp.get("analytical_reduction_26pt_pct", 99.97), "noise.rocof.analytical_26pt"
            ),
        },
    }

    # --- 11. Ablations, Sparse PMU, Sampling Rate ---
    df_ab = tables["feature_ablations.csv"]
    ablation: Dict[str, Dict[str, Any]] = {}
    for _, row in df_ab.iterrows():
        ak = str(row["ablation"]).strip()
        id_mae = _check_finite(row["id_mae"], f"ablation.{ak}.id_mae")
        ood_mae = _check_finite(row["ood_mae"], f"ablation.{ak}.ood_mae")
        id_f1 = _check_finite(row["id_f1"], f"ablation.{ak}.id_f1")
        ood_f1 = _check_finite(row["ood_f1"], f"ablation.{ak}.ood_f1")
        rec: Dict[str, Any] = {
            "description": str(row["description"]).strip(),
            "n_features": int(row["n_features"]),
            "id_mae_hz": id_mae,
            "id_mae_mhz": round(id_mae * 1000.0, 4),
            "id_rmse_hz": _check_finite(row["id_rmse"], f"ablation.{ak}.id_rmse"),
            "id_r2": _check_finite(row["id_r2"], f"ablation.{ak}.id_r2"),
            "id_f1": id_f1,
            "id_f1_pct": round(id_f1 * 100.0, 1),
            "id_brier": _check_finite(row["id_brier"], f"ablation.{ak}.id_brier"),
            "id_ece": _check_finite(row["id_ece"], f"ablation.{ak}.id_ece"),
            "id_fnr_insecure": _check_finite(row["id_fnr_insecure"], f"ablation.{ak}.id_fnr_insecure"),
            "ood_mae_hz": ood_mae,
            "ood_mae_mhz": round(ood_mae * 1000.0, 4),
            "ood_f1": ood_f1,
            "ood_f1_pct": round(ood_f1 * 100.0, 1),
            "ood_ece": _check_finite(row["ood_ece"], f"ablation.{ak}.ood_ece"),
            "ood_fnr_insecure": _check_finite(row["ood_fnr_insecure"], f"ablation.{ak}.ood_fnr_insecure"),
        }
        delta_val = row["delta_id_mae_vs_50fps"]
        if pd.notna(delta_val):
            d_hz = _check_finite(float(delta_val), f"ablation.{ak}.delta_id_mae_vs_50fps")
            rec["delta_id_mae_vs_50fps_hz"] = d_hz
            rec["delta_id_mae_vs_50fps_mhz"] = round(d_hz * 1000.0, 4)
        ablation[ak] = rec

    sp_row = ablation["partial_13bus_pmu"]
    sparse_pmu: Dict[str, Any] = {
        "n_pmu_buses": 13,
        "n_total_buses": 39,
        "coverage_pct": 33.3,
        **{k: v for k, v in sp_row.items() if k != "description"},
    }

    sr_row = ablation["fps_25_vs_50"]
    sampling_rate: Dict[str, Any] = {
        "fps_reduced": 25,
        "fps_baseline": int(cfg.fps),
        **{k: v for k, v in sr_row.items() if k != "description"},
    }
    ablation["sparse_and_25fps_summary"] = {
        "min_f1_pct": round(
            min(
                float(sparse_pmu["id_f1_pct"]),
                float(sparse_pmu["ood_f1_pct"]),
                float(sampling_rate["id_f1_pct"]),
                float(sampling_rate["ood_f1_pct"]),
            ),
            1,
        ),
        "evaluator_model": "GBDT (train-only default)",
    }

    # --- 12. Threshold Sweep (Probability & Physical Frequency) ---
    prob_sweep: Dict[str, Dict[str, Any]] = {}
    for _, row in tables["threshold_sweep.csv"].iterrows():
        tau = _check_finite(row["proba_threshold"], "threshold_sweep.proba_threshold")
        tk = f"t{tau:.2f}".replace(".", "_")
        fnr_i = _check_finite(row["fnr_insecure"], f"threshold_sweep.{tk}.fnr_insecure")
        fpr_s = _check_finite(row["fpr_secure"], f"threshold_sweep.{tk}.fpr_secure")
        acc = _check_finite(row["accuracy"], f"threshold_sweep.{tk}.accuracy")
        prob_sweep[tk] = {
            "proba_threshold": tau,
            "tp": int(round(float(row["tp"]))),
            "tn": int(round(float(row["tn"]))),
            "fp": int(round(float(row["fp"]))),
            "fn": int(round(float(row["fn"]))),
            "missed_insecure_count": int(round(float(row["missed_insecure_count"]))),
            "false_alarm_count": int(round(float(row["false_alarm_count"]))),
            "fnr_insecure": round(fnr_i, 4),
            "fnr_insecure_pct": round(fnr_i * 100.0, 2),
            "fpr_secure": round(fpr_s, 4),
            "fpr_secure_pct": round(fpr_s * 100.0, 2),
            "precision": round(_check_finite(row["precision"], f"threshold_sweep.{tk}.precision"), 4),
            "recall": round(_check_finite(row["recall"], f"threshold_sweep.{tk}.recall"), 4),
            "f1": round(_check_finite(row["f1"], f"threshold_sweep.{tk}.f1"), 4),
            "accuracy": round(acc, 4),
            "accuracy_pct": round(acc * 100.0, 2),
            "pr_auc": round(min(1.0, _check_finite(row["pr_auc"], f"threshold_sweep.{tk}.pr_auc")), 4),
            "roc_auc": round(min(1.0, _check_finite(row["roc_auc"], f"threshold_sweep.{tk}.roc_auc")), 4),
        }

    freq_sweep: Dict[str, Dict[str, Any]] = {}
    for _, row in tables["frequency_threshold_sensitivity.csv"].iterrows():
        ft = _check_finite(row["f_threshold_hz"], "frequency_threshold_sensitivity.f_threshold_hz")
        fk = f"f{ft:.2f}".replace(".", "_")
        id_sec_frac = _check_finite(row["id_secure_frac"], f"freq_sweep.{fk}.id_secure_frac")
        freq_sweep[fk] = {
            "f_threshold_hz": ft,
            "id_test_n": int(round(float(row["id_test_n"]))),
            "id_secure_frac": id_sec_frac,
            "id_secure_pct": round(id_sec_frac * 100.0, 1),
            "id_f1": _check_finite(row["id_f1"], f"freq_sweep.{fk}.id_f1"),
            "id_recall": _check_finite(row["id_recall"], f"freq_sweep.{fk}.id_recall"),
            "id_fnr_insecure": _check_finite(row["id_fnr_insecure"], f"freq_sweep.{fk}.id_fnr_insecure"),
            "id_missed_insecure": int(round(float(row["id_missed_insecure"]))),
            "id_brier": _check_finite(row["id_brier"], f"freq_sweep.{fk}.id_brier"),
            "id_ece": _check_finite(row["id_ece"], f"freq_sweep.{fk}.id_ece"),
            "ood_n": int(round(float(row["ood_n"]))),
            "ood_secure_frac": _check_finite(row["ood_secure_frac"], f"freq_sweep.{fk}.ood_secure_frac"),
            "ood_f1": _check_finite(row["ood_f1"], f"freq_sweep.{fk}.ood_f1"),
            "ood_fnr_insecure": _check_finite(row["ood_fnr_insecure"], f"freq_sweep.{fk}.ood_fnr_insecure"),
            "ood_brier": _check_finite(row["ood_brier"], f"freq_sweep.{fk}.ood_brier"),
            "ood_ece": _check_finite(row["ood_ece"], f"freq_sweep.{fk}.ood_ece"),
        }

    in_band_keys = [k for k in ("f49_20", "f49_40", "f49_50", "f49_60", "f49_70") if k in freq_sweep]
    threshold_sweep: Dict[str, Any] = {
        "probability": prob_sweep,
        "frequency": freq_sweep,
        "frequency_summary": {
            "id_f1_49_20_to_49_70_min": min(freq_sweep[k]["id_f1"] for k in in_band_keys),
            "id_f1_49_20_to_49_70_max": max(freq_sweep[k]["id_f1"] for k in in_band_keys),
            "ood_f1_49_20_to_49_70_min": min(freq_sweep[k]["ood_f1"] for k in in_band_keys),
            "ood_f1_49_20_to_49_70_max": max(freq_sweep[k]["ood_f1"] for k in in_band_keys),
            "f49_80_id_secure_pct": freq_sweep["f49_80"]["id_secure_pct"],
        },
    }

    # --- 13. Interpretability ---
    feat_imp: Dict[str, Dict[str, Any]] = {}
    for _, row in tables["feature_importance.csv"].iterrows():
        fn = str(row["feature"]).strip()
        pm = _check_finite(row["importance_mean"], f"feature_importance.{fn}.importance_mean")
        ps = _check_finite(row["importance_std"], f"feature_importance.{fn}.importance_std")
        imp = _check_finite(row["impurity_importance"], f"feature_importance.{fn}.impurity_importance")
        feat_imp[fn] = {
            "perm_mean_hz": round(pm, 6),
            "perm_mean_mhz": round(pm * 1000.0, 2),
            "perm_std_hz": round(ps, 6),
            "perm_std_mhz": round(ps * 1000.0, 2),
            "rank": int(row["rank"]),
            "impurity_importance": round(imp, 6),
            "impurity_pct": round(imp * 100.0, 1),
            "impurity_rank": int(row["impurity_rank"]),
        }

    df_wimp = tables["window_feature_importance.csv"]
    w05_top = df_wimp[(df_wimp["window_obs"] == 0.5) & (df_wimp["feature"] == "freq_drop_max")].iloc[0]
    w20_curv = df_wimp[(df_wimp["window_obs"] == 2.0) & (df_wimp["feature"] == "freq_curvature_mean")].iloc[0]

    interpretability: Dict[str, Any] = {
        "features": feat_imp,
        "multiseed_rank_spearman": round(_parse_multiseed_rank_spearman(project_root), 4),
        "clean_feature_rank": int(diag["clean_feature_rank"]),
        "noisy_feature_rank": int(dataset["n_features"]),
        "w0_5_freq_drop_max_mhz": round(_check_finite(float(w05_top["perm_importance_mean"]), "wimp.0.5.freq_drop_max") * 1000.0, 1),
        "w2_0_freq_curvature_mean_mhz": round(_check_finite(float(w20_curv["perm_importance_mean"]), "wimp.2.0.freq_curvature_mean") * 1000.0, 1),
        "w2_0_freq_curvature_mean_rank": int(w20_curv["perm_rank"]),
    }

    # --- 14. Reserve-Adequacy Sweep Study ---
    df_res_sw = tables["reserve_adequacy_sweep.csv"]
    df_res_mod = tables["reserve_adequacy_models.csv"]
    res_models_by_margin: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for _, mrow in df_res_mod.iterrows():
        mk_margin = str(mrow["Reserve_Margin_Key"]).strip()
        mk_model = str(mrow["Model_Key"]).strip()
        id_mae_m = _check_finite(mrow["ID_MAE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.ID_MAE_Hz")
        ood_mae_m = _check_finite(mrow["OOD_All_MAE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.OOD_All_MAE_Hz")
        res_models_by_margin.setdefault(mk_margin, {})[mk_model] = {
            "display_name": str(mrow["Model"]).strip(),
            "val_mae_hz": _check_finite(mrow["Val_MAE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.Val_MAE_Hz"),
            "id_mae_hz": id_mae_m,
            "id_mae_mhz": round(id_mae_m * 1000.0, 4),
            "id_rmse_hz": _check_finite(mrow["ID_RMSE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.ID_RMSE_Hz"),
            "id_r2": _check_finite(mrow["ID_R2"], f"reserve_study.{mk_margin}.{mk_model}.ID_R2"),
            "id_p95_ae_hz": _check_finite(mrow["ID_P95_AE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.ID_P95_AE_Hz"),
            "ood_all_mae_hz": ood_mae_m,
            "ood_all_mae_mhz": round(ood_mae_m * 1000.0, 4),
            "ood_all_rmse_hz": _check_finite(mrow["OOD_All_RMSE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.OOD_All_RMSE_Hz"),
            "ood_all_r2": _check_finite(mrow["OOD_All_R2"], f"reserve_study.{mk_margin}.{mk_model}.OOD_All_R2"),
            "ood_all_p95_ae_hz": _check_finite(mrow["OOD_All_P95_AE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.OOD_All_P95_AE_Hz"),
            "ood_res_mae_hz": _check_finite(mrow["OOD_RES_MAE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.OOD_RES_MAE_Hz"),
            "ood_load_mae_hz": _check_finite(mrow["OOD_Load_MAE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.OOD_Load_MAE_Hz"),
            "ood_combined_mae_hz": _check_finite(mrow["OOD_Combined_MAE_Hz"], f"reserve_study.{mk_margin}.{mk_model}.OOD_Combined_MAE_Hz"),
        }

    reserve_margins_summary: Dict[str, Dict[str, Any]] = {}
    for _, srow in df_res_sw.iterrows():
        mk_margin = str(srow["Reserve_Margin_Key"]).strip()
        ridge_id = _check_finite(srow["Ridge_ID_MAE_Hz"], f"reserve_study.{mk_margin}.Ridge_ID_MAE_Hz")
        gbdt_id = _check_finite(srow["GBDT_ID_MAE_Hz"], f"reserve_study.{mk_margin}.GBDT_ID_MAE_Hz")
        rf_id = _check_finite(srow["RF_ID_MAE_Hz"], f"reserve_study.{mk_margin}.RF_ID_MAE_Hz")
        sfr_id = _check_finite(srow["Physics_SFR_ID_MAE_Hz"], f"reserve_study.{mk_margin}.Physics_SFR_ID_MAE_Hz")
        ridge_ood = _check_finite(srow["Ridge_OOD_MAE_Hz"], f"reserve_study.{mk_margin}.Ridge_OOD_MAE_Hz")
        gbdt_ood = _check_finite(srow["GBDT_OOD_MAE_Hz"], f"reserve_study.{mk_margin}.GBDT_OOD_MAE_Hz")
        rf_ood = _check_finite(srow["RF_OOD_MAE_Hz"], f"reserve_study.{mk_margin}.RF_OOD_MAE_Hz")
        sfr_ood = _check_finite(srow["Physics_SFR_OOD_MAE_Hz"], f"reserve_study.{mk_margin}.Physics_SFR_OOD_MAE_Hz")
        reserve_margins_summary[mk_margin] = {
            "label": str(srow["Reserve_Margin"]).strip(),
            "n_scenarios": int(srow["N_Scenarios"]),
            "lowest_nadir_hz": _check_finite(srow["Lowest_Nadir_Hz"], f"reserve_study.{mk_margin}.Lowest_Nadir_Hz"),
            "median_nadir_hz": _check_finite(srow["Median_Nadir_Hz"], f"reserve_study.{mk_margin}.Median_Nadir_Hz"),
            "max_t_nadir_s": _check_finite(srow["Max_t_nadir_s"], f"reserve_study.{mk_margin}.Max_t_nadir_s"),
            "saturated_scenarios": int(srow["Saturated_Scenarios"]),
            "max_units_saturated": int(srow["Max_Units_Saturated"]),
            "non_arresting_count": int(srow["Non_Arresting_Count"]),
            "max_pm_excess_pu": _check_finite(srow["Max_Pm_Excess_pu"], f"reserve_study.{mk_margin}.Max_Pm_Excess_pu"),
            "secure_count": int(srow["Secure_Count"]),
            "ridge_alpha": _check_finite(srow["Ridge_Alpha"], f"reserve_study.{mk_margin}.Ridge_Alpha"),
            "ridge_id_mae_hz": ridge_id,
            "ridge_id_mae_mhz": round(ridge_id * 1000.0, 4),
            "gbdt_id_mae_hz": gbdt_id,
            "gbdt_id_mae_mhz": round(gbdt_id * 1000.0, 4),
            "rf_id_mae_hz": rf_id,
            "rf_id_mae_mhz": round(rf_id * 1000.0, 4),
            "physics_sfr_id_mae_hz": sfr_id,
            "physics_sfr_id_mae_mhz": round(sfr_id * 1000.0, 4),
            "ridge_ood_mae_hz": ridge_ood,
            "ridge_ood_mae_mhz": round(ridge_ood * 1000.0, 4),
            "gbdt_ood_mae_hz": gbdt_ood,
            "gbdt_ood_mae_mhz": round(gbdt_ood * 1000.0, 4),
            "rf_ood_mae_hz": rf_ood,
            "rf_ood_mae_mhz": round(rf_ood * 1000.0, 4),
            "physics_sfr_ood_mae_hz": sfr_ood,
            "physics_sfr_ood_mae_mhz": round(sfr_ood * 1000.0, 4),
            "ridge_to_gbdt_id_ratio": _check_finite(srow["Ridge_to_GBDT_ID_Ratio"], f"reserve_study.{mk_margin}.Ridge_to_GBDT_ID_Ratio"),
            "ridge_to_gbdt_ood_ratio": _check_finite(srow["Ridge_to_GBDT_OOD_Ratio"], f"reserve_study.{mk_margin}.Ridge_to_GBDT_OOD_Ratio"),
            "best_id_model": str(srow["Best_ID_Model"]).strip(),
            "best_ood_model": str(srow["Best_OOD_Model"]).strip(),
            "models": res_models_by_margin.get(mk_margin, {}),
        }

    largest_gen_mw = max(float(g["P_mw"]) for g in GENERATOR_DATA)
    rm_cfg = getattr(cfg, "reserve_margin", 0.20)
    envelope = {
        f"ld{int(round(float(ld) * 100)):03d}": _rating_envelope(float(ld), rm_cfg)
        for ld in sorted(float(x) for x in cfg.load_scales)
    }
    covered = [v["load_scale"] for v in envelope.values() if v["n_minus_1_covered_within_rating"]]
    excluded_ld120 = _rating_envelope(1.20, rm_cfg)
    reserve_study: Dict[str, Any] = {
        "n_minus_1_min_reserve_pct": round(100.0 * largest_gen_mw / base_gen_mw, 1),
        "chosen_design_margin_pct": reserve_margin_pct,
        "margins": reserve_margins_summary,
        "rating_envelope": envelope,
        "n_minus_1_covered_max_load_scale": max(covered) if covered else None,
        "excluded_ld120": excluded_ld120,
        "rating_basis": {
            str(r["Rating_Basis_Key"]).strip(): {
                "label": str(r["Rating_Basis"]).strip(),
                "secure_count": int(r["Secure_Count"]),
                "saturated_scenarios": int(r["Saturated_Scenarios"]),
                "non_arresting_count": int(r["Non_Arresting_Count"]),
                "non_arresting_at_max_load": int(r["Non_Arresting_At_Max_Load"]),
                "non_arresting_other_loads": int(r["Non_Arresting_Other_Loads"]),
                "label_flips": int(r["Label_Flips_vs_Shipped"]),
                "label_flips_id": int(r["Label_Flips_ID"]),
                "max_nadir_deepening_hz": float(r["Max_Nadir_Deepening_Hz"]),
                "lowest_nadir_hz": float(r["Lowest_Nadir_Hz"]),
            }
            for _, r in tables["rating_basis_sensitivity.csv"].iterrows()
        },
    }

    # --- 14B. Validation-Selected Safety Thresholds (Task 5.3) ---
    df_tsel = tables["threshold_selection_validation.csv"]
    thr_val_models: Dict[str, Dict[str, Any]] = {}
    for _, trow in df_tsel.iterrows():
        mk = str(trow["model_key"]).strip()
        crit = str(trow["criterion"]).strip()
        thr_val_models.setdefault(mk, {})[crit] = {
            "cost_ratio": _check_finite(trow["cost_ratio"], f"thr_val.{mk}.{crit}.ratio"),
            "tau_selected": _check_finite(trow["tau_selected"], f"thr_val.{mk}.{crit}.tau"),
            "selection_source": str(trow["selection_source"]).strip(),
            "oof_n": int(trow["oof_n"]),
            "oof_n_insecure": int(trow["oof_n_insecure"]),
            "oof_missed_insecure": int(trow["oof_missed_insecure"]),
            "oof_false_alarms": int(trow["oof_false_alarms"]),
            "oof_fnr_insecure": _check_finite(trow["oof_fnr_insecure"], f"thr_val.{mk}.{crit}.oof_fnr"),
            "oof_fnr_cp95_upper": _check_finite(trow["oof_fnr_cp95_upper"], f"thr_val.{mk}.{crit}.cp95"),
            "oof_fnr_cp95_upper_pct": round(float(trow["oof_fnr_cp95_upper"]) * 100.0, 2),
            "oof_f1": _check_finite(trow["oof_f1"], f"thr_val.{mk}.{crit}.oof_f1"),
            "id_test_missed_insecure": int(trow["id_test_missed_insecure"]),
            "id_test_false_alarms": int(trow["id_test_false_alarms"]),
            "id_test_fnr_insecure": _check_finite(trow["id_test_fnr_insecure"], f"thr_val.{mk}.{crit}.id_fnr"),
            "id_test_fpr_secure": _check_finite(trow["id_test_fpr_secure"], f"thr_val.{mk}.{crit}.id_fpr"),
            "id_test_f1": _check_finite(trow["id_test_f1"], f"thr_val.{mk}.{crit}.id_f1"),
            "ood_all_missed_insecure": int(trow["ood_all_missed_insecure"]),
            "ood_all_false_alarms": int(trow["ood_all_false_alarms"]),
            "ood_all_fnr_insecure": _check_finite(trow["ood_all_fnr_insecure"], f"thr_val.{mk}.{crit}.ood_fnr"),
            "ood_all_fpr_secure": _check_finite(trow["ood_all_fpr_secure"], f"thr_val.{mk}.{crit}.ood_fpr"),
            "ood_all_f1": _check_finite(trow["ood_all_f1"], f"thr_val.{mk}.{crit}.ood_f1"),
        }
    threshold_validation: Dict[str, Any] = {
        "n_oof": int(df_tsel["oof_n"].iloc[0]),
        "n_oof_insecure": int(df_tsel["oof_n_insecure"].iloc[0]),
        "models": thr_val_models,
    }

    # --- 14C. Grouped Cross-Validation (LOGO, LOLO, LORO; Tasks 5.5 & 7.2) ---
    df_gcv = tables["grouped_cv_summary.csv"]
    grouped_cv: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for _, grow in df_gcv.iterrows():
        sch = str(grow["scheme"]).strip().lower()
        tsk = str(grow["task"]).strip().lower()
        mk = str(grow["model_key"]).strip()
        if tsk == "regression":
            p_mae = _check_finite(grow["pooled_mae_hz"], f"gcv.{sch}.{mk}.pooled_mae_hz")
            f_mae = _check_finite(grow["fold_mae_mean_hz"], f"gcv.{sch}.{mk}.fold_mae_mean_hz")
            w_mae = _check_finite(grow["worst_fold_mae_hz"], f"gcv.{sch}.{mk}.worst_fold_mae_hz")
            f_std = _check_finite(grow["fold_mae_std_hz"], f"gcv.{sch}.{mk}.fold_mae_std")
            ci_lo = _check_finite(grow["fold_mae_ci95_low_hz"], f"gcv.{sch}.{mk}.ci_lo")
            ci_hi = _check_finite(grow["fold_mae_ci95_high_hz"], f"gcv.{sch}.{mk}.ci_hi")
            rec_g = {
                "display_name": str(grow["model"]).strip(),
                "n_folds": int(grow["n_folds"]),
                "n_scenarios": int(grow["n_scenarios"]),
                "pooled_mae_hz": p_mae,
                "pooled_mae_mhz": round(p_mae * 1000.0, 2),
                "fold_mae_mean_hz": f_mae,
                "fold_mae_mean_mhz": round(f_mae * 1000.0, 2),
                "fold_mae_std_hz": f_std,
                "fold_mae_std_mhz": round(f_std * 1000.0, 2),
                "fold_mae_ci95_low_hz": ci_lo,
                "fold_mae_ci95_low_mhz": round(ci_lo * 1000.0, 2),
                "fold_mae_ci95_high_hz": ci_hi,
                "fold_mae_ci95_high_mhz": round(ci_hi * 1000.0, 2),
                "worst_fold_mae_hz": w_mae,
                "worst_fold_mae_mhz": round(w_mae * 1000.0, 2),
                "worst_fold_id": str(grow["worst_fold_id"]).strip(),
                "pooled_rmse_hz": _check_finite(grow["pooled_rmse_hz"], f"gcv.{sch}.{mk}.rmse"),
                "pooled_r2": _check_finite(grow["pooled_r2"], f"gcv.{sch}.{mk}.r2"),
            }
        else:
            rec_g = {
                "display_name": str(grow["model"]).strip(),
                "n_folds": int(grow["n_folds"]),
                "n_scenarios": int(grow["n_scenarios"]),
                "pooled_brier": _check_finite(grow["pooled_brier"], f"gcv.{sch}.{mk}.brier"),
                "fold_brier_mean": _check_finite(grow["fold_brier_mean"], f"gcv.{sch}.{mk}.fold_brier"),
                "fold_brier_ci95_low": _check_finite(grow["fold_brier_ci95_low"], f"gcv.{sch}.{mk}.brier_lo"),
                "fold_brier_ci95_high": _check_finite(grow["fold_brier_ci95_high"], f"gcv.{sch}.{mk}.brier_hi"),
                "worst_fold_brier": _check_finite(grow["worst_fold_brier"], f"gcv.{sch}.{mk}.worst_brier"),
                "worst_fold_id": str(grow["worst_fold_id"]).strip(),
                "pooled_ece": _check_finite(grow["pooled_ece"], f"gcv.{sch}.{mk}.ece"),
                "pooled_f1": _check_finite(grow["pooled_f1"], f"gcv.{sch}.{mk}.f1"),
                "pooled_fnr_insecure": _check_finite(grow["pooled_fnr_insecure"], f"gcv.{sch}.{mk}.fnr"),
                "total_missed_insecure": int(round(float(grow["total_missed_insecure"]))),
                "worst_fold_missed": int(round(float(grow["worst_fold_missed"]))),
            }
        grouped_cv.setdefault(sch, {}).setdefault(tsk, {})[mk] = rec_g

    ridge_gcv_maes = [
        float(grouped_cv[sch]["regression"]["linear"]["pooled_mae_mhz"])
        for sch in ("logo", "lolo", "loro")
        if sch in grouped_cv and "linear" in grouped_cv[sch].get("regression", {})
    ]
    if ridge_gcv_maes:
        grouped_cv["ridge_range_mhz"] = {
            "min": round(min(ridge_gcv_maes), 1),
            "max": round(max(ridge_gcv_maes), 1),
        }

    # --- 14D. Reliability Bins Summary (Task 7.2) ---
    df_rb = tables["reliability_bins.csv"]
    reliability_bins: Dict[str, Any] = {}
    for (sp_name, mk), sub_rb in df_rb.groupby(["split", "model_key"]):
        sp_k = str(sp_name).strip().lower()
        non_empty_bins = int((~sub_rb["is_empty"].astype(bool)).sum())
        max_bin_n = int(sub_rb["bin_count"].max())
        interior = sub_rb[(sub_rb["bin_index"] >= 2) & (sub_rb["bin_index"] <= 9)]
        int_counts = interior["bin_count"].astype(int).tolist()
        int_nonempty = [c for c in int_counts if c > 0]
        reliability_bins.setdefault(sp_k, {})[str(mk).strip()] = {
            "total_samples": int(sub_rb["bin_count"].sum()),
            "n_non_empty_bins": non_empty_bins,
            "max_bin_count": max_bin_n,
            "interior_min_count": int(min(int_counts)) if int_counts else 0,
            "interior_nonempty_min_count": int(min(int_nonempty)) if int_nonempty else 0,
            "interior_max_count": int(max(int_counts)) if int_counts else 0,
        }

    # --- 14E. COI vs. PMU Frequency Gap & Dense Nadir Delta (Task 5.6a/b) ---
    df_coi = tables["coi_vs_pmu_gap.csv"]
    coi_gap: Dict[str, Dict[str, Any]] = {}
    for _, crow in df_coi.iterrows():
        rk = str(crow["Regime"]).strip().lower().replace("-", "_")
        coi_gap[rk] = {
            "label": str(crow["Regime"]).strip(),
            "n_scenarios": int(crow["N_Scenarios"]),
            "window_rmse_mean_mhz": _check_finite(crow["Window_RMSE_Mean_mHz"], f"coi_gap.{rk}.w_rmse"),
            "window_rmse_p95_mhz": _check_finite(crow["Window_RMSE_P95_mHz"], f"coi_gap.{rk}.w_rmse_p95"),
            "window_rmse_max_mhz": _check_finite(crow["Window_RMSE_Max_mHz"], f"coi_gap.{rk}.w_rmse_max"),
            "window_mae_mean_mhz": _check_finite(crow["Window_MAE_Mean_mHz"], f"coi_gap.{rk}.w_mae"),
            "window_max_abs_max_mhz": _check_finite(crow["Window_MaxAbs_Max_mHz"], f"coi_gap.{rk}.w_max"),
            "nadir_abs_diff_mean_mhz": _check_finite(crow["Nadir_AbsDiff_PMU_vs_COI_Mean_mHz"], f"coi_gap.{rk}.nadir_abs"),
            "nadir_abs_diff_max_mhz": _check_finite(crow["Nadir_AbsDiff_PMU_vs_COI_Max_mHz"], f"coi_gap.{rk}.nadir_max"),
            "dense_vs_50fps_delta_mean_mhz": _check_finite(crow["Dense_vs_50fps_Delta_Mean_mHz"], f"coi_gap.{rk}.dense_mean"),
            "dense_vs_50fps_delta_p95_mhz": _check_finite(crow["Dense_vs_50fps_Delta_P95_mHz"], f"coi_gap.{rk}.dense_p95"),
            "dense_vs_50fps_delta_max_mhz": _check_finite(crow["Dense_vs_50fps_Delta_Max_mHz"], f"coi_gap.{rk}.dense_max"),
            "dense_vs_50fps_time_delta_mean_ms": _check_finite(crow["Dense_vs_50fps_TimeDelta_Mean_ms"], f"coi_gap.{rk}.t_mean"),
            "dense_vs_50fps_time_delta_max_ms": _check_finite(crow["Dense_vs_50fps_TimeDelta_Max_ms"], f"coi_gap.{rk}.t_max"),
        }

    # --- 14F. Detection-Delay Sweep & Pre-Event Baseline (Task 5.6c/d) ---
    df_del = tables["detection_delay_sweep.csv"]
    detection_delay: Dict[str, Any] = {}
    for _, drow in df_del.iterrows():
        bmode = str(drow["baseline_mode"]).strip()
        nkey = f"s{int(round(float(drow['noise_std_mhz'])))}"
        mk = str(drow["model_key"]).strip()
        dk = f"d{int(drow['delay_ms'])}"
        id_m = _check_finite(drow["id_mae_hz"], f"delay.{bmode}.{nkey}.{mk}.{dk}.id_mae")
        oo_m = _check_finite(drow["ood_mae_hz"], f"delay.{bmode}.{nkey}.{mk}.{dk}.ood_mae")
        detection_delay.setdefault(bmode, {}).setdefault(nkey, {}).setdefault(mk, {})[dk] = {
            "delay_ms": int(drow["delay_ms"]),
            "id_n_eligible": int(drow["id_n_eligible"]),
            "id_causal_exclusions": int(drow["id_causal_exclusions"]),
            "id_lead_time_min_s": _check_finite(drow["id_lead_time_min_s"], f"delay.{dk}.id_lt_min"),
            "id_lead_time_median_s": _check_finite(drow["id_lead_time_median_s"], f"delay.{dk}.id_lt_med"),
            "id_lead_time_mean_s": _check_finite(drow["id_lead_time_mean_s"], f"delay.{dk}.id_lt_mean"),
            "id_mae_hz": id_m,
            "id_mae_mhz": round(id_m * 1000.0, 2),
            "id_brier": _check_finite(drow["id_brier"], f"delay.{dk}.id_brier"),
            "id_f1": _check_finite(drow["id_f1"], f"delay.{dk}.id_f1"),
            "id_missed_insecure_mean": _check_finite(drow["id_missed_insecure_mean"], f"delay.{dk}.id_miss"),
            "ood_n_eligible": int(drow["ood_n_eligible"]),
            "ood_causal_exclusions": int(drow["ood_causal_exclusions"]),
            "ood_lead_time_min_s": _check_finite(drow["ood_lead_time_min_s"], f"delay.{dk}.ood_lt_min"),
            "ood_lead_time_median_s": _check_finite(drow["ood_lead_time_median_s"], f"delay.{dk}.ood_lt_med"),
            "ood_lead_time_mean_s": _check_finite(drow["ood_lead_time_mean_s"], f"delay.{dk}.ood_lt_mean"),
            "ood_mae_hz": oo_m,
            "ood_mae_mhz": round(oo_m * 1000.0, 2),
            "ood_brier": _check_finite(drow["ood_brier"], f"delay.{dk}.ood_brier"),
            "ood_f1": _check_finite(drow["ood_f1"], f"delay.{dk}.ood_f1"),
            "ood_missed_insecure_mean": _check_finite(drow["ood_missed_insecure_mean"], f"delay.{dk}.ood_miss"),
        }

    # --- 14G. Matched Hyperparameter Tuning Summary (Task 5.4) ---
    df_hp = tables["hyperparameter_tuning.csv"]
    hyperparameter_tuning: Dict[str, Dict[str, Any]] = {}
    for _, hrow in df_hp.iterrows():
        mk = str(hrow["Model_Key"]).strip()
        sel_str = str(hrow["Selected_Params"]).strip()
        rec_hp: Dict[str, Any] = {
            "display_name": str(hrow["Model"]).strip(),
            "task": str(hrow["Task"]).strip(),
            "selection_metric": str(hrow["Selection_Metric"]).strip(),
            "n_candidates": int(hrow["N_Candidates"]),
            "selected_params": sel_str,
            "best_val_score": _check_finite(hrow["Best_Val_Score"], f"hp.{mk}.best"),
            "default_val_score": _check_finite(hrow["Default_Val_Score"], f"hp.{mk}.default"),
            "improvement": _check_finite(hrow["Improvement"], f"hp.{mk}.imp"),
        }
        try:
            parsed_p = json.loads(sel_str)
            if isinstance(parsed_p, dict) and parsed_p:
                clean_p = {
                    str(pk): ("none" if pv is None else str(pv) if isinstance(pv, list) else pv)
                    for pk, pv in parsed_p.items()
                }
                rec_hp["params"] = clean_p
        except (ValueError, TypeError):
            pass
        hyperparameter_tuning[mk] = rec_hp

    # --- 15. Artifacts ---
    csv_files = sorted(tables_dir.glob("*.csv"))
    md_files = sorted(tables_dir.glob("*.md"))
    png_files = sorted(figures_dir.glob("*.png")) if figures_dir.exists() else []
    pdf_files = sorted(figures_dir.glob("*.pdf")) if figures_dir.exists() else []
    if not png_files:
        raise FileNotFoundError(f"No generated PNG figures found in {figures_dir}")
    if len(png_files) != len(pdf_files):
        raise ValueError(
            f"Figure PNG/PDF mismatch in {figures_dir}: {len(png_files)} PNG vs {len(pdf_files)} PDF"
        )
    test_counts = _collect_test_counts(
        project_root,
        test_count_override=test_count,
        unit_test_count_override=unit_test_count,
        e2e_test_count_override=e2e_test_count,
    )

    artifacts: Dict[str, Any] = {
        "table_csv_count": len(csv_files),
        "table_md_count": len(md_files),
        "figure_count": len(png_files),
        "test_count": test_counts["test_count"],
        "unit_test_count": test_counts["unit_test_count"],
        "e2e_test_count": test_counts["e2e_test_count"],
    }

    summary: Dict[str, Any] = {
        "schema_version": "1.1.0",
        "environment": environment,
        "dataset": dataset,
        "regression": regression,
        "classification": classification,
        "ood": ood,
        "statistics": statistics,
        "latency": latency,
        "intervals": intervals,
        "noise": noise,
        "sparse_pmu": sparse_pmu,
        "sampling_rate": sampling_rate,
        "threshold_sweep": threshold_sweep,
        "threshold_validation": threshold_validation,
        "grouped_cv": grouped_cv,
        "reliability_bins": reliability_bins,
        "coi_gap": coi_gap,
        "detection_delay": detection_delay,
        "hyperparameter_tuning": hyperparameter_tuning,
        "ablation": ablation,
        "interpretability": interpretability,
        "reserve_study": reserve_study,
        "artifacts": artifacts,
    }
    if extra_model_meta:
        summary["model_manifest_meta"] = extra_model_meta

    validate_summary(summary)
    if str(summary["environment"].get("cpu_brand", "")).strip().lower() in ("", "unknown"):
        raise ValueError(f"Invalid environment.cpu_brand: {summary['environment'].get('cpu_brand')!r}")
    return summary


def write_summary(summary: Dict[str, Any], output_path: Path = PROJECT_ROOT / "results" / "summary.json") -> Path:
    validate_summary(summary)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    out.write_text(payload, encoding="utf-8")
    return out


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build canonical results/summary.json from pipeline artifacts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT), help="Repository root directory")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML/JSON config path")
    parser.add_argument("--output", type=str, default="results/summary.json", help="Output summary JSON path")
    parser.add_argument("--test-count", type=int, default=None, help="Optional override for total test count")
    parser.add_argument("--unit-test-count", type=int, default=None, help="Optional override for unit/integration test count")
    parser.add_argument("--e2e-test-count", type=int, default=None, help="Optional override for E2E test count")
    return parser.parse_args(args)


def main(args: Optional[List[str]] = None) -> int:
    parsed = parse_args(args)
    root = Path(parsed.project_root).resolve()
    out_path = Path(parsed.output) if Path(parsed.output).is_absolute() else (root / parsed.output)
    cfg_path = Path(parsed.config) if parsed.config else None
    summary = build_summary(
        project_root=root,
        config_path=cfg_path,
        test_count=parsed.test_count,
        unit_test_count=parsed.unit_test_count,
        e2e_test_count=parsed.e2e_test_count,
    )
    written = write_summary(summary, out_path)
    print(
        f"Wrote {written} (tests={summary['artifacts']['test_count']}, "
        f"tables_csv={summary['artifacts']['table_csv_count']}, "
        f"tables_md={summary['artifacts']['table_md_count']}, "
        f"figures={summary['artifacts']['figure_count']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
