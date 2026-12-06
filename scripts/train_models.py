#!/usr/bin/env python3
"""Train leak-free nadir regressors and calibrated security classifiers (50.0 Hz standard).

Implements Task 5.4 matched validation hyperparameter tuning strictly on ``train -> val``
(never inspecting ``test`` or ``ood_test``), refits final point/probability models on
``train+val``, and calibrates finite-sample Split Conformal predictors strictly on the
disjoint ``train -> val`` split (``N_cal = 70``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

FEATURE_SCHEMA_VERSION = "2.0.0"


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _json_safe_hp(hp: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in hp.items():
        if isinstance(v, tuple):
            out[k] = list(v)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def _attach_artifact_metadata(
    estimator: Any,
    model_key: str,
    selection_role: str,
    feature_names: List[str],
    seed: int,
    threshold: float,
    partition_counts: Dict[str, int],
    git_commit: str,
    dataset_sha256: str,
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> Any:
    estimator.artifact_metadata_ = {
        "model_key": model_key,
        "selection_role": selection_role,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "n_features": len(feature_names),
        "feature_names": list(feature_names),
        "seed": int(seed),
        "threshold_hz": float(threshold),
        "partition_counts": dict(partition_counts),
        "git_commit": git_commit,
        "dataset_sha256": dataset_sha256,
        "hyperparameters": _json_safe_hp(dict(hyperparameters or {})),
        "software_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
    }
    return estimator


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
import scipy
import sklearn

try:
    import joblib
except ImportError:
    import pickle as joblib

from pmu_fsa.evaluation.interpretability import CANONICAL_14_FEATURES
from pmu_fsa.evaluation.statistical_tests import paired_bootstrap_ci
from pmu_fsa.models.calibrated_gb import (
    CalibratedGBDTClassifier,
    CalibratedRidgeClassifier,
)
from pmu_fsa.models.calibration_metrics import compute_calibration_metrics
from pmu_fsa.models.classifiers import (
    DecisionTreeSecurityClassifier,
    GradientBoostingSecurityClassifier,
    HistGradientBoostingSecurityClassifier,
    LogisticSecurityClassifier,
    RandomForestSecurityClassifier,
    compute_binary_security_metrics,
    evaluate_probability_threshold_sweep,
)
from pmu_fsa.models.conformal import finite_sample_conformal_level
from pmu_fsa.models.regressors import (
    AnalyticalSwingNadirRegressor,
    DecisionTreeNadirRegressor,
    GradientBoostingNadirRegressor,
    HistGradientBoostingNadirRegressor,
    LinearNadirRegressor,
    MLPNadirRegressor,
    MeanNadirRegressor,
    PhysicsSFRNadirRegressor,
    RandomForestNadirRegressor,
    SVRNadirRegressor,
)

logger = logging.getLogger("train_models")


def bootstrap_mae_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute 95% scenario-level bootstrap confidence interval for MAE."""
    res = paired_bootstrap_ci(y_true, y_pred, metric="mae", n_boot=n_boot, seed=seed)
    return float(res["ci_low"]), float(res["ci_high"])


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, r in df.iterrows():
        vals = []
        for v in r:
            if isinstance(v, (int, np.integer)):
                vals.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                vals.append("-" if np.isnan(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _compute_subgroup_breakdown(
    y_true_nadir: np.ndarray,
    y_pred_nadir: np.ndarray,
    y_true_sec: np.ndarray,
    p_pred_sec: np.ndarray,
    meta_dict: Dict[str, np.ndarray],
    threshold: float = 49.50,
) -> List[Dict[str, Any]]:
    """Compute held-out test regression & classification metrics across physical subgroups."""
    n = len(y_true_nadir)
    if n == 0:
        return []

    y_pred_sec = (p_pred_sec >= 0.5).astype(int)
    rows: List[Dict[str, Any]] = []

    def _eval_mask(axis: str, group_name: str, mask: np.ndarray) -> None:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return
        yt_n, yp_n = y_true_nadir[idx], y_pred_nadir[idx]
        yt_s, yp_s, ps = y_true_sec[idx], y_pred_sec[idx], p_pred_sec[idx]
        diff = yp_n - yt_n
        cls_m = compute_binary_security_metrics(yt_s, yp_s, p_secure=ps)
        cal_m = compute_calibration_metrics(yt_s, ps, n_bins=10, threshold=threshold)
        rows.append({
            "Axis": axis,
            "Subgroup": group_name,
            "N": int(len(idx)),
            "MAE_Hz": round(float(np.mean(np.abs(diff))), 4),
            "RMSE_Hz": round(float(np.sqrt(np.mean(diff ** 2))), 4),
            "Bias_Hz": round(float(np.mean(diff)), 4),
            "F1": round(float(cls_m["f1"]), 4),
            "FNR_insecure": round(float(cls_m["fnr_insecure"]), 4),
            "Missed_Insecure": int(cls_m["missed_insecure_count"]),
            "Brier": round(float(cal_m["brier_score"]), 4),
            "ECE": round(float(cal_m["ece"]), 4),
        })

    if "renewable_penetration" in meta_dict and len(meta_dict["renewable_penetration"]) == n:
        ren = np.asarray(meta_dict["renewable_penetration"], dtype=float)
        for val in sorted(np.unique(np.round(ren, 2))):
            _eval_mask("RES Penetration", f"RES {val*100:.0f}%", np.isclose(ren, val, atol=0.015))

    if "active_loss_mw" in meta_dict and len(meta_dict["active_loss_mw"]) == n:
        mw = np.asarray(meta_dict["active_loss_mw"], dtype=float)
        _eval_mask("Outage MW", "Small (<400 MW)", mw < 400.0)
        _eval_mask("Outage MW", "Medium (400-700 MW)", (mw >= 400.0) & (mw <= 700.0))
        _eval_mask("Outage MW", "Large (>700 MW)", mw > 700.0)

    if "load_scale" in meta_dict and len(meta_dict["load_scale"]) == n:
        ld = np.asarray(meta_dict["load_scale"], dtype=float)
        for val in sorted(np.unique(np.round(ld, 2))):
            _eval_mask("Load Scale", f"Load {val:.2f}x", np.isclose(ld, val, atol=0.02))

    return rows


def get_regressor_tuning_grids() -> Dict[str, Dict[str, Any]]:
    """Return matched, transparent validation tuning grids (~6-12 candidates per tunable regressor).

    Every grid strictly includes its prior baseline configuration so validation selection
    (minimum ``val`` MAE strictly on ``train -> val``) is matched across all model families.
    """
    return {
        "analytical": {
            "display_name": "Poly Swing Surrogate",
            "default": {"alpha": 1e-2},
            "candidates": [{"alpha": a} for a in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)],
        },
        "linear": {
            "display_name": "Ridge Linear Regression",
            "default": {"alpha": 1e-2},
            "candidates": [
                {"alpha": a} for a in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 5.0)
            ],
        },
        "dt": {
            "display_name": "Decision Tree (CART)",
            "default": {"max_depth": 5, "min_samples_leaf": 1},
            "candidates": [
                {"max_depth": d, "min_samples_leaf": leaf}
                for d in (3, 5, 8, None)
                for leaf in (1, 3)
            ],
        },
        "rf": {
            "display_name": "Random Forest",
            "default": {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1},
            "candidates": [
                {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
                for n in (100, 200)
                for d in (10, None)
                for leaf in (1, 2)
            ],
        },
        "gbdt": {
            "display_name": "Gradient Boosting (GBDT)",
            "default": {"n_estimators": 100, "learning_rate": 0.08, "max_depth": 4},
            "candidates": [
                {"n_estimators": n, "learning_rate": lr, "max_depth": d}
                for n in (100, 200)
                for lr in (0.05, 0.08, 0.12)
                for d in (3, 4)
            ],
        },
        "lgbm": {
            "display_name": "HistGradientBoosting (sklearn)",
            "default": {
                "n_estimators": 100,
                "learning_rate": 0.08,
                "num_leaves": 15,
                "max_depth": 5,
                "min_child_samples": 5,
            },
            "candidates": [
                {
                    "n_estimators": n,
                    "learning_rate": lr,
                    "num_leaves": nl,
                    "max_depth": d,
                    "min_child_samples": mcs,
                }
                for n, lr in ((100, 0.08), (200, 0.05))
                for nl, d in ((15, 5), (31, 6))
                for mcs in (3, 5)
            ],
        },
        "mlp": {
            "display_name": "MLP Regressor",
            "default": {"hidden_layer_sizes": (64, 32), "alpha": 1e-2},
            "candidates": [
                {"hidden_layer_sizes": h, "alpha": a}
                for h in ((32,), (64, 32), (64, 64))
                for a in (1e-4, 1e-3, 1e-2)
            ],
        },
        "svr": {
            "display_name": "SVR (RBF)",
            "default": {"C": 10.0, "epsilon": 0.005, "gamma": "scale"},
            "candidates": [
                {"C": c, "epsilon": eps, "gamma": "scale"}
                for c in (1.0, 10.0, 100.0)
                for eps in (0.001, 0.005, 0.02)
            ],
        },
    }


def get_classifier_tuning_grids() -> Dict[str, Dict[str, Any]]:
    """Return matched validation tuning grids (~8 candidates per tunable classifier).

    Selection metric is strictly minimum ``val`` Brier score on ``train -> val``.
    """
    return {
        "logistic_clf": {
            "display_name": "Logistic Regression",
            "default": {"C": 1.0, "class_weight": "balanced"},
            "candidates": [
                {"C": c, "class_weight": cw}
                for c in (0.1, 1.0, 10.0, 100.0)
                for cw in (None, "balanced")
            ],
        },
        "dt_clf": {
            "display_name": "Decision Tree",
            "default": {"max_depth": 5, "min_samples_leaf": 1},
            "candidates": [
                {"max_depth": d, "min_samples_leaf": leaf}
                for d in (3, 5, 8, None)
                for leaf in (1, 3)
            ],
        },
        "rf_clf": {
            "display_name": "Random Forest",
            "default": {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1},
            "candidates": [
                {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
                for n in (100, 200)
                for d in (10, None)
                for leaf in (1, 2)
            ],
        },
        "gbdt_clf": {
            "display_name": "Uncalibrated GBDT",
            "default": {"n_estimators": 100, "learning_rate": 0.08, "max_depth": 4},
            "candidates": [
                {"n_estimators": n, "learning_rate": lr, "max_depth": d}
                for n in (100, 200)
                for lr in (0.05, 0.08, 0.12)
                for d in (3, 4)
            ],
        },
        "lgbm_clf": {
            "display_name": "HistGradientBoosting (sklearn)",
            "default": {
                "n_estimators": 100,
                "learning_rate": 0.08,
                "num_leaves": 15,
                "max_depth": 5,
                "min_child_samples": 5,
            },
            "candidates": [
                {
                    "n_estimators": n,
                    "learning_rate": lr,
                    "num_leaves": nl,
                    "max_depth": d,
                    "min_child_samples": mcs,
                }
                for n, lr in ((100, 0.08), (200, 0.05))
                for nl, d in ((15, 5), (31, 6))
                for mcs in (3, 5)
            ],
        },
    }


def _instantiate_regressor(key: str, hp: Dict[str, Any], seed: int) -> Any:
    if key == "mean":
        return MeanNadirRegressor()
    if key == "physics_sfr":
        return PhysicsSFRNadirRegressor()
    if key == "analytical":
        return AnalyticalSwingNadirRegressor(alpha=float(hp["alpha"]))
    if key == "linear":
        return LinearNadirRegressor(alpha=float(hp["alpha"]))
    if key == "dt":
        return DecisionTreeNadirRegressor(
            max_depth=hp["max_depth"],
            min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
            random_state=seed,
        )
    if key == "rf":
        return RandomForestNadirRegressor(
            n_estimators=int(hp["n_estimators"]),
            max_depth=hp["max_depth"],
            min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
            random_state=seed,
        )
    if key == "gbdt":
        return GradientBoostingNadirRegressor(
            n_estimators=int(hp["n_estimators"]),
            learning_rate=float(hp["learning_rate"]),
            max_depth=int(hp["max_depth"]),
            random_state=seed,
        )
    if key == "lgbm":
        return HistGradientBoostingNadirRegressor(
            n_estimators=int(hp["n_estimators"]),
            learning_rate=float(hp["learning_rate"]),
            num_leaves=int(hp["num_leaves"]),
            max_depth=hp["max_depth"],
            min_child_samples=int(hp.get("min_child_samples", 5)),
            random_state=seed,
        )
    if key == "mlp":
        hls = hp["hidden_layer_sizes"]
        if isinstance(hls, list):
            hls = tuple(int(x) for x in hls)
        return MLPNadirRegressor(
            hidden_layer_sizes=hls,
            alpha=float(hp["alpha"]),
            random_state=seed,
        )
    if key == "svr":
        return SVRNadirRegressor(
            C=float(hp["C"]),
            epsilon=float(hp["epsilon"]),
            gamma=hp.get("gamma", "scale"),
        )
    raise ValueError(f"Unknown regressor key '{key}'")


def _instantiate_classifier(key: str, hp: Dict[str, Any], threshold: float, seed: int) -> Any:
    if key == "logistic_clf":
        return LogisticSecurityClassifier(
            threshold=threshold,
            C=float(hp["C"]),
            class_weight=hp.get("class_weight", "balanced"),
            random_state=seed,
        )
    if key == "dt_clf":
        return DecisionTreeSecurityClassifier(
            threshold=threshold,
            max_depth=hp["max_depth"],
            min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
            random_state=seed,
        )
    if key == "rf_clf":
        return RandomForestSecurityClassifier(
            threshold=threshold,
            n_estimators=int(hp["n_estimators"]),
            max_depth=hp["max_depth"],
            min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
            random_state=seed,
        )
    if key == "gbdt_clf":
        return GradientBoostingSecurityClassifier(
            threshold=threshold,
            n_estimators=int(hp["n_estimators"]),
            learning_rate=float(hp["learning_rate"]),
            max_depth=int(hp["max_depth"]),
            random_state=seed,
        )
    if key == "lgbm_clf":
        return HistGradientBoostingSecurityClassifier(
            threshold=threshold,
            n_estimators=int(hp["n_estimators"]),
            learning_rate=float(hp["learning_rate"]),
            num_leaves=int(hp["num_leaves"]),
            max_depth=hp["max_depth"],
            min_child_samples=int(hp.get("min_child_samples", 5)),
            random_state=seed,
        )
    raise ValueError(f"Unknown classifier key '{key}'")


def _tune_regressor_on_val(
    key: str,
    grid_spec: Dict[str, Any],
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_val_df: Optional[pd.DataFrame],
    y_val: Optional[np.ndarray],
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluate all candidate hyperparameters strictly on ``train -> val`` (min val MAE)."""
    default_hp = dict(grid_spec["default"])
    candidates = [dict(c) for c in grid_spec["candidates"]]
    if X_val_df is None or y_val is None or len(X_val_df) < 5:
        return default_hp, {
            "task": "regression",
            "display_name": grid_spec["display_name"],
            "selection_metric": "val_mae_hz",
            "tuned": False,
            "n_candidates": len(candidates),
            "selected_hyperparameters": _json_safe_hp(default_hp),
            "default_hyperparameters": _json_safe_hp(default_hp),
            "best_val_mae_hz": None,
            "default_val_mae_hz": None,
            "candidates": [],
        }

    best_mae = float("inf")
    best_idx = 0
    default_mae: Optional[float] = None
    cand_records: List[Dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, cand_hp in enumerate(candidates):
            model = _instantiate_regressor(key, cand_hp, seed=seed)
            model.fit(X_train_df, y_train)
            ev = model.evaluate(X_val_df, y_val)
            v_mae = float(ev["mae"])
            cand_records.append({
                "candidate_idx": idx,
                "hyperparameters": _json_safe_hp(cand_hp),
                "val_mae_hz": round(v_mae, 6),
                "val_rmse_hz": round(float(ev["rmse"]), 6),
                "val_r2": round(float(ev["r2"]), 6),
                "selected": False,
            })
            if _json_safe_hp(cand_hp) == _json_safe_hp(default_hp):
                default_mae = v_mae
            if v_mae < best_mae - 1e-12:
                best_mae = v_mae
                best_idx = idx

    cand_records[best_idx]["selected"] = True
    selected_hp = dict(candidates[best_idx])
    record = {
        "task": "regression",
        "display_name": grid_spec["display_name"],
        "selection_metric": "val_mae_hz",
        "tuned": True,
        "n_candidates": len(candidates),
        "selected_hyperparameters": _json_safe_hp(selected_hp),
        "default_hyperparameters": _json_safe_hp(default_hp),
        "best_val_mae_hz": round(best_mae, 6),
        "default_val_mae_hz": round(default_mae, 6) if default_mae is not None else None,
        "candidates": cand_records,
    }
    return selected_hp, record


def _tune_classifier_on_val(
    key: str,
    grid_spec: Dict[str, Any],
    X_train_df: pd.DataFrame,
    y_train_sec: np.ndarray,
    X_val_df: Optional[pd.DataFrame],
    y_val_sec: Optional[np.ndarray],
    threshold: float,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluate all candidate hyperparameters strictly on ``train -> val`` (min val Brier)."""
    default_hp = dict(grid_spec["default"])
    candidates = [dict(c) for c in grid_spec["candidates"]]
    if X_val_df is None or y_val_sec is None or len(X_val_df) < 5:
        return default_hp, {
            "task": "classification",
            "display_name": grid_spec["display_name"],
            "selection_metric": "val_brier_score",
            "tuned": False,
            "n_candidates": len(candidates),
            "selected_hyperparameters": _json_safe_hp(default_hp),
            "default_hyperparameters": _json_safe_hp(default_hp),
            "best_val_brier": None,
            "default_val_brier": None,
            "candidates": [],
        }

    best_brier = float("inf")
    best_idx = 0
    default_brier: Optional[float] = None
    cand_records: List[Dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, cand_hp in enumerate(candidates):
            clf = _instantiate_classifier(key, cand_hp, threshold=threshold, seed=seed)
            clf.fit(X_train_df, y_train_sec)
            ev = clf.evaluate(X_val_df, y_val_sec)
            p_v = clf.predict_proba(X_val_df)[:, 1]
            cal = compute_calibration_metrics(y_val_sec, p_v, n_bins=10, threshold=threshold)
            v_brier = float(cal["brier_score"])
            cand_records.append({
                "candidate_idx": idx,
                "hyperparameters": _json_safe_hp(cand_hp),
                "val_brier": round(v_brier, 6),
                "val_ece": round(float(cal["ece"]), 6),
                "val_f1": round(float(ev["f1"]), 6),
                "val_fnr_insecure": round(float(ev["fnr_insecure"]), 6),
                "selected": False,
            })
            if _json_safe_hp(cand_hp) == _json_safe_hp(default_hp):
                default_brier = v_brier
            if v_brier < best_brier - 1e-12:
                best_brier = v_brier
                best_idx = idx

    cand_records[best_idx]["selected"] = True
    selected_hp = dict(candidates[best_idx])
    record = {
        "task": "classification",
        "display_name": grid_spec["display_name"],
        "selection_metric": "val_brier_score",
        "tuned": True,
        "n_candidates": len(candidates),
        "selected_hyperparameters": _json_safe_hp(selected_hp),
        "default_hyperparameters": _json_safe_hp(default_hp),
        "best_val_brier": round(best_brier, 6),
        "default_val_brier": round(default_brier, 6) if default_brier is not None else None,
        "candidates": cand_records,
    }
    return selected_hp, record


def _export_conformal_diagnostics(
    out_path: Path,
    trained_clf_objects: Dict[str, Any],
    X: np.ndarray,
    y_nadir: np.ndarray,
    partitions: np.ndarray,
    ood_types: Optional[np.ndarray],
    n_train: int,
    n_val: int,
    threshold_hz: float,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate frozen split conformal predictors across ID/OOD regimes and write diagnostics JSON."""
    regimes: Dict[str, np.ndarray] = {}
    if np.any(partitions == "val"):
        regimes["val_cal"] = partitions == "val"
    if np.any(partitions == "test"):
        regimes["id_test"] = partitions == "test"
    if np.any(partitions == "ood_test"):
        regimes["ood_all"] = partitions == "ood_test"
    if ood_types is not None and len(ood_types) == len(y_nadir):
        for ot in ("ood_res", "ood_load", "ood_combined"):
            m = ood_types == ot
            if np.any(m):
                regimes[ot] = m

    ridge_model = (
        trained_clf_objects.get("calibrated_ridge_platt")
        or trained_clf_objects.get("calibrated_ridge_iso")
    )
    gbdt_model = (
        trained_clf_objects.get("calibrated_gb_platt")
        or trained_clf_objects.get("calibrated_gb_iso")
    )

    k_stat, q_lvl, fs_valid = (
        finite_sample_conformal_level(n_val, alpha) if n_val > 0 else (0, 1.0, False)
    )
    diag: Dict[str, Any] = {
        "protocol": "split_conformal_disjoint_val" if n_val >= 2 else "oof_cv_conformal_fallback",
        "alpha": float(alpha),
        "nominal_coverage": round(1.0 - float(alpha), 4),
        "n_train_proper": int(n_train),
        "n_cal": int(n_val),
        "finite_sample_k": int(k_stat),
        "finite_sample_q_level": round(float(q_lvl), 6),
        "finite_sample_guarantee": round(float(k_stat) / float(n_val + 1), 6) if n_val > 0 else None,
        "finite_sample_valid": bool(fs_valid),
        "threshold_hz": float(threshold_hz),
        "boundary_margins_hz": [0.10, 0.15],
        "test_and_ood_touched_during_calibration": False,
        "predictors": {},
    }

    specs: List[Tuple[str, str, str, Any, Any]] = []
    if ridge_model is not None:
        if getattr(ridge_model, "split_conformal_", None) is not None:
            specs.append((
                "ridge_split_conformal",
                "Split Conformal Ridge (Unweighted)",
                "calibrated_ridge_platt.joblib",
                "split",
                ridge_model.split_conformal_,
            ))
        if getattr(ridge_model, "lw_conformal_", None) is not None:
            specs.append((
                "ridge_lw_conformal",
                "Locally-Weighted Split Conformal Ridge",
                "calibrated_ridge_platt.joblib",
                "locally_weighted",
                ridge_model.lw_conformal_,
            ))
    if gbdt_model is not None:
        if getattr(gbdt_model, "split_conformal_", None) is not None:
            specs.append((
                "gbdt_split_conformal",
                "Split Conformal GBDT (Unweighted)",
                "calibrated_gb_platt.joblib",
                "split",
                gbdt_model.split_conformal_,
            ))
        if getattr(gbdt_model, "lw_conformal_", None) is not None:
            specs.append((
                "gbdt_lw_conformal",
                "Locally-Weighted Split Conformal GBDT",
                "calibrated_gb_platt.joblib",
                "locally_weighted",
                gbdt_model.lw_conformal_,
            ))
        if getattr(gbdt_model, "cqr_conformal_", None) is not None:
            specs.append((
                "gbdt_cqr",
                "Conformalized Quantile Regression (GBDT CQR)",
                "calibrated_gb_platt.joblib",
                "cqr",
                gbdt_model.cqr_conformal_,
            ))

    for p_key, disp, artifact_name, method_tag, cp in specs:
        entry: Dict[str, Any] = {
            "display_name": disp,
            "model_artifact": artifact_name,
            "conformal_method": method_tag,
            "n_cal": int(getattr(cp, "n_cal_", 0)),
            "finite_sample_valid": bool(getattr(cp, "finite_sample_valid_", False)),
            "regimes": {},
        }
        if hasattr(cp, "q_hat_"):
            entry["q_hat_hz"] = round(float(cp.q_hat_), 6)
        if hasattr(cp, "q_norm_"):
            entry["q_norm"] = round(float(cp.q_norm_), 6)
            entry["gamma"] = round(float(cp.gamma_), 6)
            entry["distance_metric"] = str(getattr(cp, "effective_distance_metric_", "knn"))
            entry["gamma_nll_curve"] = dict(getattr(cp, "gamma_nll_curve_", {}))
        if hasattr(cp, "q_cqr_"):
            entry["q_cqr_hz"] = round(float(cp.q_cqr_), 6)
            entry["backend"] = str(getattr(cp, "backend_", "sklearn_hist_gbdt"))

        for reg_name, mask in regimes.items():
            ev = cp.evaluate_coverage(
                X[mask], y_nadir[mask], alpha=alpha, threshold_hz=threshold_hz, boundary_margins=(0.10, 0.15)
            )
            # Round floats cleanly for deterministic JSON
            b_clean: Dict[str, Any] = {}
            for bk, bv in ev["boundary"].items():
                b_clean[bk] = {
                    "margin_hz": float(bv["margin_hz"]),
                    "n": int(bv["n"]),
                    "coverage": round(float(bv["coverage"]), 6) if bv["coverage"] is not None else None,
                    "mean_width_hz": round(float(bv["mean_width_hz"]), 6) if bv["mean_width_hz"] is not None else None,
                }
            r_dict: Dict[str, Any] = {
                "n": int(ev["n"]),
                "nominal_coverage": round(float(ev["nominal_coverage"]), 4),
                "empirical_coverage": round(float(ev["empirical_coverage"]), 6),
                "mean_width_hz": round(float(ev["mean_width_hz"]), 6),
                "median_width_hz": round(float(ev["median_width_hz"]), 6),
                "p95_width_hz": round(float(ev["p95_width_hz"]), 6),
                "boundary": b_clean,
            }
            if "mean_scale" in ev:
                r_dict["mean_scale"] = round(float(ev["mean_scale"]), 6)
            entry["regimes"][reg_name] = r_dict

        diag["predictors"][p_key] = entry

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2)
    return diag


def parse_args(args=None):
    parser = argparse.ArgumentParser(
        description="Frequency Security Model Trainer (50.0 Hz)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--features", type=str, default="data/processed/features.npz", help="Path to features.npz")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing features.npz")
    parser.add_argument(
        "--model-type",
        type=str,
        choices=[
            "mean",
            "physics_sfr",
            "analytical",
            "linear",
            "dt",
            "rf",
            "gbdt",
            "lgbm",
            "mlp",
            "svr",
            "calibrated_gb",
            "calibrated_ridge",
            "all",
        ],
        default="all",
        help="Model family to train",
    )
    parser.add_argument("--models", type=str, nargs="+", default=None, help="Explicit list of models to train")
    parser.add_argument(
        "--calibration",
        type=str,
        choices=["platt", "isotonic"],
        default="platt",
        help="Primary calibration method for calibrated_gb.joblib",
    )
    parser.add_argument(
        "--strict-disjoint-cal",
        action="store_true",
        help="Keep base GBDT trained strictly on train without cross-fit refit on train+val",
    )
    parser.add_argument("--threshold", type=float, default=49.50, help="Security threshold (Hz)")
    parser.add_argument("--output-dir", type=str, default="models/", help="Directory to save models")
    parser.add_argument("--tables-dir", type=str, default=None, help="Directory to save regression & classification tables")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--quiet", "-q", action="store_true", help="Quiet mode")
    return parser.parse_args(args)


def main(args=None) -> int:
    parsed = parse_args(args)
    logging.basicConfig(
        level=logging.WARNING if parsed.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    feat_path = Path(parsed.features)
    if parsed.data_dir is not None and not feat_path.exists():
        feat_path = Path(parsed.data_dir) / "features.npz"

    if not feat_path.exists():
        logger.error("Features file not found at: %s", feat_path)
        return 1

    out_dir = Path(parsed.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prevent overwriting live results/tables when --output-dir points to a temp directory without --tables-dir
    if parsed.tables_dir is not None:
        tables_dir = Path(parsed.tables_dir)
    elif out_dir.resolve() == (PROJECT_ROOT / "models").resolve():
        tables_dir = PROJECT_ROOT / "results" / "tables"
    else:
        tables_dir = out_dir.parent / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    with np.load(feat_path, allow_pickle=True) as data:
        X = np.asarray(data["X"], dtype=float)
        y_nadir = np.asarray(data["y_nadir"], dtype=float).ravel()
        y_secure = (
            np.asarray(data["y_secure"], dtype=int).ravel()
            if "y_secure" in data
            else np.where(y_nadir >= parsed.threshold, 1, 0).astype(int)
        )
        partitions = (
            np.asarray([str(p) for p in data["partitions"]])
            if "partitions" in data
            else np.array(["train"] * len(y_nadir))
        )
        scenario_ids = (
            np.asarray([str(s) for s in data["scenario_ids"]])
            if "scenario_ids" in data
            else np.array([f"scen_{i:04d}" for i in range(len(y_nadir))])
        )
        if "feature_names" in data:
            feature_names = [str(f) for f in data["feature_names"]]
        elif X.shape[1] == 14:
            feature_names = list(CANONICAL_14_FEATURES)
        else:
            feature_names = [f"feature_{i}" for i in range(X.shape[1])]

        extra_meta: Dict[str, np.ndarray] = {}
        for mk in ("renewable_penetration", "p_ren_realized", "active_loss_mw", "load_scale", "ood_type"):
            if mk in data and len(data[mk]) == len(y_nadir):
                extra_meta[mk] = np.asarray(data[mk])
        if "ood_type" not in extra_meta and "ood_types" in data and len(data["ood_types"]) == len(y_nadir):
            extra_meta["ood_type"] = np.asarray([str(o) for o in data["ood_types"]])

    # Load optional metadata from sibling CSV if NPZ omitted subgroup columns
    csv_candidate = feat_path.with_suffix(".csv")
    if csv_candidate.exists() and len(extra_meta) < 3:
        try:
            df_csv = pd.read_csv(csv_candidate)
            if len(df_csv) == len(y_nadir):
                for mk in ("renewable_penetration", "p_ren_realized", "active_loss_mw", "load_scale", "ood_type"):
                    if mk in df_csv.columns and mk not in extra_meta:
                        extra_meta[mk] = df_csv[mk].values
        except Exception:
            pass

    # Partition masks — NEVER allow ood_test or test into training, tuning, or calibration!
    train_mask = partitions == "train"
    val_mask = partitions == "val"
    test_mask = partitions == "test"
    ood_mask = partitions == "ood_test"

    if np.sum(train_mask) >= 1 and np.sum(test_mask) >= 1:
        split_protocol = "strict_metadata_partitions"
        idx_train = np.where(train_mask)[0]
        idx_val = np.where(val_mask)[0]
        idx_test = np.where(test_mask)[0]
    else:
        split_protocol = "deterministic_60_20_20_fallback"
        non_ood_idx = np.where(~ood_mask)[0]
        if len(non_ood_idx) == 0:
            non_ood_idx = np.arange(len(X))
        rng = np.random.RandomState(parsed.seed)
        perm = non_ood_idx.copy()
        rng.shuffle(perm)
        n_id = len(perm)
        if n_id >= 5:
            n_tr = max(1, int(round(0.60 * n_id)))
            n_va = max(1, int(round(0.20 * n_id)))
            if n_tr + n_va >= n_id:
                n_va = max(0, n_id - n_tr - 1)
            idx_train = perm[:n_tr]
            idx_val = perm[n_tr : n_tr + n_va]
            idx_test = perm[n_tr + n_va :]
        else:
            n_tr = max(1, n_id - 1)
            idx_train = perm[:n_tr]
            idx_val = np.array([], dtype=int)
            idx_test = perm[n_tr:] if n_tr < n_id else perm[:1]

    X_train, y_train_nadir, y_train_sec = X[idx_train], y_nadir[idx_train], y_secure[idx_train]
    X_val = X[idx_val] if len(idx_val) > 0 else None
    y_val_nadir = y_nadir[idx_val] if len(idx_val) > 0 else None
    y_val_sec = y_secure[idx_val] if len(idx_val) > 0 else None
    X_test, y_test_nadir, y_test_sec = X[idx_test], y_nadir[idx_test], y_secure[idx_test]

    X_train_df = pd.DataFrame(X_train, columns=feature_names)
    X_val_df = pd.DataFrame(X_val, columns=feature_names) if X_val is not None and len(X_val) > 0 else None
    X_test_df = pd.DataFrame(X_test, columns=feature_names)

    all_reg_keys = [
        "mean",
        "physics_sfr",
        "analytical",
        "linear",
        "dt",
        "rf",
        "gbdt",
        "lgbm",
        "mlp",
        "svr",
    ]
    if parsed.models is not None:
        models_to_train = list(parsed.models)
    elif parsed.model_type == "all":
        models_to_train = all_reg_keys + ["calibrated_gb", "calibrated_ridge"]
    else:
        models_to_train = [parsed.model_type]

    reg_grids = get_regressor_tuning_grids()
    clf_grids = get_classifier_tuning_grids()
    tuned_reg_hps: Dict[str, Dict[str, Any]] = {}
    tuned_clf_hps: Dict[str, Dict[str, Any]] = {}
    tuning_models_record: Dict[str, Any] = {}

    # Tune every requested tunable regressor strictly on train -> val (zero test/OOD exposure!)
    reg_keys_to_tune: List[str] = []
    for k in models_to_train:
        if k in reg_grids and k not in reg_keys_to_tune:
            reg_keys_to_tune.append(k)
    if "calibrated_ridge" in models_to_train and "linear" not in reg_keys_to_tune:
        reg_keys_to_tune.append("linear")
    if "calibrated_gb" in models_to_train and "gbdt" not in reg_keys_to_tune:
        reg_keys_to_tune.append("gbdt")

    for rk in reg_keys_to_tune:
        sel_hp, rec = _tune_regressor_on_val(
            rk,
            reg_grids[rk],
            X_train_df,
            y_train_nadir,
            X_val_df,
            y_val_nadir,
            seed=parsed.seed,
        )
        tuned_reg_hps[rk] = sel_hp
        tuning_models_record[rk] = rec

    selected_ridge_alpha = float(tuned_reg_hps.get("linear", {"alpha": 1e-2})["alpha"])
    selected_gbdt_hp = dict(
        tuned_reg_hps.get("gbdt", {"n_estimators": 100, "learning_rate": 0.08, "max_depth": 4})
    )

    def _build_regressor(key: str) -> Tuple[str, Any, Dict[str, Any]]:
        if key == "mean":
            return "Constant Mean Baseline", MeanNadirRegressor(), {}
        if key == "physics_sfr":
            m = PhysicsSFRNadirRegressor()
            return (
                "Physics SFR (Closed-Form)",
                m,
                {
                    "H_nom_s": round(m.H_nom_, 4),
                    "D_nom_pu": round(m.D_nom_, 4),
                    "inv_R_nom_pu": round(m.inv_R_nom_, 4),
                    "T_g_s": round(m.T_g_, 4),
                    "rocof_feature": m.rocof_feature,
                    "zero_fit": True,
                },
            )
        if key in reg_grids:
            hp = dict(tuned_reg_hps.get(key, reg_grids[key]["default"]))
            m = _instantiate_regressor(key, hp, seed=parsed.seed)
            hp_out = _json_safe_hp(hp)
            if key == "lgbm":
                hp_out["backend"] = m.backend_
            return reg_grids[key]["display_name"], m, hp_out
        raise ValueError(f"Unknown regressor key '{key}'")

    val_metrics_reg: Dict[str, Any] = {}
    test_metrics_reg: Dict[str, Any] = {}
    val_metrics_clf: Dict[str, Any] = {}
    test_metrics_clf: Dict[str, Any] = {}
    hyperparams_record: Dict[str, Any] = {}

    reg_rows: List[Dict[str, Any]] = []
    clf_rows: List[Dict[str, Any]] = []
    model_cfg_rows: List[Dict[str, Any]] = []
    cal_comp_rows: List[Dict[str, Any]] = []
    trained_reg_objects: Dict[str, Any] = {}
    trained_clf_objects: Dict[str, Any] = {}

    git_commit = _get_git_commit()
    feat_sha256 = hashlib.sha256(feat_path.read_bytes()).hexdigest() if feat_path.exists() else "unknown"
    part_counts = {
        "train": int(len(idx_train)),
        "val": int(len(idx_val)),
        "test": int(len(idx_test)),
        "ood_test": int(np.sum(ood_mask)),
    }

    # Combined train+val pool used ONLY after validation selection for equalized final model refit
    use_full_pool = (not parsed.strict_disjoint_cal) and (X_val_df is not None and len(X_val_df) >= 2)
    if use_full_pool:
        X_full_df = pd.concat([X_train_df, X_val_df], ignore_index=True)
        y_full_nadir = np.concatenate([y_train_nadir, y_val_nadir])
        y_full_sec = np.concatenate([y_train_sec, y_val_sec])
    else:
        X_full_df = X_train_df
        y_full_nadir = y_train_nadir
        y_full_sec = y_train_sec

    for m_type in models_to_train:
        if m_type in all_reg_keys:
            disp, reg_val_model, hp = _build_regressor(m_type)
            hyperparams_record[m_type] = hp

            # 1. Fit strictly on train and evaluate on val (for leak-free model selection)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reg_val_model.fit(X_train_df, y_train_nadir)
                if X_val_df is not None and len(X_val_df) > 0:
                    v_eval = reg_val_model.evaluate(X_val_df, y_val_nadir)
                    val_metrics_reg[m_type] = {k: round(float(v), 5) for k, v in v_eval.items()}
                else:
                    val_metrics_reg[m_type] = {}

                # 2. Final fit (on train+val if equalized budget enabled, else train) & evaluate on held-out test
                _, reg_final, _ = _build_regressor(m_type)
                reg_final.fit(
                    X_full_df if use_full_pool else X_train_df,
                    y_full_nadir if use_full_pool else y_train_nadir,
                )

            t0 = time.perf_counter_ns()
            preds_test = reg_final.predict(X_test_df)
            infer_ms = (time.perf_counter_ns() - t0) / (max(1, len(X_test_df)) * 1e6)

            t_eval = reg_final.evaluate(X_test_df, y_test_nadir)
            ci_low, ci_high = bootstrap_mae_ci(y_test_nadir, preds_test, n_boot=1000, seed=parsed.seed)

            test_metrics_reg[m_type] = {
                "mae": round(t_eval["mae"], 4),
                "rmse": round(t_eval["rmse"], 4),
                "bias": round(t_eval["bias"], 4),
                "median_ae": round(t_eval["median_ae"], 4),
                "p95_ae": round(t_eval["p95_ae"], 4),
                "r2": round(t_eval["r2"], 4),
                "mae_ci95": [round(ci_low, 4), round(ci_high, 4)],
                "infer_ms": round(infer_ms, 4),
            }
            v_mae_val = round(val_metrics_reg[m_type].get("mae", float("nan")), 4) if val_metrics_reg[m_type] else float("nan")
            reg_rows.append({
                "Model": disp,
                "Val MAE (Hz)": v_mae_val,
                "MAE (Hz)": round(t_eval["mae"], 4),
                "RMSE (Hz)": round(t_eval["rmse"], 4),
                "Bias (Hz)": round(t_eval["bias"], 4),
                "Median AE (Hz)": round(t_eval["median_ae"], 4),
                "P95 AE (Hz)": round(t_eval["p95_ae"], 4),
                "R2": round(t_eval["r2"], 4),
                "95% Bootstrap CI (Hz)": f"[{ci_low:.4f}, {ci_high:.4f}]",
                "Inference (ms/scen)": round(infer_ms, 4),
            })
            role = (
                "proposed_nonlinear_regressor"
                if m_type == "gbdt"
                else ("zero_fit_physics_baseline" if m_type == "physics_sfr" else "baseline_regressor")
            )
            _attach_artifact_metadata(
                reg_final,
                model_key=m_type,
                selection_role=role,
                feature_names=feature_names,
                seed=parsed.seed,
                threshold=parsed.threshold,
                partition_counts=part_counts,
                git_commit=git_commit,
                dataset_sha256=feat_sha256,
                hyperparameters=hp,
            )
            fit_pool_desc = (
                "zero_fit (N=0)"
                if m_type == "physics_sfr"
                else (f"train+val (N={len(X_full_df)})" if use_full_pool else f"train (N={len(idx_train)})")
            )
            model_cfg_rows.append({
                "Task": "Regression",
                "Key": m_type,
                "Display_Name": disp,
                "Role": role,
                "Hyperparameters": json.dumps(_json_safe_hp(hp), sort_keys=True),
                "Fit_Pool": fit_pool_desc,
                "Val_Primary_Metric": f"MAE={v_mae_val:.4f}" if not np.isnan(v_mae_val) else "-",
                "ID_Test_Primary_Metric": f"MAE={t_eval['mae']:.4f}",
            })
            trained_reg_objects[m_type] = reg_final
            joblib.dump(reg_final, out_dir / f"{m_type}.joblib")

        elif m_type == "calibrated_gb":
            if parsed.model_type == "all":
                base_clf_keys = ["logistic_clf", "dt_clf", "rf_clf", "gbdt_clf", "lgbm_clf"]
                for key_c in base_clf_keys:
                    grid_spec = clf_grids[key_c]
                    disp_c = grid_spec["display_name"]
                    sel_hp_c, tune_rec_c = _tune_classifier_on_val(
                        key_c,
                        grid_spec,
                        X_train_df,
                        y_train_sec,
                        X_val_df,
                        y_val_sec,
                        threshold=parsed.threshold,
                        seed=parsed.seed,
                    )
                    tuned_clf_hps[key_c] = sel_hp_c
                    tuning_models_record[key_c] = tune_rec_c

                    hp_c = _json_safe_hp(sel_hp_c)
                    if key_c == "lgbm_clf":
                        hp_c["backend"] = "sklearn_hist_gbdt"
                    hyperparams_record[key_c] = hp_c

                    # Validation pass (strictly fit on train, evaluated on val)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if X_val_df is not None and len(X_val_df) > 0:
                            clf_v = _instantiate_classifier(key_c, sel_hp_c, threshold=parsed.threshold, seed=parsed.seed)
                            clf_v.fit(X_train_df, y_train_sec)
                            ev_v = clf_v.evaluate(X_val_df, y_val_sec)
                            p_v = clf_v.predict_proba(X_val_df)[:, 1]
                            cal_v = compute_calibration_metrics(y_val_sec, p_v, n_bins=10, threshold=parsed.threshold)
                            val_metrics_clf[key_c] = {
                                "f1": round(ev_v["f1"], 4),
                                "brier_score": round(cal_v["brier_score"], 4),
                                "ece": round(cal_v["ece"], 4),
                                "fnr_insecure": round(ev_v["fnr_insecure"], 4),
                            }
                        else:
                            val_metrics_clf[key_c] = {}

                        # Final fit (equalized sample budget on train+val, zero test exposure)
                        clf_obj = _instantiate_classifier(key_c, sel_hp_c, threshold=parsed.threshold, seed=parsed.seed)
                        clf_obj.fit(
                            X_full_df if use_full_pool else X_train_df,
                            y_full_sec if use_full_pool else y_train_sec,
                        )

                    c_eval = clf_obj.evaluate(X_test_df, y_test_sec)
                    c_probs = clf_obj.predict_proba(X_test_df)[:, 1]
                    c_cal = compute_calibration_metrics(y_test_sec, c_probs, n_bins=10, threshold=parsed.threshold)
                    vb_c = val_metrics_clf[key_c].get("brier_score", float("nan"))

                    row_c = {
                        "Model": disp_c,
                        "Val Brier": vb_c,
                        "Precision": round(c_eval["precision"], 4),
                        "Recall": round(c_eval["recall"], 4),
                        "F1": round(c_eval["f1"], 4),
                        "PR-AUC": round(c_eval["pr_auc"], 4),
                        "ROC-AUC": round(c_eval["roc_auc"], 4),
                        "Brier": round(c_cal["brier_score"], 4),
                        "ECE": round(c_cal["ece"], 4),
                        "MCE": round(c_cal["mce"], 4),
                        "FNR_insecure": round(c_eval["fnr_insecure"], 4),
                        "Missed_Insecure": int(c_eval["missed_insecure_count"]),
                        "FPR_secure": round(c_eval["fpr_secure"], 4),
                        "Effective_Calibration": "none",
                    }
                    clf_rows.append(row_c)
                    test_metrics_clf[key_c] = row_c
                    _attach_artifact_metadata(
                        clf_obj,
                        model_key=key_c,
                        selection_role="baseline_classifier",
                        feature_names=feature_names,
                        seed=parsed.seed,
                        threshold=parsed.threshold,
                        partition_counts=part_counts,
                        git_commit=git_commit,
                        dataset_sha256=feat_sha256,
                        hyperparameters=hp_c,
                    )
                    model_cfg_rows.append({
                        "Task": "Classification",
                        "Key": key_c,
                        "Display_Name": disp_c,
                        "Role": "baseline_classifier",
                        "Hyperparameters": json.dumps(hp_c, sort_keys=True),
                        "Fit_Pool": f"train+val (N={len(X_full_df)})" if use_full_pool else f"train (N={len(idx_train)})",
                        "Val_Primary_Metric": f"Brier={vb_c:.4f}" if not np.isnan(vb_c) else "-",
                        "ID_Test_Primary_Metric": f"Brier={c_cal['brier_score']:.4f}",
                    })
                    if key_c == "gbdt_clf":
                        cal_comp_rows.append({
                            "Model": disp_c,
                            "Calibration_Method": "uncalibrated",
                            "Calibration_Protocol": "direct_gbdt_deviance",
                            "N_Cal": 0,
                            "Val_Brier": vb_c,
                            "Val_ECE": val_metrics_clf[key_c].get("ece", float("nan")),
                            "Test_Brier": round(c_cal["brier_score"], 4),
                            "Test_ECE": round(c_cal["ece"], 4),
                            "Test_MCE": round(c_cal["mce"], 4),
                            "Test_F1": round(c_eval["f1"], 4),
                            "Test_FNR_Insecure": round(c_eval["fnr_insecure"], 4),
                            "Fallback_Used": False,
                        })
                    trained_clf_objects[key_c] = clf_obj
                    joblib.dump(clf_obj, out_dir / f"{key_c}.joblib")

            cal_methods = ["platt", "isotonic"] if parsed.model_type == "all" else [parsed.calibration]
            for cal_m in cal_methods:
                key_cal = f"calibrated_gb_{'iso' if cal_m == 'isotonic' else 'platt'}"
                hp_cal = {
                    "method": cal_m,
                    "n_estimators": int(selected_gbdt_hp["n_estimators"]),
                    "learning_rate": float(selected_gbdt_hp["learning_rate"]),
                    "max_depth": int(selected_gbdt_hp["max_depth"]),
                    "cv_folds": 5,
                    "conformal_method": "locally_weighted",
                }
                hyperparams_record[key_cal] = hp_cal
                # Validation evaluation (fit on train with OOF calibration, evaluate strictly out-of-sample on val)
                if X_val_df is not None and len(X_val_df) > 0:
                    cal_val_obj = CalibratedGBDTClassifier(
                        method=cal_m,
                        threshold=parsed.threshold,
                        n_estimators=int(selected_gbdt_hp["n_estimators"]),
                        learning_rate=float(selected_gbdt_hp["learning_rate"]),
                        max_depth=int(selected_gbdt_hp["max_depth"]),
                        random_state=parsed.seed,
                        cv_folds=5,
                        fit_full_after_cal=False,
                    )
                    cal_val_obj.fit(X_train_df, y_train_nadir, y_train_sec)
                    ev_cv = cal_val_obj.evaluate(X_val_df, y_val_sec)
                    val_metrics_clf[key_cal] = {
                        "f1": round(ev_cv["f1"], 4),
                        "brier_score": round(ev_cv["brier_score"], 4),
                        "ece": round(ev_cv["ece"], 4),
                        "fnr_insecure": round(ev_cv["fnr_insecure"], 4),
                        "effective_method": cal_val_obj.effective_method_,
                    }
                else:
                    val_metrics_clf[key_cal] = {}

                # Final calibrated GBDT: cross-fits Platt/Isotonic across train+val via 5-fold OOF;
                # fits Split Conformal (unweighted, locally-weighted, CQR) strictly on disjoint train -> val!
                cal_final = CalibratedGBDTClassifier(
                    method=cal_m,
                    threshold=parsed.threshold,
                    n_estimators=int(selected_gbdt_hp["n_estimators"]),
                    learning_rate=float(selected_gbdt_hp["learning_rate"]),
                    max_depth=int(selected_gbdt_hp["max_depth"]),
                    random_state=parsed.seed,
                    cv_folds=5,
                    fit_full_after_cal=use_full_pool,
                    conformal_method="locally_weighted",
                    conformal_alpha=0.05,
                )
                if X_val_df is not None and len(X_val_df) >= 2:
                    cal_final.fit(
                        X_train_df,
                        y_train_nadir,
                        y_train_sec,
                        X_cal=X_val_df,
                        y_cal=y_val_nadir,
                    )
                else:
                    cal_final.fit(X_train_df, y_train_nadir, y_train_sec)

                ev_te = cal_final.evaluate(X_test_df, y_test_sec)
                p_te = cal_final.predict_proba(X_test_df)[:, 1]
                cal_te = compute_calibration_metrics(y_test_sec, p_te, n_bins=10, threshold=parsed.threshold)

                disp_label = f"Proposed Calibrated GBDT ({cal_m.capitalize()})"
                if cal_final.fallback_used_:
                    disp_label += f" [fallback->{cal_final.effective_method_}]"

                vb_cal = val_metrics_clf[key_cal].get("brier_score", float("nan"))
                row_cal = {
                    "Model": disp_label,
                    "Val Brier": vb_cal,
                    "Precision": round(ev_te["precision"], 4),
                    "Recall": round(ev_te["recall"], 4),
                    "F1": round(ev_te["f1"], 4),
                    "PR-AUC": round(ev_te["pr_auc"], 4),
                    "ROC-AUC": round(ev_te["roc_auc"], 4),
                    "Brier": round(cal_te["brier_score"], 4),
                    "ECE": round(cal_te["ece"], 4),
                    "MCE": round(cal_te["mce"], 4),
                    "FNR_insecure": round(ev_te["fnr_insecure"], 4),
                    "Missed_Insecure": int(ev_te["missed_insecure_count"]),
                    "FPR_secure": round(ev_te["fpr_secure"], 4),
                    "Effective_Calibration": cal_final.effective_method_,
                }
                clf_rows.append(row_cal)
                test_metrics_clf[key_cal] = {
                    **row_cal,
                    "requested_method": cal_final.method,
                    "effective_method": cal_final.effective_method_,
                    "fallback_used": cal_final.fallback_used_,
                    "fallback_reason": cal_final.fallback_reason_,
                    "n_cal": cal_final.n_cal_,
                    "calibration_protocol": cal_final.calibration_protocol_,
                    "conformal_protocol": cal_final.conformal_protocol_,
                    "conformal_n_cal": cal_final.conformal_n_cal_,
                    "conformal_q95_hz": round(float(cal_final.conformal_q95_), 6),
                    "isotonic_knots": len(cal_final.isotonic_x),
                    "platt_a": round(float(cal_final.platt_a), 5),
                    "platt_b": round(float(cal_final.platt_b), 5),
                }
                _attach_artifact_metadata(
                    cal_final,
                    model_key=key_cal,
                    selection_role="proposed_calibrated_classifier",
                    feature_names=feature_names,
                    seed=parsed.seed,
                    threshold=parsed.threshold,
                    partition_counts=part_counts,
                    git_commit=git_commit,
                    dataset_sha256=feat_sha256,
                    hyperparameters=hp_cal,
                )
                model_cfg_rows.append({
                    "Task": "Classification",
                    "Key": key_cal,
                    "Display_Name": disp_label,
                    "Role": "proposed_calibrated_classifier",
                    "Hyperparameters": json.dumps(hp_cal, sort_keys=True),
                    "Fit_Pool": cal_final.calibration_protocol_,
                    "Val_Primary_Metric": f"Brier={vb_cal:.4f}" if not np.isnan(vb_cal) else "-",
                    "ID_Test_Primary_Metric": f"Brier={cal_te['brier_score']:.4f}",
                })
                cal_comp_rows.append({
                    "Model": disp_label,
                    "Calibration_Method": cal_final.effective_method_,
                    "Calibration_Protocol": cal_final.calibration_protocol_,
                    "N_Cal": int(cal_final.n_cal_),
                    "Val_Brier": vb_cal,
                    "Val_ECE": val_metrics_clf[key_cal].get("ece", float("nan")),
                    "Test_Brier": round(cal_te["brier_score"], 4),
                    "Test_ECE": round(cal_te["ece"], 4),
                    "Test_MCE": round(cal_te["mce"], 4),
                    "Test_F1": round(ev_te["f1"], 4),
                    "Test_FNR_Insecure": round(ev_te["fnr_insecure"], 4),
                    "Fallback_Used": bool(cal_final.fallback_used_),
                })
                trained_clf_objects[key_cal] = cal_final
                joblib.dump(cal_final, out_dir / f"{key_cal}.joblib")

            stale_iso = out_dir / "calibrated_gb_isotonic.joblib"
            if stale_iso.exists():
                stale_iso.unlink()

            primary_cal_key = f"calibrated_gb_{'iso' if parsed.calibration == 'isotonic' else 'platt'}"
            if parsed.model_type == "all" and val_metrics_clf:
                cal_cands = {
                    k: val_metrics_clf[k]["brier_score"]
                    for k in ("calibrated_gb_platt", "calibrated_gb_iso")
                    if k in val_metrics_clf and "brier_score" in val_metrics_clf[k] and k in trained_clf_objects
                }
                if cal_cands:
                    primary_cal_key = min(cal_cands, key=cal_cands.get)
            primary_cal_model = trained_clf_objects[primary_cal_key]
            joblib.dump(primary_cal_model, out_dir / "calibrated_gb.joblib")
            test_metrics_clf["calibrated_gb"] = test_metrics_clf[primary_cal_key]

        elif m_type == "calibrated_ridge":
            cal_methods_r = ["platt", "isotonic"] if parsed.model_type == "all" else [parsed.calibration]
            for cal_m in cal_methods_r:
                key_cal = f"calibrated_ridge_{'iso' if cal_m == 'isotonic' else 'platt'}"
                hp_cal = {
                    "method": cal_m,
                    "alpha": selected_ridge_alpha,
                    "cv_folds": 5,
                    "conformal_method": "locally_weighted",
                }
                hyperparams_record[key_cal] = hp_cal

                if X_val_df is not None and len(X_val_df) > 0:
                    cal_val_obj = CalibratedRidgeClassifier(
                        method=cal_m,
                        threshold=parsed.threshold,
                        alpha=selected_ridge_alpha,
                        random_state=parsed.seed,
                        cv_folds=5,
                        fit_full_after_cal=False,
                    )
                    cal_val_obj.fit(X_train_df, y_train_nadir, y_train_sec)
                    ev_cv = cal_val_obj.evaluate(X_val_df, y_val_sec)
                    val_metrics_clf[key_cal] = {
                        "f1": round(ev_cv["f1"], 4),
                        "brier_score": round(ev_cv["brier_score"], 4),
                        "ece": round(ev_cv["ece"], 4),
                        "fnr_insecure": round(ev_cv["fnr_insecure"], 4),
                        "effective_method": cal_val_obj.effective_method_,
                    }
                else:
                    val_metrics_clf[key_cal] = {}

                cal_final = CalibratedRidgeClassifier(
                    method=cal_m,
                    threshold=parsed.threshold,
                    alpha=selected_ridge_alpha,
                    random_state=parsed.seed,
                    cv_folds=5,
                    fit_full_after_cal=use_full_pool,
                    conformal_method="locally_weighted",
                    conformal_alpha=0.05,
                )
                if X_val_df is not None and len(X_val_df) >= 2:
                    cal_final.fit(
                        X_train_df,
                        y_train_nadir,
                        y_train_sec,
                        X_cal=X_val_df,
                        y_cal=y_val_nadir,
                    )
                else:
                    cal_final.fit(X_train_df, y_train_nadir, y_train_sec)

                ev_te = cal_final.evaluate(X_test_df, y_test_sec)
                p_te = cal_final.predict_proba(X_test_df)[:, 1]
                cal_te = compute_calibration_metrics(y_test_sec, p_te, n_bins=10, threshold=parsed.threshold)

                disp_label = f"Calibrated Ridge ({cal_m.capitalize()})"
                if cal_final.fallback_used_:
                    disp_label += f" [fallback->{cal_final.effective_method_}]"

                vb_cal = val_metrics_clf[key_cal].get("brier_score", float("nan"))
                row_cal = {
                    "Model": disp_label,
                    "Val Brier": vb_cal,
                    "Precision": round(ev_te["precision"], 4),
                    "Recall": round(ev_te["recall"], 4),
                    "F1": round(ev_te["f1"], 4),
                    "PR-AUC": round(ev_te["pr_auc"], 4),
                    "ROC-AUC": round(ev_te["roc_auc"], 4),
                    "Brier": round(cal_te["brier_score"], 4),
                    "ECE": round(cal_te["ece"], 4),
                    "MCE": round(cal_te["mce"], 4),
                    "FNR_insecure": round(ev_te["fnr_insecure"], 4),
                    "Missed_Insecure": int(ev_te["missed_insecure_count"]),
                    "FPR_secure": round(ev_te["fpr_secure"], 4),
                    "Effective_Calibration": cal_final.effective_method_,
                }
                clf_rows.append(row_cal)
                test_metrics_clf[key_cal] = {
                    **row_cal,
                    "requested_method": cal_final.method,
                    "effective_method": cal_final.effective_method_,
                    "fallback_used": cal_final.fallback_used_,
                    "fallback_reason": cal_final.fallback_reason_,
                    "n_cal": cal_final.n_cal_,
                    "calibration_protocol": cal_final.calibration_protocol_,
                    "conformal_protocol": cal_final.conformal_protocol_,
                    "conformal_n_cal": cal_final.conformal_n_cal_,
                    "conformal_q95_hz": round(float(cal_final.conformal_q95_), 6),
                    "isotonic_knots": len(cal_final.isotonic_x),
                    "platt_a": round(float(cal_final.platt_a), 5),
                    "platt_b": round(float(cal_final.platt_b), 5),
                    "alpha": float(selected_ridge_alpha),
                }
                _attach_artifact_metadata(
                    cal_final,
                    model_key=key_cal,
                    selection_role="calibrated_ridge_classifier",
                    feature_names=feature_names,
                    seed=parsed.seed,
                    threshold=parsed.threshold,
                    partition_counts=part_counts,
                    git_commit=git_commit,
                    dataset_sha256=feat_sha256,
                    hyperparameters=hp_cal,
                )
                model_cfg_rows.append({
                    "Task": "Classification",
                    "Key": key_cal,
                    "Display_Name": disp_label,
                    "Role": "calibrated_ridge_classifier",
                    "Hyperparameters": json.dumps(hp_cal, sort_keys=True),
                    "Fit_Pool": cal_final.calibration_protocol_,
                    "Val_Primary_Metric": f"Brier={vb_cal:.4f}" if not np.isnan(vb_cal) else "-",
                    "ID_Test_Primary_Metric": f"Brier={cal_te['brier_score']:.4f}",
                })
                cal_comp_rows.append({
                    "Model": disp_label,
                    "Calibration_Method": cal_final.effective_method_,
                    "Calibration_Protocol": cal_final.calibration_protocol_,
                    "N_Cal": int(cal_final.n_cal_),
                    "Val_Brier": vb_cal,
                    "Val_ECE": val_metrics_clf[key_cal].get("ece", float("nan")),
                    "Test_Brier": round(cal_te["brier_score"], 4),
                    "Test_ECE": round(cal_te["ece"], 4),
                    "Test_MCE": round(cal_te["mce"], 4),
                    "Test_F1": round(ev_te["f1"], 4),
                    "Test_FNR_Insecure": round(ev_te["fnr_insecure"], 4),
                    "Fallback_Used": bool(cal_final.fallback_used_),
                })
                trained_clf_objects[key_cal] = cal_final
                joblib.dump(cal_final, out_dir / f"{key_cal}.joblib")

            primary_ridge_cal_key = f"calibrated_ridge_{'iso' if parsed.calibration == 'isotonic' else 'platt'}"
            if parsed.model_type == "all" and val_metrics_clf:
                ridge_cands = {
                    k: val_metrics_clf[k]["brier_score"]
                    for k in ("calibrated_ridge_platt", "calibrated_ridge_iso")
                    if k in val_metrics_clf and "brier_score" in val_metrics_clf[k] and k in trained_clf_objects
                }
                if ridge_cands:
                    primary_ridge_cal_key = min(ridge_cands, key=ridge_cands.get)
            primary_ridge_cal = trained_clf_objects[primary_ridge_cal_key]
            joblib.dump(primary_ridge_cal, out_dir / "calibrated_ridge.joblib")
            test_metrics_clf["calibrated_ridge"] = test_metrics_clf[primary_ridge_cal_key]

    # Select best regressor & classifier strictly on validation metrics (never test!)
    best_reg_key = "gbdt" if "gbdt" in trained_reg_objects else (next(iter(trained_reg_objects.keys()), None))
    if val_metrics_reg:
        valid_reg_candidates = {k: v["mae"] for k, v in val_metrics_reg.items() if "mae" in v and k in trained_reg_objects}
        if valid_reg_candidates:
            best_reg_key = min(valid_reg_candidates, key=valid_reg_candidates.get)
    if best_reg_key and best_reg_key in trained_reg_objects:
        best_reg_obj = trained_reg_objects[best_reg_key]
        best_reg_obj.artifact_metadata_["selection_role"] = "validation_selected_best_regressor"
        joblib.dump(best_reg_obj, out_dir / "best_regressor.joblib")
        joblib.dump(best_reg_obj, out_dir / f"{best_reg_key}.joblib")

    best_clf_key = "calibrated_gb_platt" if "calibrated_gb_platt" in trained_clf_objects else (next(iter(trained_clf_objects.keys()), None))
    if val_metrics_clf:
        valid_clf_candidates = {k: v["brier_score"] for k, v in val_metrics_clf.items() if "brier_score" in v and k in trained_clf_objects}
        if valid_clf_candidates:
            best_clf_key = min(valid_clf_candidates, key=valid_clf_candidates.get)
    if best_clf_key and best_clf_key in trained_clf_objects:
        best_clf_obj = trained_clf_objects[best_clf_key]
        best_clf_obj.artifact_metadata_["selection_role"] = "validation_selected_best_classifier"
        joblib.dump(best_clf_obj, out_dir / "best_classifier.joblib")
        joblib.dump(best_clf_obj, out_dir / f"{best_clf_key}.joblib")

    # Export side-by-side Split Conformal diagnostics (frozen predictors evaluated read-only on ID/OOD)
    conformal_diag = _export_conformal_diagnostics(
        out_path=out_dir / "conformal_diagnostics.json",
        trained_clf_objects=trained_clf_objects,
        X=X,
        y_nadir=y_nadir,
        partitions=partitions,
        ood_types=extra_meta.get("ood_type"),
        n_train=len(idx_train),
        n_val=len(idx_val),
        threshold_hz=parsed.threshold,
        alpha=0.05,
    )

    # Subgroup breakdown & probability threshold safety sweep on held-out test
    subgroup_rows: List[Dict[str, Any]] = []
    threshold_sweep_rows: List[Dict[str, Any]] = []
    ref_reg = trained_reg_objects.get("gbdt") or (trained_reg_objects.get(best_reg_key) if best_reg_key else None)
    ref_clf = trained_clf_objects.get("calibrated_gb_platt") or (trained_clf_objects.get(best_clf_key) if best_clf_key else None)

    if ref_reg is not None and ref_clf is not None and len(idx_test) > 0:
        test_meta = {k: v[idx_test] for k, v in extra_meta.items()}
        y_pred_te_nadir = ref_reg.predict(X_test_df)
        p_pred_te_sec = ref_clf.predict_proba(X_test_df)[:, 1]
        subgroup_rows = _compute_subgroup_breakdown(
            y_test_nadir, y_pred_te_nadir, y_test_sec, p_pred_te_sec, test_meta, threshold=parsed.threshold
        )
        threshold_sweep_rows = evaluate_probability_threshold_sweep(
            y_test_sec, p_pred_te_sec, thresholds=[0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
        )

    if reg_rows:
        df_reg = pd.DataFrame(reg_rows)
        df_reg.to_csv(tables_dir / "nadir_regression.csv", index=False)
        (tables_dir / "nadir_regression.md").write_text(_df_to_markdown(df_reg), encoding="utf-8")

    if clf_rows:
        df_clf = pd.DataFrame(clf_rows)
        df_clf.to_csv(tables_dir / "security_classification.csv", index=False)
        (tables_dir / "security_classification.md").write_text(_df_to_markdown(df_clf), encoding="utf-8")

    if model_cfg_rows:
        df_mcfg = pd.DataFrame(model_cfg_rows)
        df_mcfg.to_csv(tables_dir / "model_configurations.csv", index=False)
        (tables_dir / "model_configurations.md").write_text(_df_to_markdown(df_mcfg), encoding="utf-8")

    if cal_comp_rows:
        df_cal = pd.DataFrame(cal_comp_rows)
        df_cal.to_csv(tables_dir / "calibration_comparison.csv", index=False)
        (tables_dir / "calibration_comparison.md").write_text(_df_to_markdown(df_cal), encoding="utf-8")

    if subgroup_rows:
        df_sub = pd.DataFrame(subgroup_rows)
        df_sub.to_csv(tables_dir / "subgroup_performance.csv", index=False)
        (tables_dir / "subgroup_performance.md").write_text(_df_to_markdown(df_sub), encoding="utf-8")

    if threshold_sweep_rows:
        df_thr = pd.DataFrame(threshold_sweep_rows)
        df_thr.to_csv(tables_dir / "threshold_sweep_safety.csv", index=False)
        (tables_dir / "threshold_sweep_safety.md").write_text(_df_to_markdown(df_thr), encoding="utf-8")

    primary_cal_info = test_metrics_clf.get("calibrated_gb", {})
    hyperparameter_tuning_summary: Dict[str, Any] = {
        "protocol": "strict_train_to_val_grid_search_then_refit_train_val",
        "n_train": int(len(idx_train)),
        "n_val": int(len(idx_val)),
        "n_refit": int(len(X_full_df)),
        "regressor_selection_metric": "val_mae_hz",
        "classifier_selection_metric": "val_brier_score",
        "test_and_ood_touched": False,
        "models": tuning_models_record,
    }

    training_metadata: Dict[str, Any] = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "git_commit": git_commit,
        "features_sha256": feat_sha256,
        "protocol": split_protocol,
        "equalized_train_val_refit": bool(use_full_pool),
        "seed": int(parsed.seed),
        "threshold_hz": float(parsed.threshold),
        "n_features": int(X.shape[1]),
        "feature_names": feature_names,
        "partition_counts": part_counts,
        "train_ids": [str(s) for s in scenario_ids[idx_train]],
        "val_ids": [str(s) for s in scenario_ids[idx_val]],
        "test_ids": [str(s) for s in scenario_ids[idx_test]],
        "hyperparameters": hyperparams_record,
        "hyperparameter_tuning": hyperparameter_tuning_summary,
        "conformal_diagnostics_path": "models/conformal_diagnostics.json",
        "conformal_summary": {
            "protocol": conformal_diag["protocol"],
            "n_cal": conformal_diag["n_cal"],
            "alpha": conformal_diag["alpha"],
            "finite_sample_guarantee": conformal_diag["finite_sample_guarantee"],
        },
        "val_selected_best_regressor": best_reg_key,
        "val_selected_best_classifier": best_clf_key,
        "calibration_method": parsed.calibration,
        "effective_calibration_method": primary_cal_info.get("effective_method", parsed.calibration),
        "calibration_fallback_used": primary_cal_info.get("fallback_used", False),
        "n_cal": primary_cal_info.get("n_cal", int(len(idx_val))),
        "software_versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
        },
        "val_metrics": {
            "regression": val_metrics_reg,
            "classification": val_metrics_clf,
        },
        "test_metrics": {
            "regression": test_metrics_reg,
            "classification": test_metrics_clf,
        },
        "subgroup_test_metrics": subgroup_rows,
        "threshold_sweep_test": threshold_sweep_rows,
        # Top-level model keys preserved for backward-compatible callers
        **test_metrics_reg,
        **{k: v for k, v in test_metrics_clf.items()},
    }

    with open(out_dir / "training_metrics.json", "w", encoding="utf-8") as f:
        json.dump(training_metadata, f, indent=2)

    logger.info(
        "Training completed cleanly (train=%d, val=%d, test=%d; best_reg=%s, best_clf=%s).",
        len(idx_train),
        len(idx_val),
        len(idx_test),
        best_reg_key,
        best_clf_key,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
