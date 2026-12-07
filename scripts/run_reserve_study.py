#!/usr/bin/env python3
"""Reserve-adequacy sweep across governor headroom limits (10%, 15%, 20%, nameplate only).

Evaluates physical frequency-nadir arrest, governor saturation, and linear vs.
nonlinear ML generalization across the full 750-scenario IEEE 39-bus grid
(148 train / 70 val / 52 ID test / 480 OOD test at T_obs = 1.0 s).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import logging
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from pmu_fsa.features.extractor import CANONICAL_FEATURE_NAMES, FeatureExtractor
from pmu_fsa.models.regressors import (
    AnalyticalSwingNadirRegressor,
    DecisionTreeNadirRegressor,
    GradientBoostingNadirRegressor,
    HistGradientBoostingNadirRegressor,
    LinearNadirRegressor,
    MLPNadirRegressor,
    PhysicsSFRNadirRegressor,
    RandomForestNadirRegressor,
    SVRNadirRegressor,
)
from pmu_fsa.pipeline.run_experiments import ExperimentConfig
from pmu_fsa.simulation.dynamic_engine import DynamicSimulator
from pmu_fsa.simulation.ieee39_data import DEFAULT_RESERVE_MARGIN, GENERATOR_BUSES
from pmu_fsa.simulation.renewables import RenewablePenetrationConfig
from pmu_fsa.simulation.scenario_generator import (
    DEFAULT_LOAD_SCALES,
    DEFAULT_LOSS_FRACTIONS,
    DEFAULT_PENETRATIONS,
    GEN_CAPACITIES_MW,
    ScenarioGenerator,
    _init_sim_worker,
    _scenario_seed_offset,
    assign_scenario_partition,
    create_scenario_id,
    parse_reserve_margin,
)

logger = logging.getLogger("run_reserve_study")

DEFAULT_MARGINS: Tuple[str, ...] = ("0.10", "0.15", "0.20", "unlimited")
RIDGE_ALPHA_GRID: Tuple[float, ...] = (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 5.0)


def _get_study_tuning_grids() -> Dict[str, Dict[str, Any]]:
    """Matched train->val hyperparameter grids aligned identically with scripts/train_models.py."""
    return {
        "analytical": {
            "display_name": "Poly Swing Surrogate",
            "candidates": [{"alpha": a} for a in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)],
        },
        "linear": {
            "display_name": "Ridge Linear Regression",
            "candidates": [{"alpha": a} for a in RIDGE_ALPHA_GRID],
        },
        "dt": {
            "display_name": "Decision Tree (CART)",
            "candidates": [
                {"max_depth": d, "min_samples_leaf": leaf}
                for d in (3, 5, 8, None)
                for leaf in (1, 3)
            ],
        },
        "rf": {
            "display_name": "Random Forest",
            "candidates": [
                {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf}
                for n in (100, 200)
                for d in (10, None)
                for leaf in (1, 2)
            ],
        },
        "gbdt": {
            "display_name": "Gradient Boosting (GBDT)",
            "candidates": [
                {"n_estimators": n, "learning_rate": lr, "max_depth": d}
                for n in (100, 200)
                for lr in (0.05, 0.08, 0.12)
                for d in (3, 4)
            ],
        },
        "lgbm": {
            "display_name": "HistGradientBoosting (sklearn)",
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
            "candidates": [
                {"hidden_layer_sizes": h, "alpha": a}
                for h in ((32,), (64, 32), (64, 64))
                for a in (1e-4, 1e-3, 1e-2)
            ],
        },
        "svr": {
            "display_name": "SVR (RBF)",
            "candidates": [
                {"C": c, "epsilon": eps, "gamma": "scale"}
                for c in (1.0, 10.0, 100.0)
                for eps in (0.001, 0.005, 0.02)
            ],
        },
    }


def _make_study_estimator(
    m_key: str,
    hp: Dict[str, Any],
    clip_bounds: Tuple[float, float],
    seed: int,
) -> Any:
    if m_key == "physics_sfr":
        return PhysicsSFRNadirRegressor(clip_bounds=clip_bounds)
    if m_key == "analytical":
        return AnalyticalSwingNadirRegressor(alpha=float(hp["alpha"]), clip_bounds=clip_bounds)
    if m_key == "linear":
        return LinearNadirRegressor(alpha=float(hp["alpha"]), clip_bounds=clip_bounds)
    if m_key == "dt":
        return DecisionTreeNadirRegressor(
            max_depth=hp["max_depth"],
            min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
            random_state=seed,
            clip_bounds=clip_bounds,
        )
    if m_key == "rf":
        return RandomForestNadirRegressor(
            n_estimators=int(hp["n_estimators"]),
            max_depth=hp["max_depth"],
            min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
            random_state=seed,
            clip_bounds=clip_bounds,
        )
    if m_key == "gbdt":
        return GradientBoostingNadirRegressor(
            n_estimators=int(hp["n_estimators"]),
            learning_rate=float(hp["learning_rate"]),
            max_depth=int(hp["max_depth"]),
            random_state=seed,
            clip_bounds=clip_bounds,
        )
    if m_key == "lgbm":
        return HistGradientBoostingNadirRegressor(
            n_estimators=int(hp["n_estimators"]),
            learning_rate=float(hp["learning_rate"]),
            num_leaves=int(hp["num_leaves"]),
            max_depth=hp["max_depth"],
            min_child_samples=int(hp.get("min_child_samples", 5)),
            random_state=seed,
            clip_bounds=clip_bounds,
        )
    if m_key == "mlp":
        return MLPNadirRegressor(
            hidden_layer_sizes=tuple(int(h) for h in hp["hidden_layer_sizes"]),
            alpha=float(hp["alpha"]),
            random_state=seed,
            clip_bounds=clip_bounds,
        )
    if m_key == "svr":
        return SVRNadirRegressor(
            C=float(hp["C"]),
            epsilon=float(hp["epsilon"]),
            gamma=hp.get("gamma", "scale"),
            clip_bounds=clip_bounds,
        )
    raise ValueError(f"Unknown reserve-study regressor key '{m_key}'")


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (bool, np.bool_)):
                vals.append(str(bool(v)))
            elif isinstance(v, (int, np.integer)):
                vals.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                vals.append("-" if (math.isnan(float(v)) or math.isinf(float(v))) else f"{float(v):.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _margin_label(rm: Optional[float]) -> str:
    return "Nameplate only" if rm is None else f"{int(round(rm * 100.0))}%"


def _margin_key(rm: Optional[float]) -> str:
    return "unlimited" if rm is None else f"r{int(round(rm * 100.0))}"


def _build_grid_combos(cfg: ExperimentConfig) -> List[Tuple[int, float, float, float, float, int, str, str, str]]:
    buses = list(cfg.gen_buses) if cfg.gen_buses else list(GENERATOR_BUSES)
    lfs = list(cfg.loss_fractions) if cfg.loss_fractions else list(DEFAULT_LOSS_FRACTIONS)
    rens = list(cfg.penetrations) if cfg.penetrations else list(DEFAULT_PENETRATIONS)
    loads = list(cfg.load_scales) if cfg.load_scales else list(DEFAULT_LOAD_SCALES)

    seen_counts: Dict[Tuple[int, int, int, int], int] = {}
    combos: List[Tuple[int, float, float, float, float, int, str, str, str]] = []
    for bus in buses:
        nom_p = GEN_CAPACITIES_MW.get(int(bus), 500.0)
        for lf in lfs:
            p_loss_nom = nom_p * float(lf)
            for p_ren in rens:
                for ld in loads:
                    key = (
                        int(bus),
                        int(round(p_loss_nom)),
                        int(round(float(p_ren) * 100)),
                        int(round(float(ld) * 100)),
                    )
                    rep_idx = seen_counts.get(key, 0)
                    seen_counts[key] = rep_idx + 1
                    scen_id = create_scenario_id(bus, p_loss_nom, p_ren, ld, rep_idx)
                    part, ood_type = assign_scenario_partition(p_ren, ld, scen_id, return_ood_type=True)
                    combos.append((
                        int(bus),
                        float(lf),
                        float(p_loss_nom),
                        float(p_ren),
                        float(ld),
                        rep_idx,
                        scen_id,
                        part,
                        ood_type,
                    ))
    return combos


def _simulate_and_extract_worker(payload: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    """Simulate one scenario and return compact causal features + saturation metadata."""
    gen_kwargs, call_kwargs = payload
    t_obs = float(call_kwargs.pop("t_obs"))
    t_max = float(gen_kwargs["t_span"][1])
    t_disturb = float(gen_kwargs["t_disturb"])
    f_nominal = float(gen_kwargs["f_nominal"])

    gen = ScenarioGenerator(**gen_kwargs)
    raw_traj, pmu_traj = gen.generate_single_scenario(**call_kwargs, return_raw=True)
    raw_meta = raw_traj["metadata"]

    fe = FeatureExtractor(t_obs=t_obs, f_nominal=f_nominal, strict_nadir=True)
    feat_dict = fe.extract_features_dict(pmu_traj, t_obs=t_obs)
    feat_vec = np.array([float(feat_dict[c]) for c in CANONICAL_FEATURE_NAMES], dtype=float)

    pm = np.asarray(raw_traj["generator_powers"], dtype=float)
    ts = np.asarray(raw_traj["timestamps"], dtype=float)
    pmax_post = np.asarray(raw_meta.get("Pmax_post_pu", np.full(pm.shape[1], np.inf)), dtype=float)
    post_mask = ts >= t_disturb
    online = np.isfinite(pmax_post) & (pmax_post > 0.0)
    if np.any(online):
        unit_sat = np.any(pm[post_mask][:, online] >= pmax_post[online] - 1e-4, axis=0)
        n_sat_units = int(np.sum(unit_sat))
    else:
        n_sat_units = 0

    gt_nadir = float(raw_meta["ground_truth_nadir"])
    gt_t_nadir = float(raw_meta["ground_truth_t_nadir"])
    return {
        "scenario_id": str(raw_meta["scenario_id"]),
        "partition": str(raw_meta["partition"]),
        "ood_type": str(raw_meta["ood_type"]),
        "features": np.asarray(feat_vec, dtype=float),
        "ground_truth_nadir": gt_nadir,
        "ground_truth_t_nadir": gt_t_nadir,
        "is_secure": int(raw_meta["is_secure"]),
        "is_saturated": bool(n_sat_units > 0),
        "n_units_saturated": n_sat_units,
        "max_pm_excess_pu": float(raw_meta.get("max_pm_excess_pu", 0.0)),
        "is_non_arresting": bool(gt_t_nadir >= t_max - 0.05),
    }


def _rating_basis_worker(payload: Tuple[str, Optional[float], Dict[str, Any], Tuple]) -> Dict[str, Any]:
    """One scenario under a given active-power rating basis: nadir, arrest and security only."""
    basis, rm, sim_cfg, combo = payload
    bus, lf, p_loss_nom, p_ren, ld, _rep, scen_id, partition, _ood = combo
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        sim = DynamicSimulator(
            load_scaling=float(ld),
            renewable_config=RenewablePenetrationConfig(p_ren=float(p_ren)),
            macro_intertie=bool(sim_cfg["macro_intertie"]),
            f_nominal=float(sim_cfg["f_nominal"]),
            security_threshold_hz=float(sim_cfg["security_threshold_hz"]),
            reserve_margin=rm,
            rating_basis=basis,
        )
        res = sim.simulate(
            t_span=(0.0, float(sim_cfg["t_max"])),
            t_disturb=float(sim_cfg["t_disturb"]),
            tripped_bus=int(bus),
            p_loss_mw=float(p_loss_nom),
            fps=int(sim_cfg["fps"]),
            loss_fraction=float(lf),
        )
    md = res["metadata"]
    pm = np.asarray(res["generator_powers"], dtype=float)
    ts = np.asarray(res["timestamps"], dtype=float)
    pmax_post = np.asarray(md["Pmax_post_pu"], dtype=float)
    post = ts >= float(sim_cfg["t_disturb"])
    online = np.isfinite(pmax_post) & (pmax_post > 0.0)
    saturated = bool(np.any(pm[post][:, online] >= pmax_post[online] - 1e-4)) if np.any(online) else False
    return {
        "scenario_id": scen_id,
        "partition": partition,
        "load_scale": float(ld),
        "nadir": float(md["ground_truth_nadir"]),
        "t_nadir": float(md["ground_truth_t_nadir"]),
        "is_secure": int(md["is_secure"]),
        "saturated": saturated,
        "non_arresting": bool(float(md["ground_truth_t_nadir"]) >= float(sim_cfg["t_max"]) - 0.05),
    }


def _rating_basis_sensitivity(cfg: ExperimentConfig, combos: List[Tuple], workers: int) -> pd.DataFrame:
    """Shipped MVA-nameplate limit vs. MW capability sqrt(S^2 - Q0^2) at the design reserve margin."""
    rm = getattr(cfg, "reserve_margin", DEFAULT_RESERVE_MARGIN)
    sim_cfg = {
        "macro_intertie": bool(cfg.macro_intertie),
        "f_nominal": float(cfg.f_nominal),
        "security_threshold_hz": float(cfg.security_threshold_hz),
        "t_max": float(cfg.t_max),
        "t_disturb": float(cfg.t_disturb),
        "fps": int(cfg.fps),
    }
    out: Dict[str, List[Dict[str, Any]]] = {}
    for basis in ("mva", "capability"):
        payloads = [(basis, rm, sim_cfg, c) for c in combos]
        if workers <= 1:
            out[basis] = [_rating_basis_worker(p) for p in payloads]
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(payloads)), initializer=_init_sim_worker) as ex:
                out[basis] = list(ex.map(_rating_basis_worker, payloads, chunksize=8))
    base = {r["scenario_id"]: r for r in out["mva"]}
    rows: List[Dict[str, Any]] = []
    for basis, label in (("mva", "MVA nameplate (shipped)"), ("capability", "MW capability sqrt(S^2-Q0^2)")):
        recs = out[basis]
        flips = sum(1 for r in recs if r["is_secure"] != base[r["scenario_id"]]["is_secure"])
        d_nadir = [base[r["scenario_id"]]["nadir"] - r["nadir"] for r in recs]
        na_by_load = {}
        for r in recs:
            if r["non_arresting"]:
                key = f"{r['load_scale']:.2f}"
                na_by_load[key] = na_by_load.get(key, 0) + 1
        rows.append({
            "Rating_Basis": label,
            "Rating_Basis_Key": basis,
            "Reserve_Margin_Pct": round(100.0 * float(rm), 1) if rm is not None else "unlimited",
            "N_Scenarios": len(recs),
            "Secure_Count": int(sum(r["is_secure"] for r in recs)),
            "Saturated_Scenarios": int(sum(r["saturated"] for r in recs)),
            "Non_Arresting_Count": int(sum(r["non_arresting"] for r in recs)),
            "Non_Arresting_At_Max_Load": int(na_by_load.get(f"{max(r['load_scale'] for r in recs):.2f}", 0)),
            "Non_Arresting_Other_Loads": int(sum(v for k, v in na_by_load.items() if k != f"{max(r['load_scale'] for r in recs):.2f}")),
            "Label_Flips_vs_Shipped": int(flips),
            "Label_Flips_ID": int(sum(1 for r in recs if r["partition"] != "ood_test" and r["is_secure"] != base[r["scenario_id"]]["is_secure"])),
            "Max_Nadir_Deepening_Hz": round(float(max(d_nadir)), 4),
            "Lowest_Nadir_Hz": round(float(min(r["nadir"] for r in recs)), 4),
        })
    return pd.DataFrame(rows)


def _try_load_existing_margin_dataset(
    rm: Optional[float],
    cfg: ExperimentConfig,
    expected_n: int,
    project_root: Path,
) -> Optional[Dict[str, Any]]:
    """Reuse data/processed/features.npz + data/raw_sim/*.npz when verified to match rm."""
    manifest_path = project_root / getattr(cfg, "manifest_file", "data/manifest.json")
    feat_npz_path = project_root / cfg.processed_data_dir / "features.npz"
    raw_sim_dir = project_root / cfg.raw_sim_dir
    if not (manifest_path.exists() and feat_npz_path.exists() and raw_sim_dir.exists()):
        return None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    sim_cfg = manifest.get("simulation_config", {})
    if "turbine_reserve_margin" in sim_cfg:
        raw_man_rm = sim_cfg["turbine_reserve_margin"]
    elif "reserve_margin" in sim_cfg:
        raw_man_rm = sim_cfg["reserve_margin"]
    else:
        return None
    man_rm = parse_reserve_margin(raw_man_rm)
    if (rm is None) != (man_rm is None):
        return None
    if rm is not None and man_rm is not None and abs(float(rm) - float(man_rm)) > 1e-9:
        return None
    if int(manifest.get("total_scenarios", 0)) != expected_n:
        return None

    with np.load(feat_npz_path, allow_pickle=True) as d:
        X = np.asarray(d["X"], dtype=float)
        y_nadir = np.asarray(d["y_nadir"], dtype=float).ravel()
        y_secure = (
            np.asarray(d["y_secure"], dtype=int).ravel()
            if "y_secure" in d
            else (y_nadir >= float(cfg.security_threshold_hz)).astype(int)
        )
        partitions = np.asarray([str(p) for p in d["partitions"]])
        ood_types = np.asarray([str(o) for o in d["ood_types"]])
        scenario_ids = np.asarray([str(s) for s in d["scenario_ids"]])
        feat_names = [str(f) for f in d["feature_names"]]

    if len(X) != expected_n or feat_names != list(CANONICAL_FEATURE_NAMES):
        return None

    t_nadirs = np.zeros(expected_n, dtype=float)
    sat_flags = np.zeros(expected_n, dtype=bool)
    n_sat_units = np.zeros(expected_n, dtype=int)
    max_pm_excess = np.zeros(expected_n, dtype=float)
    non_arrest = np.zeros(expected_n, dtype=bool)

    for idx, sid in enumerate(scenario_ids):
        sim_fp = raw_sim_dir / f"{sid}.npz"
        if not sim_fp.exists():
            return None
        with np.load(sim_fp, allow_pickle=True) as sd:
            pm = np.asarray(sd["generator_powers"], dtype=float)
            ts = np.asarray(sd["timestamps"], dtype=float)
            raw_m = sd["metadata"].item()
            meta = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
            if "reserve_margin" not in meta or not bool(meta.get("dense_nadir_refined", False)):
                return None
            scen_rm = parse_reserve_margin(meta["reserve_margin"])
            if (rm is None) != (scen_rm is None):
                return None
            if rm is not None and scen_rm is not None and abs(float(rm) - float(scen_rm)) > 1e-9:
                return None
            pmax_post = np.asarray(meta.get("Pmax_post_pu", np.full(pm.shape[1], np.inf)), dtype=float)
            t_d = float(meta.get("t_disturb", cfg.t_disturb))
            post_mask = ts >= t_d
            online = np.isfinite(pmax_post) & (pmax_post > 0.0)
            if np.any(online):
                cnt = int(np.sum(np.any(pm[post_mask][:, online] >= pmax_post[online] - 1e-4, axis=0)))
            else:
                cnt = 0
            tn = float(meta["ground_truth_t_nadir"])
            t_nadirs[idx] = tn
            sat_flags[idx] = cnt > 0
            n_sat_units[idx] = cnt
            max_pm_excess[idx] = float(meta.get("max_pm_excess_pu", 0.0))
            non_arrest[idx] = tn >= float(cfg.t_max) - 0.05

    return {
        "X": X,
        "y_nadir": y_nadir,
        "y_secure": y_secure,
        "partitions": partitions,
        "ood_types": ood_types,
        "scenario_ids": scenario_ids,
        "t_nadir": t_nadirs,
        "is_saturated": sat_flags,
        "n_units_saturated": n_sat_units,
        "max_pm_excess_pu": max_pm_excess,
        "is_non_arresting": non_arrest,
        "reused_existing": True,
    }


def _simulate_margin_dataset(
    rm: Optional[float],
    cfg: ExperimentConfig,
    combos: List[Tuple[int, float, float, float, float, int, str, str, str]],
    seed: int,
    workers: int,
) -> Dict[str, Any]:
    gen_kwargs: Dict[str, Any] = {
        "fps": int(cfg.fps),
        "t_span": (0.0, float(cfg.t_max)),
        "t_disturb": float(cfg.t_disturb),
        "security_threshold_hz": float(cfg.security_threshold_hz),
        "macro_intertie": bool(cfg.macro_intertie),
        "f_nominal": float(cfg.f_nominal),
        "noise_config": None,
        "seed": int(seed),
        "reserve_margin": rm,
    }

    payloads: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for idx, (bus, lf, p_loss_nom, p_ren, ld, rep_idx, scen_id, _, _) in enumerate(combos):
        offset = _scenario_seed_offset(scen_id) + idx
        call_kwargs: Dict[str, Any] = {
            "tripped_bus": bus,
            "p_loss_mw": p_loss_nom,
            "renewable_penetration": p_ren,
            "load_scale": ld,
            "rep_idx": rep_idx,
            "inject_noise": False,
            "noise_config": None,
            "loss_fraction": lf,
            "seed_offset": offset,
            "observed_buses": None,
            "t_obs": float(cfg.t_obs),
        }
        payloads.append((gen_kwargs, call_kwargs))

    if workers <= 1 or len(payloads) <= 1:
        records = [_simulate_and_extract_worker(p) for p in payloads]
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, len(payloads)),
            initializer=_init_sim_worker,
        ) as executor:
            records = list(executor.map(_simulate_and_extract_worker, payloads))

    # Match alphabetical scenario_id ordering of extract_features.py so reuse and fresh sim align identically
    records.sort(key=lambda r: r["scenario_id"])

    return {
        "X": np.vstack([r["features"] for r in records]),
        "y_nadir": np.array([r["ground_truth_nadir"] for r in records], dtype=float),
        "y_secure": np.array([r["is_secure"] for r in records], dtype=int),
        "partitions": np.array([r["partition"] for r in records], dtype=str),
        "ood_types": np.array([r["ood_type"] for r in records], dtype=str),
        "scenario_ids": np.array([r["scenario_id"] for r in records], dtype=str),
        "t_nadir": np.array([r["ground_truth_t_nadir"] for r in records], dtype=float),
        "is_saturated": np.array([r["is_saturated"] for r in records], dtype=bool),
        "n_units_saturated": np.array([r["n_units_saturated"] for r in records], dtype=int),
        "max_pm_excess_pu": np.array([r["max_pm_excess_pu"] for r in records], dtype=float),
        "is_non_arresting": np.array([r["is_non_arresting"] for r in records], dtype=bool),
        "reused_existing": False,
    }


def _eval_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    diff = y_pred - y_true
    abs_err = np.abs(diff)
    y_var = float(np.var(y_true))
    r2 = float(r2_score(y_true, y_pred)) if y_var > 1e-12 else 0.0
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(float(np.mean(diff ** 2)))),
        "bias": float(np.mean(diff)),
        "p95_ae": float(np.percentile(abs_err, 95.0)),
        "r2": r2,
    }


def _build_study_regressors(
    selected_alpha: float,
    clip_bounds: Tuple[float, float],
    seed: int,
) -> List[Tuple[str, str, Any]]:
    return [
        ("physics_sfr", "Physics SFR (Closed-Form)", PhysicsSFRNadirRegressor(clip_bounds=clip_bounds)),
        ("linear", "Ridge Linear Regression", LinearNadirRegressor(alpha=selected_alpha, clip_bounds=clip_bounds)),
        ("analytical", "Poly Swing Surrogate", AnalyticalSwingNadirRegressor(alpha=1e-2, clip_bounds=clip_bounds)),
        ("gbdt", "Gradient Boosting (GBDT)", GradientBoostingNadirRegressor(n_estimators=100, learning_rate=0.08, max_depth=4, random_state=seed, clip_bounds=clip_bounds)),
        ("rf", "Random Forest", RandomForestNadirRegressor(n_estimators=100, max_depth=10, random_state=seed, clip_bounds=clip_bounds)),
        ("lgbm", "HistGradientBoosting (sklearn)", HistGradientBoostingNadirRegressor(n_estimators=100, learning_rate=0.08, num_leaves=15, max_depth=5, random_state=seed, clip_bounds=clip_bounds)),
        ("dt", "Decision Tree (CART)", DecisionTreeNadirRegressor(max_depth=5, random_state=seed, clip_bounds=clip_bounds)),
        (
            "mlp",
            "MLP Regressor",
            TransformedTargetRegressor(
                regressor=Pipeline([
                    ("scaler", StandardScaler()),
                    ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), solver="lbfgs", alpha=1e-2, max_iter=2000, random_state=seed)),
                ]),
                transformer=StandardScaler(),
            ),
        ),
        (
            "svr",
            "SVR (RBF)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("svr", SVR(kernel="rbf", C=10.0, epsilon=0.005)),
            ]),
        ),
    ]


def _evaluate_margin(
    rm: Optional[float],
    ds: Dict[str, Any],
    seed: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    X_df = pd.DataFrame(ds["X"], columns=CANONICAL_FEATURE_NAMES)
    y = ds["y_nadir"]
    parts = ds["partitions"]
    ood_types = ds["ood_types"]

    tr_mask = parts == "train"
    va_mask = parts == "val"
    trva_mask = tr_mask | va_mask
    te_mask = parts == "test"
    ood_mask = parts == "ood_test"
    ood_res_mask = ood_types == "ood_res"
    ood_load_mask = ood_types == "ood_load"
    ood_comb_mask = ood_types == "ood_combined"

    X_tr, y_tr = X_df.loc[tr_mask], y[tr_mask]
    X_va, y_va = X_df.loc[va_mask], y[va_mask]
    # Use identical concat([train, val]) row ordering as scripts/train_models.py so
    # stochastic learners (RF/MLP) at 20% match nadir_regression.csv identically.
    X_trva = pd.concat([X_tr, X_va], axis=0, ignore_index=True)
    y_trva = np.concatenate([y_tr, y_va])
    X_te, y_te = X_df.loc[te_mask], y[te_mask]
    X_ood, y_ood = X_df.loc[ood_mask], y[ood_mask]
    X_res, y_res = X_df.loc[ood_res_mask], y[ood_res_mask]
    X_ld, y_ld = X_df.loc[ood_load_mask], y[ood_load_mask]
    X_cb, y_cb = X_df.loc[ood_comb_mask], y[ood_comb_mask]

    min_nadir = float(np.min(y))
    clip_low = min(45.0, float(math.floor(min_nadir)) - 1.0)
    clip_bounds = (clip_low, 50.5)

    # Matched validation hyperparameter tuning strictly on train -> val (NEVER touching test or OOD)
    grids = _get_study_tuning_grids()
    selected_hps: Dict[str, Dict[str, Any]] = {}
    val_metrics_by_key: Dict[str, Dict[str, float]] = {}

    model_order: List[Tuple[str, str]] = [
        ("physics_sfr", "Physics SFR (Closed-Form)"),
        ("linear", "Ridge Linear Regression"),
        ("analytical", "Poly Swing Surrogate"),
        ("gbdt", "Gradient Boosting (GBDT)"),
        ("rf", "Random Forest"),
        ("lgbm", "HistGradientBoosting (sklearn)"),
        ("dt", "Decision Tree (CART)"),
        ("mlp", "MLP Regressor"),
        ("svr", "SVR (RBF)"),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m_key, _ in model_order:
            if m_key == "physics_sfr":
                est_sfr = _make_study_estimator(m_key, {}, clip_bounds, seed)
                est_sfr.fit(X_tr, y_tr)
                p_va = np.clip(np.asarray(est_sfr.predict(X_va), dtype=float).ravel(), clip_bounds[0], clip_bounds[1])
                selected_hps[m_key] = {}
                val_metrics_by_key[m_key] = _eval_reg_metrics(y_va, p_va)
                continue
            best_mae = float("inf")
            best_hp = dict(grids[m_key]["candidates"][0])
            best_val_m: Dict[str, float] = {}
            for cand_hp in grids[m_key]["candidates"]:
                cand_est = _make_study_estimator(m_key, cand_hp, clip_bounds, seed)
                cand_est.fit(X_tr, y_tr)
                p_va = np.clip(np.asarray(cand_est.predict(X_va), dtype=float).ravel(), clip_bounds[0], clip_bounds[1])
                vm = _eval_reg_metrics(y_va, p_va)
                if vm["mae"] < best_mae - 1e-12:
                    best_mae = vm["mae"]
                    best_hp = dict(cand_hp)
                    best_val_m = vm
            selected_hps[m_key] = best_hp
            val_metrics_by_key[m_key] = best_val_m

    selected_alpha = float(selected_hps["linear"]["alpha"])
    label = _margin_label(rm)
    rm_pct_val = float("inf") if rm is None else round(rm * 100.0, 1)

    model_rows: List[Dict[str, Any]] = []
    by_key: Dict[str, Dict[str, Any]] = {}

    for m_key, m_disp in model_order:
        val_m = val_metrics_by_key[m_key]

        # 2. Final fit strictly on train+val (N=218) -> evaluate on ID test & OOD regimes
        final_est = _make_study_estimator(m_key, selected_hps[m_key], clip_bounds, seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_est.fit(X_trva, y_trva)
            p_te = np.clip(np.asarray(final_est.predict(X_te), dtype=float).ravel(), clip_bounds[0], clip_bounds[1])
            p_ood = np.clip(np.asarray(final_est.predict(X_ood), dtype=float).ravel(), clip_bounds[0], clip_bounds[1])
            p_res = np.clip(np.asarray(final_est.predict(X_res), dtype=float).ravel(), clip_bounds[0], clip_bounds[1])
            p_ld = np.clip(np.asarray(final_est.predict(X_ld), dtype=float).ravel(), clip_bounds[0], clip_bounds[1])
            p_cb = np.clip(np.asarray(final_est.predict(X_cb), dtype=float).ravel(), clip_bounds[0], clip_bounds[1])

        id_m = _eval_reg_metrics(y_te, p_te)
        ood_m = _eval_reg_metrics(y_ood, p_ood)
        res_m = _eval_reg_metrics(y_res, p_res)
        ld_m = _eval_reg_metrics(y_ld, p_ld)
        cb_m = _eval_reg_metrics(y_cb, p_cb)

        rec = {
            "Reserve_Margin": label,
            "Reserve_Margin_Key": _margin_key(rm),
            "Model_Key": m_key,
            "Model": m_disp,
            "Val_MAE_Hz": round(val_m["mae"], 4),
            "ID_MAE_Hz": round(id_m["mae"], 4),
            "ID_RMSE_Hz": round(id_m["rmse"], 4),
            "ID_R2": round(id_m["r2"], 4),
            "ID_P95_AE_Hz": round(id_m["p95_ae"], 4),
            "OOD_All_MAE_Hz": round(ood_m["mae"], 4),
            "OOD_All_RMSE_Hz": round(ood_m["rmse"], 4),
            "OOD_All_R2": round(ood_m["r2"], 4),
            "OOD_All_P95_AE_Hz": round(ood_m["p95_ae"], 4),
            "OOD_RES_MAE_Hz": round(res_m["mae"], 4),
            "OOD_Load_MAE_Hz": round(ld_m["mae"], 4),
            "OOD_Combined_MAE_Hz": round(cb_m["mae"], 4),
        }
        model_rows.append(rec)
        by_key[m_key] = rec

    best_id_key = min(by_key.keys(), key=lambda k: by_key[k]["ID_MAE_Hz"])
    best_ood_key = min(by_key.keys(), key=lambda k: by_key[k]["OOD_All_MAE_Hz"])
    ridge_id = by_key["linear"]["ID_MAE_Hz"]
    gbdt_id = by_key["gbdt"]["ID_MAE_Hz"]
    ridge_ood = by_key["linear"]["OOD_All_MAE_Hz"]
    gbdt_ood = by_key["gbdt"]["OOD_All_MAE_Hz"]

    sweep_row: Dict[str, Any] = {
        "Reserve_Margin": label,
        "Reserve_Margin_Key": _margin_key(rm),
        "Reserve_Margin_Pct_Label": "unlimited" if rm is None else f"{rm_pct_val:.1f}",
        "N_Scenarios": int(len(y)),
        "Lowest_Nadir_Hz": round(min_nadir, 4),
        "Median_Nadir_Hz": round(float(np.median(y)), 4),
        "Max_t_nadir_s": round(float(np.max(ds["t_nadir"])), 2),
        "Saturated_Scenarios": int(np.sum(ds["is_saturated"])),
        "Max_Units_Saturated": int(np.max(ds["n_units_saturated"])) if len(ds["n_units_saturated"]) else 0,
        "Non_Arresting_Count": int(np.sum(ds["is_non_arresting"])),
        "Max_Pm_Excess_pu": round(float(np.max(ds["max_pm_excess_pu"])), 8),
        "Secure_Count": int(np.sum(ds["y_secure"] == 1)),
        "Ridge_Alpha": float(selected_alpha),
        "Physics_SFR_ID_MAE_Hz": by_key["physics_sfr"]["ID_MAE_Hz"],
        "Ridge_ID_MAE_Hz": ridge_id,
        "Analytical_ID_MAE_Hz": by_key["analytical"]["ID_MAE_Hz"],
        "GBDT_ID_MAE_Hz": gbdt_id,
        "RF_ID_MAE_Hz": by_key["rf"]["ID_MAE_Hz"],
        "LGBM_ID_MAE_Hz": by_key["lgbm"]["ID_MAE_Hz"],
        "DT_ID_MAE_Hz": by_key["dt"]["ID_MAE_Hz"],
        "MLP_ID_MAE_Hz": by_key["mlp"]["ID_MAE_Hz"],
        "SVR_ID_MAE_Hz": by_key["svr"]["ID_MAE_Hz"],
        "Physics_SFR_OOD_MAE_Hz": by_key["physics_sfr"]["OOD_All_MAE_Hz"],
        "Ridge_OOD_MAE_Hz": ridge_ood,
        "Analytical_OOD_MAE_Hz": by_key["analytical"]["OOD_All_MAE_Hz"],
        "GBDT_OOD_MAE_Hz": gbdt_ood,
        "RF_OOD_MAE_Hz": by_key["rf"]["OOD_All_MAE_Hz"],
        "LGBM_OOD_MAE_Hz": by_key["lgbm"]["OOD_All_MAE_Hz"],
        "DT_OOD_MAE_Hz": by_key["dt"]["OOD_All_MAE_Hz"],
        "MLP_OOD_MAE_Hz": by_key["mlp"]["OOD_All_MAE_Hz"],
        "SVR_OOD_MAE_Hz": by_key["svr"]["OOD_All_MAE_Hz"],
        "Ridge_OOD_RES_MAE_Hz": by_key["linear"]["OOD_RES_MAE_Hz"],
        "GBDT_OOD_RES_MAE_Hz": by_key["gbdt"]["OOD_RES_MAE_Hz"],
        "Ridge_OOD_Load_MAE_Hz": by_key["linear"]["OOD_Load_MAE_Hz"],
        "GBDT_OOD_Load_MAE_Hz": by_key["gbdt"]["OOD_Load_MAE_Hz"],
        "Ridge_to_GBDT_ID_Ratio": round(ridge_id / max(1e-6, gbdt_id), 2),
        "Ridge_to_GBDT_OOD_Ratio": round(ridge_ood / max(1e-6, gbdt_ood), 2),
        "Best_ID_Model": best_id_key,
        "Best_OOD_Model": best_ood_key,
    }
    return sweep_row, model_rows


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reserve-Adequacy Sweep Across Governor Headroom Limits (10%, 15%, 20%, nameplate only)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="configs/default_50hz.yaml", help="Experiment YAML/JSON config")
    parser.add_argument(
        "--margins",
        type=str,
        nargs="+",
        default=list(DEFAULT_MARGINS),
        help="Reserve margins to sweep (floats >= 0 or 'unlimited'/'none')",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel worker processes for deterministic ODE simulation",
    )
    parser.add_argument("--tables-dir", type=str, default="results/tables", help="Output tables directory")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed (defaults to config seed)")
    parser.add_argument("--force", action="store_true", help="Re-simulate all margins instead of reusing verified 20% dataset")
    parser.add_argument("--quiet", "-q", action="store_true", help="Quiet logging")
    return parser.parse_args(args)


def main(args: Optional[List[str]] = None) -> int:
    parsed = parse_args(args)
    logging.basicConfig(
        level=logging.WARNING if parsed.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = PROJECT_ROOT / parsed.config if not Path(parsed.config).is_absolute() else Path(parsed.config)
    cfg = ExperimentConfig.from_file(cfg_path)
    seed = int(parsed.seed) if parsed.seed is not None else int(cfg.seed)
    workers = max(1, int(parsed.workers))
    tables_dir = PROJECT_ROOT / parsed.tables_dir if not Path(parsed.tables_dir).is_absolute() else Path(parsed.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)

    margins = [parse_reserve_margin(m) for m in parsed.margins]
    combos = _build_grid_combos(cfg)
    expected_n = len(combos)

    sweep_rows: List[Dict[str, Any]] = []
    all_model_rows: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    for rm in margins:
        lbl = _margin_label(rm)
        t0 = time.perf_counter()
        ds: Optional[Dict[str, Any]] = None
        if not parsed.force:
            ds = _try_load_existing_margin_dataset(rm, cfg, expected_n, PROJECT_ROOT)
        if ds is not None:
            logger.info("[%s] Reusing verified %d-scenario dataset from disk (%.2f s).", lbl, expected_n, time.perf_counter() - t0)
        else:
            logger.info("[%s] Simulating %d scenarios with %d worker(s)...", lbl, expected_n, workers)
            ds = _simulate_margin_dataset(rm, cfg, combos, seed=seed, workers=workers)
            logger.info(
                "[%s] Simulated & extracted %d scenarios in %.1f s (lowest=%.4f Hz, sat=%d, non_arrest=%d).",
                lbl,
                expected_n,
                time.perf_counter() - t0,
                float(np.min(ds["y_nadir"])),
                int(np.sum(ds["is_saturated"])),
                int(np.sum(ds["is_non_arresting"])),
            )

        sweep_row, model_rows = _evaluate_margin(rm, ds, seed=seed)
        sweep_rows.append(sweep_row)
        all_model_rows.extend(model_rows)
        logger.info(
            "[%s] Ridge ID=%.4f / OOD=%.4f Hz | GBDT ID=%.4f / OOD=%.4f Hz | RF ID=%.4f / OOD=%.4f Hz | SFR ID=%.4f / OOD=%.4f Hz",
            lbl,
            sweep_row["Ridge_ID_MAE_Hz"],
            sweep_row["Ridge_OOD_MAE_Hz"],
            sweep_row["GBDT_ID_MAE_Hz"],
            sweep_row["GBDT_OOD_MAE_Hz"],
            sweep_row["RF_ID_MAE_Hz"],
            sweep_row["RF_OOD_MAE_Hz"],
            sweep_row["Physics_SFR_ID_MAE_Hz"],
            sweep_row["Physics_SFR_OOD_MAE_Hz"],
        )

    df_sweep = pd.DataFrame(sweep_rows)
    df_models = pd.DataFrame(all_model_rows)

    df_sweep.to_csv(tables_dir / "reserve_adequacy_sweep.csv", index=False, lineterminator="\n")
    (tables_dir / "reserve_adequacy_sweep.md").write_text(_df_to_markdown(df_sweep), encoding="utf-8")

    df_models.to_csv(tables_dir / "reserve_adequacy_models.csv", index=False, lineterminator="\n")
    (tables_dir / "reserve_adequacy_models.md").write_text(_df_to_markdown(df_models), encoding="utf-8")

    t_rb = time.perf_counter()
    df_rb = _rating_basis_sensitivity(cfg, combos, workers)
    df_rb.to_csv(tables_dir / "rating_basis_sensitivity.csv", index=False, lineterminator="\n")
    (tables_dir / "rating_basis_sensitivity.md").write_text(_df_to_markdown(df_rb), encoding="utf-8")
    logger.info("Rating-basis sensitivity (MVA vs. MW capability) completed in %.1f s.", time.perf_counter() - t_rb)

    logger.info(
        "Reserve-adequacy study completed in %.1f s -> %s & %s",
        time.perf_counter() - t_start,
        tables_dir / "reserve_adequacy_sweep.csv",
        tables_dir / "reserve_adequacy_models.csv",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
