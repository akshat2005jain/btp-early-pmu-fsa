"""Live repository data, metrics, scenario trace, tracked-file, and AST API loader.

Zero empirical project metrics are hand-typed in the textbook. Every number,
count, p-value, latency profile, traced scenario breakdown, generator table,
tracked-file inventory, AST API catalog, and IEEE reference entry is extracted
directly from the live repository state at build time.
"""
from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

GUIDE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GUIDE_DIR.parents[1]

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pmu_fsa.features.extractor import CANONICAL_FEATURE_NAMES
from pmu_fsa.provenance import result_source_files, source_tree_sha256
from pmu_fsa.simulation.ieee39_data import (
    AREA_PARTITION,
    BASE_MVA,
    DEFAULT_RESERVE_MARGIN,
    GENERATOR_DATA,
    LOAD_DATA,
    NOMINAL_FREQ,
    SECURITY_THRESHOLD_HZ,
    get_ieee39_gen_data,
    get_total_system_inertia,
)

# Exact honest access status for all 34 verified bibliography entries
# strictly following reports/master_audit/stage_b5_literature_matrix.md
# (no paywalled full text is ever claimed to have been read).
REFERENCE_ACCESS_STATUS: Dict[str, str] = {
    "[1]": "SECONDARY/STANDARD SUMMARY",
    "[2]": "SECONDARY/STANDARD SUMMARY",
    "[3]": "ABSTRACT/METADATA ONLY",
    "[4]": "SECONDARY/STANDARD SUMMARY",
    "[5]": "SECONDARY/STANDARD SUMMARY",
    "[6]": "FULL-TEXT INSPECTED",
    "[7]": "ABSTRACT/METADATA ONLY",
    "[8]": "ABSTRACT/METADATA ONLY",
    "[9]": "ABSTRACT/METADATA ONLY",
    "[10]": "ABSTRACT/METADATA ONLY",
    "[11]": "ABSTRACT/METADATA ONLY",
    "[12]": "ABSTRACT/METADATA ONLY",
    "[13]": "ABSTRACT/METADATA ONLY",
    "[14]": "ABSTRACT/METADATA ONLY",
    "[15]": "ABSTRACT/METADATA ONLY",
    "[16]": "ABSTRACT/METADATA ONLY",
    "[17]": "ABSTRACT/METADATA ONLY",
    "[18]": "ABSTRACT/METADATA ONLY",
    "[19]": "ABSTRACT/METADATA ONLY",
    "[20]": "ABSTRACT/METADATA ONLY",
    "[21]": "ABSTRACT/METADATA ONLY",
    "[22]": "ABSTRACT/METADATA ONLY",
    "[23]": "ABSTRACT/METADATA ONLY",
    "[24]": "ABSTRACT/METADATA ONLY",
    "[25]": "ABSTRACT/METADATA ONLY",
    "[26]": "ABSTRACT/METADATA ONLY",
    "[27]": "ABSTRACT/METADATA ONLY",
    "[28]": "ABSTRACT/METADATA ONLY",
    "[29]": "FULL-TEXT INSPECTED",
    "[30]": "FULL-TEXT INSPECTED",
    "[31]": "ABSTRACT/METADATA ONLY",
    "[32]": "SECONDARY/STANDARD SUMMARY",
    "[33]": "ABSTRACT/METADATA ONLY",
    "[34]": "SECONDARY/STANDARD SUMMARY",
}


def _git_cmd(args: List[str]) -> str:
    try:
        out = subprocess.check_output(
            ["git", *args],
            cwd=str(PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _load_json(rel_path: str) -> Dict[str, Any]:
    return json.loads((PROJECT_ROOT / rel_path).read_text(encoding="utf-8"))


def _load_csv(rel_path: str) -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / rel_path)


def compute_approach_b_invariance_table() -> List[Dict[str, float]]:
    """Compute exact Approach B (omega_n, zeta) across RES=10%..50%, showing Bus 31 nuance."""
    gens = get_ieee39_gen_data(macro_intertie=False)
    p_displaced = sum(g["P_mw"] for g in gens if g["bus"] != 31)
    p_load_base = sum(p for p, _ in LOAD_DATA.values())
    rows: List[Dict[str, float]] = []
    # Base (alpha=0)
    h0 = sum(g["H"] for g in gens)
    d0 = sum(g["D"] for g in gens)
    k0 = sum(1.0 / g["R_sys_pu"] for g in gens)
    tg = gens[0]["Tg"]
    wn0 = math.sqrt((d0 + k0) / (2.0 * h0 * tg))
    z0 = (2.0 * h0 + d0 * tg) / (2.0 * math.sqrt(2.0 * h0 * tg * (d0 + k0)))

    for p_ren in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
        alpha = (p_ren * p_load_base) / p_displaced if p_ren > 0 else 0.0
        h_eff = 0.0
        d_eff = 0.0
        k_eff = 0.0
        for g in gens:
            scale = 1.0 if g["bus"] == 31 else (1.0 - alpha)
            h_eff += g["H"] * scale
            d_eff += g["D"] * scale
            k_eff += (1.0 / g["R_sys_pu"]) * scale
        wn = math.sqrt((d_eff + k_eff) / (2.0 * h_eff * tg))
        z = (2.0 * h_eff + d_eff * tg) / (2.0 * math.sqrt(2.0 * h_eff * tg * (d_eff + k_eff)))
        rows.append(
            {
                "p_ren_pct": p_ren * 100.0,
                "alpha": alpha,
                "h_tot_s": h_eff,
                "d_tot_pu": d_eff,
                "k_tot_pu": k_eff,
                "omega_n_rad_s": wn,
                "zeta": z,
                "omega_n_drift_pct": (wn - wn0) / wn0 * 100.0,
                "zeta_drift_pct": (z - z0) / z0 * 100.0,
            }
        )
    return rows


def load_traced_scenario(
    scenario_id: str = "scen_gen35_loss650_ren20_ld100_000",
    tau_locked: float = 0.66,
) -> Dict[str, Any]:
    """Trace one concrete verified scenario live from features.csv + saved .joblib models."""
    df = _load_csv("data/processed/features.csv")
    matches = df[df["scenario_id"] == scenario_id]
    if matches.empty:
        raise ValueError(f"Scenario {scenario_id} not found in data/processed/features.csv")
    row = matches.iloc[0]
    X_row = matches[CANONICAL_FEATURE_NAMES]

    ridge = joblib.load(PROJECT_ROOT / "models/linear.joblib")
    poly = joblib.load(PROJECT_ROOT / "models/analytical.joblib")
    mlp = joblib.load(PROJECT_ROOT / "models/mlp.joblib")
    gbdt = joblib.load(PROJECT_ROOT / "models/gbdt.joblib")
    sfr = joblib.load(PROJECT_ROOT / "models/physics_sfr.joblib")
    cal_ridge_platt = joblib.load(PROJECT_ROOT / "models/calibrated_ridge_platt.joblib")
    cal_ridge_iso = joblib.load(PROJECT_ROOT / "models/calibrated_ridge_iso.joblib")
    cal_gb_platt = joblib.load(PROJECT_ROOT / "models/calibrated_gb_platt.joblib")

    y_true = float(row["ground_truth_nadir"])
    t_nadir = float(row["ground_truth_t_nadir"])
    lead_time = float(row["lead_time_s"])

    ridge_pred = float(ridge.predict(X_row)[0])
    poly_pred = float(poly.predict(X_row)[0])
    mlp_pred = float(mlp.predict(X_row)[0])
    gbdt_pred = float(gbdt.predict(X_row)[0])
    sfr_pred = float(sfr.predict(X_row)[0])

    # Linear decomposition of Ridge prediction: y_hat = b + sum(w_j * (x_j - mu_j)/sd_j)
    scaler = ridge.scaler_
    reg = ridge.model_
    intercept = float(reg.intercept_)
    feature_breakdown: List[Dict[str, Any]] = []
    linear_sum = intercept
    for idx, fname in enumerate(CANONICAL_FEATURE_NAMES):
        x_val = float(X_row[fname].iloc[0])
        mu_val = float(scaler.mean_[idx])
        sd_val = float(scaler.scale_[idx])
        z_val = (x_val - mu_val) / sd_val
        w_val = float(reg.coef_[idx])
        contrib = w_val * z_val
        linear_sum += contrib
        feature_breakdown.append(
            {
                "index": idx + 1,
                "name": fname,
                "x": x_val,
                "mean": mu_val,
                "std": sd_val,
                "z": z_val,
                "weight": w_val,
                "contribution": contrib,
            }
        )

    # Conformal prediction intervals & Platt calibration from saved calibrated_ridge_platt.joblib
    sp_pred, sp_lo, sp_hi = cal_ridge_platt.split_conformal_.predict_interval(X_row)
    lw_pred, lw_lo, lw_hi = cal_ridge_platt.lw_conformal_.predict_interval(X_row)
    platt_a = float(cal_ridge_platt.calibrator_.coef_[0][0])
    platt_b = float(cal_ridge_platt.calibrator_.intercept_[0])
    platt_prob = float(cal_ridge_platt.predict_proba(X_row)[0, 1])
    iso_prob = float(cal_ridge_iso.predict_proba(X_row)[0, 1])
    gb_platt_prob = float(cal_gb_platt.predict_proba(X_row)[0, 1])

    # Locally-weighted kNN scaling factor for this specific scenario
    lw_obj = cal_ridge_platt.lw_conformal_
    sigma_x = float(lw_obj.predict_scale(X_row)[0]) if hasattr(lw_obj, "predict_scale") else None
    lw_qhat = float(lw_obj.q_hat_) if getattr(lw_obj, "q_hat_", None) is not None else float((lw_hi[0] - lw_lo[0]) / (2.0 * (sigma_x or 1.0)))

    # Raw & raw_sim waveform inspection if locally present
    raw_info: Dict[str, Any] = {}
    raw_path = PROJECT_ROOT / "data/raw" / f"{scenario_id}.npz"
    if raw_path.exists():
        z = np.load(raw_path, allow_pickle=True)
        meta = z["metadata"].item()
        t = z["timestamps"]
        f_pmu = z["pmu_sys_frequency"]
        raw_info = {
            "effective_H_pre": float(meta["effective_H_pre"]),
            "effective_H_post": float(meta["effective_H_post"]),
            "active_loss_mw": float(meta["active_loss_mw"]),
            "nominal_loss_mw": float(meta["nominal_loss_mw"]),
            "max_pm_excess_pu": float(meta.get("max_pm_excess_pu", 0.0)),
            "n_samples_total": int(len(t)),
            "f_pmu_t0": float(f_pmu[50]),
            "f_pmu_t_end": float(f_pmu[100]),
            "f_pmu_min": float(f_pmu.min()),
            "t_pmu_min": float(t[int(np.argmin(f_pmu))]),
            "bus35_gen_s_mva": float([g["S_mva"] for g in GENERATOR_DATA if g["bus"] == 35][0]),
            "bus35_gen_h_s": float([g["H"] for g in GENERATOR_DATA if g["bus"] == 35][0]),
        }

    raw_sim_info: Dict[str, Any] = {}
    sim_path = PROJECT_ROOT / "data/raw_sim" / f"{scenario_id}.npz"
    if sim_path.exists():
        zs = np.load(sim_path, allow_pickle=True)
        f_coi = zs["coi_frequency"]
        t_s = zs["timestamps"]
        raw_sim_info = {
            "f_coi_t0": float(f_coi[50]),
            "f_coi_t_end": float(f_coi[100]),
            "f_coi_min_50fps": float(f_coi.min()),
            "t_coi_min_50fps": float(t_s[int(np.argmin(f_coi))]),
            "coi_vs_pmu_window_rmse_mhz": float(
                np.sqrt(np.mean((f_coi[50:101] - np.load(raw_path, allow_pickle=True)["pmu_sys_frequency"][50:101]) ** 2)) * 1000.0
            )
            if raw_path.exists()
            else None,
        }

    return {
        "scenario_id": scenario_id,
        "partition": str(row["partition"]),
        "ood_type": str(row["ood_type"]),
        "disturbed_gen": int(row["disturbed_gen"]),
        "loss_fraction": float(row["loss_fraction"]),
        "active_loss_mw": float(row["active_loss_mw"]),
        "renewable_penetration": float(row["renewable_penetration"]),
        "p_ren_realized": float(row["p_ren_realized"]),
        "load_scale": float(row["load_scale"]),
        "y_true": y_true,
        "t_nadir": t_nadir,
        "lead_time_s": lead_time,
        "is_prior_to_nadir": bool(row["is_prior_to_nadir"]),
        "is_secure": int(row["is_secure"]),
        "ridge_alpha": float(ridge.alpha),
        "ridge_intercept": intercept,
        "ridge_linear_sum": linear_sum,
        "ridge_pred": ridge_pred,
        "ridge_err_mhz": (ridge_pred - y_true) * 1000.0,
        "poly_pred": poly_pred,
        "poly_err_mhz": (poly_pred - y_true) * 1000.0,
        "mlp_pred": mlp_pred,
        "mlp_err_mhz": (mlp_pred - y_true) * 1000.0,
        "gbdt_pred": gbdt_pred,
        "gbdt_err_mhz": (gbdt_pred - y_true) * 1000.0,
        "sfr_pred": sfr_pred,
        "sfr_err_mhz": (sfr_pred - y_true) * 1000.0,
        "feature_breakdown": feature_breakdown,
        "split_base_pred": float(sp_pred[0]),
        "split_lo": float(sp_lo[0]),
        "split_hi": float(sp_hi[0]),
        "split_width_hz": float(sp_hi[0] - sp_lo[0]),
        "split_q_hat_hz": float(cal_ridge_platt.split_conformal_.q_hat_),
        "split_contains_true": bool(sp_lo[0] <= y_true <= sp_hi[0]),
        "lw_pred": float(lw_pred[0]),
        "lw_lo": float(lw_lo[0]),
        "lw_hi": float(lw_hi[0]),
        "lw_width_hz": float(lw_hi[0] - lw_lo[0]),
        "lw_gamma": float(lw_obj.gamma_),
        "lw_train_dist_median": float(lw_obj.train_dist_median_),
        "lw_n_cal": int(lw_obj.n_cal_),
        "lw_sigma_x": sigma_x,
        "lw_q_hat": lw_qhat,
        "lw_contains_true": bool(lw_lo[0] <= y_true <= lw_hi[0]),
        "platt_a": platt_a,
        "platt_b": platt_b,
        "platt_midpoint_hz": -platt_b / platt_a,
        "platt_logit": platt_a * ridge_pred + platt_b,
        "platt_prob": platt_prob,
        "iso_prob": iso_prob,
        "gb_platt_prob": gb_platt_prob,
        "tau_locked": tau_locked,
        "decision_secure": bool(platt_prob >= tau_locked),
        "raw_info": raw_info,
        "raw_sim_info": raw_sim_info,
    }


def _unparse_safe(node: Optional[ast.AST]) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _format_signature(fn: ast.FunctionDef) -> str:
    args = fn.args
    parts: List[str] = []

    def _fmt_arg(a: ast.arg, default: Optional[ast.AST] = None) -> str:
        s = a.arg
        if a.annotation is not None:
            ann = _unparse_safe(a.annotation)
            if len(ann) > 36:
                ann = ann[:33] + "..."
            s += f": {ann}"
        if default is not None:
            d = _unparse_safe(default)
            if len(d) > 24:
                d = d[:21] + "..."
            s += f" = {d}"
        return s

    pos_args = list(args.posonlyargs) + list(args.args)
    n_defaults = len(args.defaults)
    default_pad = [None] * (len(pos_args) - n_defaults) + list(args.defaults)
    for a, d in zip(pos_args, default_pad):
        parts.append(_fmt_arg(a, d))
    if args.vararg:
        parts.append("*" + _fmt_arg(args.vararg))
    elif args.kwonlyargs:
        parts.append("*")
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(_fmt_arg(a, d))
    if args.kwarg:
        parts.append("**" + _fmt_arg(args.kwarg))

    sig = f"({', '.join(parts)})"
    if fn.returns is not None:
        ret = _unparse_safe(fn.returns)
        if len(ret) > 40:
            ret = ret[:37] + "..."
        sig += f" -> {ret}"
    return sig


def _detect_side_effects(node: ast.AST) -> str:
    effects: List[str] = []
    calls = set()
    mutates_self = False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Attribute):
                calls.add(sub.func.attr)
            elif isinstance(sub.func, ast.Name):
                calls.add(sub.func.id)
        elif isinstance(sub, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
            for t in targets:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    mutates_self = True
    if calls & {"write_text", "write_bytes", "to_csv", "savez", "savez_compressed", "dump", "savefig", "open"}:
        effects.append("writes files")
    if calls & {"read_text", "read_csv", "load", "read_bytes"}:
        effects.append("reads files")
    if calls & {"run", "check_output", "Popen"}:
        effects.append("spawns subprocess")
    if calls & {"mkdir", "unlink", "rmtree"}:
        effects.append("modifies filesystem")
    if mutates_self:
        effects.append("mutates `self`")
    if not effects:
        return "pure / returns value"
    return ", ".join(effects)


def _first_doc_sentence(node: ast.AST) -> str:
    doc = ast.get_docstring(node) or ""
    if not doc:
        return "Internal helper (no docstring)."
    # Collapse first paragraph
    para = doc.strip().split("\n\n")[0]
    cleaned = " ".join(line.strip() for line in para.splitlines() if line.strip())
    if len(cleaned) > 165:
        cleaned = cleaned[:162].rstrip(" ,;:") + "..."
    return cleaned


def extract_project_api_catalog() -> List[Dict[str, Any]]:
    """Extract every project-defined class, function, and method across src/pmu_fsa and scripts/."""
    modules: List[Dict[str, Any]] = []
    roots = [PROJECT_ROOT / "src/pmu_fsa", PROJECT_ROOT / "scripts"]
    for root in roots:
        for fp in sorted(root.rglob("*.py")):
            if "__pycache__" in fp.parts:
                continue
            rel = fp.relative_to(PROJECT_ROOT).as_posix()
            text = fp.read_text(encoding="utf-8")
            tree = ast.parse(text)
            mod_doc = _first_doc_sentence(tree)

            # Collect internal project imports for cross-module connections
            internal_imports: List[str] = []
            for n in tree.body:
                if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("pmu_fsa"):
                    internal_imports.append(n.module)
                elif isinstance(n, ast.Import):
                    for alias in n.names:
                        if alias.name.startswith("pmu_fsa"):
                            internal_imports.append(alias.name)
            internal_imports = sorted(set(internal_imports))

            functions: List[Dict[str, Any]] = []
            classes: List[Dict[str, Any]] = []
            for n in tree.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(
                        {
                            "name": n.name,
                            "lineno": n.lineno,
                            "signature": _format_signature(n),
                            "purpose": _first_doc_sentence(n),
                            "side_effects": _detect_side_effects(n),
                        }
                    )
                elif isinstance(n, ast.ClassDef):
                    bases = [_unparse_safe(b) for b in n.bases]
                    methods: List[Dict[str, Any]] = []
                    for m in n.body:
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            methods.append(
                                {
                                    "name": m.name,
                                    "lineno": m.lineno,
                                    "signature": _format_signature(m),
                                    "purpose": _first_doc_sentence(m),
                                    "side_effects": _detect_side_effects(m),
                                }
                            )
                    classes.append(
                        {
                            "name": n.name,
                            "lineno": n.lineno,
                            "bases": bases,
                            "purpose": _first_doc_sentence(n),
                            "methods": methods,
                        }
                    )
            modules.append(
                {
                    "path": rel,
                    "lines": len(text.splitlines()),
                    "doc": mod_doc,
                    "internal_imports": internal_imports,
                    "functions": functions,
                    "classes": classes,
                }
            )
    return modules


def extract_tracked_file_inventory() -> Dict[str, Any]:
    """Build complete live tracked-file inventory from `git ls-files`."""
    files = _git_cmd(["ls-files"]).splitlines()
    files = [f for f in files if f]
    result_sources = {fp.relative_to(PROJECT_ROOT).as_posix() for fp in result_source_files(PROJECT_ROOT)}

    groups: Dict[str, List[str]] = defaultdict(list)
    for f in files:
        if f.startswith("results/tables/"):
            groups["results/tables"].append(f)
        elif f.startswith("results/figures/"):
            groups["results/figures"].append(f)
        elif f.startswith("models/"):
            groups["models"].append(f)
        elif f.startswith("data/processed/"):
            groups["data/processed"].append(f)
        elif f.startswith("src/"):
            groups["src"].append(f)
        elif f.startswith("scripts/"):
            groups["scripts"].append(f)
        elif f.startswith("tests/"):
            groups["tests"].append(f)
        elif f.startswith("docs/"):
            groups["docs"].append(f)
        elif f.startswith("reports/"):
            groups["reports"].append(f)
        elif f.startswith("configs/"):
            groups["configs"].append(f)
        elif f.startswith("data/"):
            groups["data_meta"].append(f)
        else:
            groups["root"].append(f)

    return {
        "total_tracked": len(files),
        "result_source_count": len(result_sources),
        "result_sources": sorted(result_sources),
        "groups": dict(groups),
        "all_files": files,
    }


def load_all_context() -> Dict[str, Any]:
    """Load complete live repository context for textbook generation."""
    summary = _load_json("results/summary.json")
    manifest = _load_json("data/manifest.json")
    refs_doc = _load_json("docs/references_verified.json")

    tables = {
        "nadir_regression": _load_csv("results/tables/nadir_regression.csv"),
        "ood_model_comparison": _load_csv("results/tables/ood_model_comparison.csv"),
        "ood_regime_breakdown": _load_csv("results/tables/ood_regime_breakdown.csv"),
        "grouped_cv_summary": _load_csv("results/tables/grouped_cv_summary.csv"),
        "grouped_cv_folds": _load_csv("results/tables/grouped_cv_folds.csv"),
        "reserve_adequacy_sweep": _load_csv("results/tables/reserve_adequacy_sweep.csv"),
        "reserve_adequacy_models": _load_csv("results/tables/reserve_adequacy_models.csv"),
        "rating_basis_sensitivity": _load_csv("results/tables/rating_basis_sensitivity.csv"),
        "security_classification": _load_csv("results/tables/security_classification.csv"),
        "calibration_comparison": _load_csv("results/tables/calibration_comparison.csv"),
        "threshold_selection_validation": _load_csv("results/tables/threshold_selection_validation.csv"),
        "uncertainty_coverage": _load_csv("results/tables/uncertainty_coverage.csv"),
        "measurement_noise_matched": _load_csv("results/tables/measurement_noise_matched.csv"),
        "detection_delay_sweep": _load_csv("results/tables/detection_delay_sweep.csv"),
        "window_sensitivity": _load_csv("results/tables/window_sensitivity.csv"),
        "window_sensitivity_ridge": _load_csv("results/tables/window_sensitivity_ridge.csv"),
        "window_sensitivity_ood": _load_csv("results/tables/window_sensitivity_ood.csv"),
        "window_sensitivity_ridge_ood": _load_csv("results/tables/window_sensitivity_ridge_ood.csv"),
        "feature_importance": _load_csv("results/tables/feature_importance.csv"),
        "feature_ablations": _load_csv("results/tables/feature_ablations.csv"),
        "coi_vs_pmu_gap": _load_csv("results/tables/coi_vs_pmu_gap.csv"),
        "latency_model_comparison": _load_csv("results/tables/latency_model_comparison.csv"),
        "latency_stages": _load_csv("results/tables/latency_stages.csv"),
        "stat_reg_ridge": _load_csv("results/tables/statistical_tests_regression_ridge.csv"),
        "stat_reg_ood": _load_csv("results/tables/statistical_tests_regression_ood.csv"),
        "stat_clf": _load_csv("results/tables/statistical_tests_classification.csv"),
        "hyperparameter_tuning": _load_csv("results/tables/hyperparameter_tuning.csv"),
        "system_configuration": _load_csv("results/tables/system_configuration.csv"),
        "canonical_features": _load_csv("results/tables/canonical_features.csv"),
    }

    tau_locked = float(
        summary["threshold_validation"]["models"]["calibrated_ridge_platt"]["Val_Zero_Missed_Safe"]["tau_selected"]
    )

    traced = load_traced_scenario("scen_gen35_loss650_ren20_ld100_000", tau_locked=tau_locked)
    api_catalog = extract_project_api_catalog()
    tracked_files = extract_tracked_file_inventory()
    approach_b_table = compute_approach_b_invariance_table()

    # Enrich 34 references with exact access statuses
    references: List[Dict[str, Any]] = []
    for ref in refs_doc["references"]:
        item = dict(ref)
        item["access_status"] = REFERENCE_ACCESS_STATUS.get(item["paper_ref"], "ABSTRACT/METADATA ONLY")
        references.append(item)

    # Count API totals
    total_classes = sum(len(m["classes"]) for m in api_catalog)
    total_methods = sum(len(c["methods"]) for m in api_catalog for c in m["classes"])
    total_functions = sum(len(m["functions"]) for m in api_catalog)

    # Live git and provenance
    head_short = _git_cmd(["rev-parse", "--short", "HEAD"])
    head_full = _git_cmd(["rev-parse", "HEAD"])
    branch = _git_cmd(["rev-parse", "--abbrev-ref", "HEAD"])
    live_sha = source_tree_sha256(PROJECT_ROOT)

    return {
        "project_root": PROJECT_ROOT,
        "git_head_short": head_short,
        "git_head_full": head_full,
        "git_branch": branch,
        "live_source_tree_sha256": live_sha,
        "summary": summary,
        "manifest": manifest,
        "refs_doc": refs_doc,
        "references": references,
        "tables": tables,
        "traced": traced,
        "generators": get_ieee39_gen_data(macro_intertie=False),
        "area_partition": AREA_PARTITION,
        "h_tot_base": get_total_system_inertia(macro_intertie=False),
        "approach_b_table": approach_b_table,
        "api_catalog": api_catalog,
        "api_totals": {
            "modules": len(api_catalog),
            "classes": total_classes,
            "methods": total_methods,
            "functions": total_functions,
            "total_symbols": total_classes + total_methods + total_functions,
        },
        "tracked_files": tracked_files,
        "access_counts": dict(Counter(r["access_status"] for r in references)),
    }
