"""Quantify PMU bus-count system frequency vs. inertia-weighted COI frequency gap & dense nadir delta (Task 5.6a/b).

Across paired ``data/raw_sim/*.npz`` (true inertia-weighted COI) and ``data/raw/*.npz``
(observable bus-count PMU system frequency), computes:
1. Causal observation-window ``[t_0, t_0 + T_obs]`` RMSE, MAE, max absolute error, and bias
   between ``f_sys_pmu(t)`` and ``f_coi(t)``.
2. Post-disturbance nadir difference between ``min f_sys_pmu`` and ``min f_coi``.
3. Discretization delta between 50-fps sampled COI nadir and dense continuous ODE nadir
   (Task 5.6a).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from pmu_fsa.simulation.pmu_recorder import estimate_pmu_system_frequency


def _load_npz_dict(path: Union[str, Path]) -> Dict[str, Any]:
    with np.load(path, allow_pickle=True) as npz:
        data = {k: npz[k] for k in npz.files}
    if "metadata" in data and isinstance(data["metadata"], np.ndarray):
        data["metadata"] = data["metadata"].item()
    return data


def compute_scenario_coi_pmu_metrics(
    raw_pmu: Dict[str, Any],
    raw_sim: Dict[str, Any],
    t_obs: float = 1.0,
) -> Dict[str, Any]:
    """Compute exact COI-vs-PMU discrepancy and 50-fps vs dense-integrator nadir delta for one scenario."""
    ts_pmu = np.asarray(raw_pmu["timestamps"], dtype=np.float64)
    ts_sim = np.asarray(raw_sim["timestamps"], dtype=np.float64)
    if len(ts_pmu) != len(ts_sim) or not np.allclose(ts_pmu, ts_sim, atol=1e-6):
        raise ValueError("Timestamps in raw PMU and raw_sim archives do not match")

    meta_sim = dict(raw_sim.get("metadata", {}))
    meta_pmu = dict(raw_pmu.get("metadata", {}))
    meta = {**meta_sim, **meta_pmu}

    t0 = float(meta.get("t_disturb", 1.0))
    t_end = t0 + float(t_obs)

    if "pmu_sys_frequency" in raw_pmu and len(raw_pmu["pmu_sys_frequency"]) == len(ts_pmu):
        f_pmu = np.asarray(raw_pmu["pmu_sys_frequency"], dtype=np.float64).ravel()
    else:
        bf = np.asarray(raw_pmu["bus_frequencies"], dtype=np.float64)
        f_pmu = estimate_pmu_system_frequency(bf)

    f_coi = np.asarray(raw_sim["coi_frequency"], dtype=np.float64).ravel()

    win_mask = (ts_sim >= t0 - 1e-9) & (ts_sim <= t_end + 1e-9)
    if not np.any(win_mask):
        raise ValueError(f"Empty observation window [{t0}, {t_end}]")

    diff_w = f_pmu[win_mask] - f_coi[win_mask]
    win_rmse = float(np.sqrt(np.mean(diff_w ** 2)))
    win_mae = float(np.mean(np.abs(diff_w)))
    win_max_abs = float(np.max(np.abs(diff_w)))
    win_bias = float(np.mean(diff_w))

    post_mask = ts_sim >= t0 - 1e-9
    ts_post = ts_sim[post_mask]
    f_coi_post = f_coi[post_mask]
    f_pmu_post = f_pmu[post_mask]

    coi_idx = int(np.argmin(f_coi_post))
    sampled_coi_nadir = float(meta.get("sampled_50fps_nadir", float(f_coi_post[coi_idx])))
    sampled_coi_t_nadir = float(meta.get("sampled_50fps_t_nadir", float(ts_post[coi_idx])))
    pmu_nadir = float(np.min(f_pmu_post))

    gt_dense_nadir = float(meta.get("ground_truth_nadir", sampled_coi_nadir))
    gt_dense_t_nadir = float(meta.get("ground_truth_t_nadir", sampled_coi_t_nadir))

    nadir_signed_pmu_minus_coi = float(pmu_nadir - sampled_coi_nadir)
    nadir_abs_pmu_vs_coi = abs(nadir_signed_pmu_minus_coi)

    # Discretization gap: 50-fps sampled COI nadir minus dense continuous ODE nadir (>= 0)
    if "dense_nadir_delta_hz" in meta and meta["dense_nadir_delta_hz"] is not None:
        dense_delta_hz = float(meta["dense_nadir_delta_hz"])
    else:
        dense_delta_hz = float(sampled_coi_nadir - gt_dense_nadir)
    dense_t_delta_ms = abs(sampled_coi_t_nadir - gt_dense_t_nadir) * 1000.0

    return {
        "scenario_id": str(meta.get("scenario_id", "unknown")),
        "partition": str(meta.get("partition", "unknown")),
        "ood_type": str(meta.get("ood_type", "id")),
        "window_rmse_hz": win_rmse,
        "window_mae_hz": win_mae,
        "window_max_abs_hz": win_max_abs,
        "window_bias_hz": win_bias,
        "pmu_50fps_nadir_hz": pmu_nadir,
        "coi_50fps_nadir_hz": sampled_coi_nadir,
        "ground_truth_dense_nadir_hz": gt_dense_nadir,
        "nadir_signed_pmu_minus_coi_hz": nadir_signed_pmu_minus_coi,
        "nadir_abs_pmu_vs_coi_hz": nadir_abs_pmu_vs_coi,
        "dense_nadir_delta_hz": dense_delta_hz,
        "dense_nadir_abs_delta_hz": abs(dense_delta_hz),
        "dense_t_nadir_delta_ms": dense_t_delta_ms,
    }


def _aggregate_regime_row(regime_label: str, df_sub: pd.DataFrame) -> Dict[str, Any]:
    n = int(len(df_sub))
    if n == 0:
        return {}
    return {
        "Regime": regime_label,
        "N_Scenarios": n,
        "Window_RMSE_Mean_mHz": round(float(df_sub["window_rmse_hz"].mean() * 1000.0), 4),
        "Window_RMSE_P95_mHz": round(float(np.percentile(df_sub["window_rmse_hz"], 95.0) * 1000.0), 4),
        "Window_RMSE_Max_mHz": round(float(df_sub["window_rmse_hz"].max() * 1000.0), 4),
        "Window_MAE_Mean_mHz": round(float(df_sub["window_mae_hz"].mean() * 1000.0), 4),
        "Window_MaxAbs_Mean_mHz": round(float(df_sub["window_max_abs_hz"].mean() * 1000.0), 4),
        "Window_MaxAbs_Max_mHz": round(float(df_sub["window_max_abs_hz"].max() * 1000.0), 4),
        "Window_Bias_Mean_mHz": round(float(df_sub["window_bias_hz"].mean() * 1000.0), 4),
        "Nadir_AbsDiff_PMU_vs_COI_Mean_mHz": round(float(df_sub["nadir_abs_pmu_vs_coi_hz"].mean() * 1000.0), 4),
        "Nadir_AbsDiff_PMU_vs_COI_P95_mHz": round(float(np.percentile(df_sub["nadir_abs_pmu_vs_coi_hz"], 95.0) * 1000.0), 4),
        "Nadir_AbsDiff_PMU_vs_COI_Max_mHz": round(float(df_sub["nadir_abs_pmu_vs_coi_hz"].max() * 1000.0), 4),
        "Nadir_SignedDiff_PMU_minus_COI_Mean_mHz": round(float(df_sub["nadir_signed_pmu_minus_coi_hz"].mean() * 1000.0), 4),
        "Dense_vs_50fps_Delta_Mean_mHz": round(float(df_sub["dense_nadir_abs_delta_hz"].mean() * 1000.0), 4),
        "Dense_vs_50fps_Delta_P95_mHz": round(float(np.percentile(df_sub["dense_nadir_abs_delta_hz"], 95.0) * 1000.0), 4),
        "Dense_vs_50fps_Delta_Max_mHz": round(float(df_sub["dense_nadir_abs_delta_hz"].max() * 1000.0), 4),
        "Dense_vs_50fps_TimeDelta_Mean_ms": round(float(df_sub["dense_t_nadir_delta_ms"].mean()), 4),
        "Dense_vs_50fps_TimeDelta_Max_ms": round(float(df_sub["dense_t_nadir_delta_ms"].max()), 4),
    }


class COIPMugapAnalyzer:
    """Evaluates PMU vs. COI system-frequency discrepancy and 50-fps vs. dense nadir delta."""

    def __init__(self, t_obs: float = 1.0) -> None:
        self.t_obs = float(t_obs)

    def evaluate_pairs(
        self,
        paired_scenarios: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    ) -> Dict[str, Any]:
        """Compute per-scenario and regime-aggregated COI-vs-PMU & dense-nadir metrics."""
        per_scen_rows = [
            compute_scenario_coi_pmu_metrics(pmu_s, sim_s, t_obs=self.t_obs)
            for pmu_s, sim_s in paired_scenarios
        ]
        per_df = pd.DataFrame(per_scen_rows)
        if per_df.empty:
            return {"summary_df": pd.DataFrame(), "per_scenario_df": per_df, "n_matched": 0}

        regime_specs: List[Tuple[str, pd.Series]] = [
            ("All", pd.Series(True, index=per_df.index)),
            ("ID-All", per_df["partition"].isin(["train", "val", "test"])),
            ("ID-Test", per_df["partition"] == "test"),
            ("OOD-All", per_df["partition"] == "ood_test"),
            ("OOD-RES", per_df["ood_type"] == "ood_res"),
            ("OOD-Load", per_df["ood_type"] == "ood_load"),
            ("OOD-Combined", per_df["ood_type"] == "ood_combined"),
        ]

        summary_rows: List[Dict[str, Any]] = []
        for label, mask in regime_specs:
            sub = per_df[mask]
            if not sub.empty:
                summary_rows.append(_aggregate_regime_row(label, sub))

        return {
            "summary_df": pd.DataFrame(summary_rows),
            "per_scenario_df": per_df,
            "n_matched": int(len(per_df)),
        }

    def evaluate_directories(
        self,
        raw_pmu_dir: Union[str, Path],
        raw_sim_dir: Union[str, Path],
    ) -> Dict[str, Any]:
        """Load matched ``.npz`` pairs from ``raw_pmu_dir`` and ``raw_sim_dir`` and analyze them."""
        pmu_dir = Path(raw_pmu_dir)
        sim_dir = Path(raw_sim_dir)
        if not pmu_dir.exists() or not sim_dir.exists():
            return {"summary_df": pd.DataFrame(), "per_scenario_df": pd.DataFrame(), "n_matched": 0}

        pmu_files = {fp.name: fp for fp in sorted(pmu_dir.glob("*.npz"))}
        sim_files = {fp.name: fp for fp in sorted(sim_dir.glob("*.npz"))}
        common_names = sorted(set(pmu_files.keys()) & set(sim_files.keys()))
        if not common_names:
            return {"summary_df": pd.DataFrame(), "per_scenario_df": pd.DataFrame(), "n_matched": 0}

        pairs = [
            (_load_npz_dict(pmu_files[name]), _load_npz_dict(sim_files[name]))
            for name in common_names
        ]
        return self.evaluate_pairs(pairs)


# Clean ergonomic alias
COIPMuGapAnalyzer = COIPMugapAnalyzer
