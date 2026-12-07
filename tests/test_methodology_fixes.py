"""Unit and methodology-integrity tests for evaluation modules (noise, thresholds, grouped CV, COI gap, detection delay)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from pmu_fsa.evaluation.coi_gap import COIPMuGapAnalyzer, compute_scenario_coi_pmu_metrics
from pmu_fsa.evaluation.detection_delay import (
    DetectionDelayBenchmark,
    compute_pre_event_baseline_hz,
    extract_delayed_features_batch,
)
from pmu_fsa.evaluation.grouped_cv import (
    GroupedCVEvaluator,
    build_reliability_bins_table,
    nested_tune_ridge_alpha,
)
from pmu_fsa.evaluation.noise_stress import (
    DEFAULT_MATCHED_NOISE_LEVELS_HZ,
    MeasurementNoiseBenchmark,
)
from pmu_fsa.evaluation.threshold_validation import (
    ValidationThresholdSelector,
    bayes_optimal_threshold,
    clopper_pearson_upper_bound,
    select_validation_thresholds,
)
from pmu_fsa.features.extractor import CANONICAL_FEATURE_NAMES, FeatureExtractor


def _make_synth_scenario(
    scenario_id: str,
    partition: str,
    ood_type: str,
    gen_bus: int,
    loss_frac: float,
    res_pen: float,
    load_scale: float,
    seed: int = 42,
    f_pre_offset_hz: float = 0.0,
    tau_nadir: float = 2.35,
    pmu_minus_coi_offset_hz: float = 0.0,
    dense_refinement_hz: float = 0.0,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    fps = 50
    dt = 1.0 / fps
    n_samples = 251  # 5.0 s
    timestamps = np.linspace(0.0, (n_samples - 1) * dt, n_samples)
    t_disturb = 1.0
    t_post = np.maximum(0.0, timestamps - t_disturb)

    f_base = 50.0 + float(f_pre_offset_hz)
    loss_mw = 600.0 * loss_frac * load_scale
    severity = (loss_mw / 580.0) * (1.0 + 0.65 * res_pen) * (0.9 + 0.02 * (gen_bus - 30))
    drop_amp = 0.62 * severity + float(rng.uniform(-0.01, 0.01))
    surge = np.where(
        timestamps >= t_disturb,
        (t_post / tau_nadir) * np.exp(1.0 - t_post / tau_nadir),
        0.0,
    )
    f_coi = f_base - drop_amp * surge
    f_pmu = f_coi + float(pmu_minus_coi_offset_hz)

    spatial = np.linspace(-0.02, 0.02, 39) * severity
    bus_freqs = f_pmu[:, None] + np.outer(surge, spatial)
    bus_rocof = np.gradient(bus_freqs, dt, axis=0)
    v_mag = np.ones((n_samples, 39), dtype=float) - 0.015 * surge[:, None]
    v_ang = np.outer(t_post, np.linspace(-3.0, 3.0, 39) * severity)

    post_mask = timestamps >= t_disturb - 1e-9
    f_post = f_coi[post_mask]
    t_post_arr = timestamps[post_mask]
    n_idx = int(np.argmin(f_post))
    sampled_nadir = float(f_post[n_idx])
    sampled_t_nadir = float(t_post_arr[n_idx])
    dense_nadir = sampled_nadir - float(dense_refinement_hz)
    is_secure = int(dense_nadir >= 49.50)

    return {
        "timestamps": timestamps,
        "bus_frequencies": bus_freqs,
        "bus_rocof": bus_rocof,
        "voltage_magnitudes": v_mag,
        "voltage_angles": v_ang,
        "pmu_sys_frequency": f_pmu.copy(),
        "coi_frequency": f_coi.copy(),
        "metadata": {
            "scenario_id": scenario_id,
            "partition": partition,
            "ood_type": ood_type,
            "disturbed_gen": int(gen_bus),
            "loss_fraction": round(float(loss_frac), 2),
            "active_loss_mw": round(float(loss_mw), 2),
            "renewable_penetration": round(float(res_pen), 2),
            "p_ren_requested": round(float(res_pen), 2),
            "p_ren_realized": round(float(res_pen), 2),
            "load_scale": round(float(load_scale), 2),
            "t_disturb": t_disturb,
            "t_sim": float(timestamps[-1]),
            "fps": fps,
            "f_nominal": 50.0,
            "f_threshold_hz": 49.50,
            "sampled_50fps_nadir": sampled_nadir,
            "sampled_50fps_t_nadir": sampled_t_nadir,
            "ground_truth_nadir": dense_nadir,
            "ground_truth_t_nadir": sampled_t_nadir,
            "dense_nadir_delta_hz": float(dense_refinement_hz),
            "is_secure": is_secure,
        },
    }


@pytest.fixture(scope="module")
def synth_grouped_scenarios() -> List[Dict[str, Any]]:
    """Structured synthetic dataset spanning 4 generators x 3 loss fractions x 3 RES levels + OOD."""
    scens: List[Dict[str, Any]] = []
    idx = 0
    # 36 ID scenarios: 4 gens x 3 loss fractions x 3 RES levels
    gens = (30, 31, 32, 33)
    losses = (0.4, 0.7, 1.0)
    res_levels = (0.10, 0.20, 0.30)
    for g in gens:
        for lf in losses:
            for rp in res_levels:
                # Deterministic train/val/test split across ID scenarios
                if idx % 6 == 0:
                    part = "test"
                elif idx % 6 == 1:
                    part = "val"
                else:
                    part = "train"
                scens.append(
                    _make_synth_scenario(
                        scenario_id=f"syn_id_{idx:03d}",
                        partition=part,
                        ood_type="id",
                        gen_bus=g,
                        loss_frac=lf,
                        res_pen=rp,
                        load_scale=1.0,
                        seed=200 + idx,
                    )
                )
                idx += 1

    # 8 OOD scenarios
    ood_specs = [
        ("ood_res", 30, 0.4, 0.40, 1.0),
        ("ood_res", 31, 1.0, 0.50, 1.0),
        ("ood_load", 32, 0.4, 0.20, 0.80),
        ("ood_load", 33, 1.0, 0.20, 1.20),
        ("ood_combined", 30, 0.4, 0.45, 0.80),
        ("ood_combined", 31, 0.7, 0.45, 1.20),
        ("ood_combined", 32, 1.0, 0.50, 1.20),
        ("ood_res", 33, 0.7, 0.40, 1.0),
    ]
    for o_idx, (ot, g, lf, rp, ld) in enumerate(ood_specs):
        scens.append(
            _make_synth_scenario(
                scenario_id=f"syn_ood_{o_idx:03d}",
                partition="ood_test",
                ood_type=ot,
                gen_bus=g,
                loss_frac=lf,
                res_pen=rp,
                load_scale=ld,
                seed=500 + o_idx,
            )
        )
    return scens


class TestMatchedNoiseBenchmark:

    def test_default_noise_grid_and_non_mutation(self, synth_grouped_scenarios: List[Dict[str, Any]]) -> None:
        bench = MeasurementNoiseBenchmark(n_trials=3, seed=42)
        assert bench.noise_levels == DEFAULT_MATCHED_NOISE_LEVELS_HZ
        assert bench.noise_levels == [0.0, 0.002, 0.005, 0.010, 0.020]

        orig_bf = synth_grouped_scenarios[0]["bus_frequencies"].copy()
        noisy = bench._inject_noise_into_scenarios(synth_grouped_scenarios[:2], noise_std=0.005, seed=123)
        np.testing.assert_array_equal(synth_grouped_scenarios[0]["bus_frequencies"], orig_bf)
        assert not np.allclose(noisy[0]["bus_frequencies"], orig_bf)

    def test_matched_vs_mismatched_multitrial_reproducible(self, synth_grouped_scenarios: List[Dict[str, Any]]) -> None:
        bench = MeasurementNoiseBenchmark(noise_levels=[0.0, 0.005, 0.020], n_trials=2, seed=42)
        res1 = bench.run_matched_vs_mismatched(
            synth_grouped_scenarios,
            n_trials=2,
            n_train_aug=2,
            gbdt_params={"n_estimators": 20, "learning_rate": 0.1, "max_depth": 3},
        )
        res2 = bench.run_matched_vs_mismatched(
            synth_grouped_scenarios,
            n_trials=2,
            n_train_aug=2,
            gbdt_params={"n_estimators": 20, "learning_rate": 0.1, "max_depth": 3},
        )

        df1 = bench.matched_to_dataframe(res1)
        df2 = bench.matched_to_dataframe(res2)
        assert not df1.empty
        assert not df1.isna().any().any()
        pd.testing.assert_frame_equal(df1, df2)

        assert set(df1["protocol"].unique()) == {"matched_noise", "clean_mismatched"}
        assert set(df1["split"].unique()) == {"ID Test", "OOD-All"}
        assert set(df1["model_key"].unique()) == {
            "calibrated_ridge_platt",
            "calibrated_ridge_iso",
            "calibrated_gb_platt",
            "calibrated_gb_iso",
        }
        # Clean (0 mHz) rows must match identically between matched and clean_mismatched
        c0 = df1[df1["noise_std_hz"] == 0.0]
        for mk in c0["model_key"].unique():
            for sp in c0["split"].unique():
                sub = c0[(c0["model_key"] == mk) & (c0["split"] == sp)]
                assert len(sub) == 2
                assert sub.iloc[0]["mae_mean_hz"] == pytest.approx(sub.iloc[1]["mae_mean_hz"], abs=1e-12)
                assert sub.iloc[0]["mae_std_hz"] == 0.0


class TestValidationThresholdSelection:

    def test_bayes_and_clopper_pearson_exact_formulas(self) -> None:
        assert bayes_optimal_threshold(1.0) == pytest.approx(0.5, abs=1e-12)
        assert bayes_optimal_threshold(5.0) == pytest.approx(5.0 / 6.0, abs=1e-12)
        assert bayes_optimal_threshold(10.0) == pytest.approx(10.0 / 11.0, abs=1e-12)
        assert bayes_optimal_threshold(20.0) == pytest.approx(20.0 / 21.0, abs=1e-12)

        # Exact k=0 one-sided 95% Clopper-Pearson upper bound: 1 - 0.05**(1/n)
        cp0_100 = clopper_pearson_upper_bound(0, 100, alpha=0.05, one_sided=True)
        assert cp0_100 == pytest.approx(1.0 - 0.05 ** (1.0 / 100.0), abs=1e-12)
        cp1_100 = clopper_pearson_upper_bound(1, 100, alpha=0.05, one_sided=True)
        assert cp0_100 < cp1_100 < 1.0
        assert clopper_pearson_upper_bound(100, 100, alpha=0.05) == 1.0

    def test_zero_test_and_ood_leakage_in_threshold_selection(
        self, synth_grouped_scenarios: List[Dict[str, Any]]
    ) -> None:
        fe = FeatureExtractor(t_obs=1.0, f_nominal=50.0, strict_nadir=True)
        tr = [s for s in synth_grouped_scenarios if s["metadata"]["partition"] == "train"]
        va = [s for s in synth_grouped_scenarios if s["metadata"]["partition"] == "val"]
        te = [s for s in synth_grouped_scenarios if s["metadata"]["partition"] == "test"]
        oo = [s for s in synth_grouped_scenarios if s["metadata"]["partition"] == "ood_test"]

        X_tr, y_tr, _, _ = fe.transform_batch(tr, as_dataframe=False)
        X_va, y_va, _, _ = fe.transform_batch(va, as_dataframe=False)
        X_te, y_te, _, _ = fe.transform_batch(te, as_dataframe=False)
        X_oo, y_oo, _, _ = fe.transform_batch(oo, as_dataframe=False)

        selector = ValidationThresholdSelector(threshold_hz=49.50, cv_folds=3, seed=42)
        res_clean = selector.run(
            X_tr, y_tr, X_va, y_va, X_te, y_te, X_ood=X_oo, y_ood_nadir=y_oo,
            gbdt_params={"n_estimators": 20, "learning_rate": 0.1, "max_depth": 3},
        )
        # Poison test & OOD labels completely — selected thresholds & OOF sweep MUST NOT CHANGE!
        y_te_poison = np.where(y_te >= 49.50, 48.50, 49.95)
        y_oo_poison = np.where(y_oo >= 49.50, 48.50, 49.95)
        res_poison = selector.run(
            X_tr, y_tr, X_va, y_va, X_te, y_te_poison, X_ood=X_oo, y_ood_nadir=y_oo_poison,
            gbdt_params={"n_estimators": 20, "learning_rate": 0.1, "max_depth": 3},
        )

        pd.testing.assert_frame_equal(res_clean["oof_sweep_df"], res_poison["oof_sweep_df"])
        np.testing.assert_allclose(
            res_clean["selection_df"]["tau_selected"].to_numpy(),
            res_poison["selection_df"]["tau_selected"].to_numpy(),
            atol=1e-12,
        )
        # Confirm OOF sweep sample count equals N_train + N_val, NOT N_test
        assert int(res_clean["oof_sweep_df"]["n_samples"].iloc[0]) == len(y_tr) + len(y_va)
        assert not res_clean["selection_df"].isna().any().any()


class TestGroupedCVAndReliabilityBins:

    def test_logo_lolo_loro_zero_leakage_and_nested_alpha_invariance(
        self, synth_grouped_scenarios: List[Dict[str, Any]]
    ) -> None:
        id_scens = [s for s in synth_grouped_scenarios if s["metadata"]["partition"] != "ood_test"]
        fe = FeatureExtractor(t_obs=1.0, f_nominal=50.0, strict_nadir=True)
        X_df, y_nadir, _, meta_df = fe.transform_batch(id_scens, as_dataframe=True)

        # Verify nested alpha tuning never inspects held-out group
        groups = meta_df["disturbed_gen"].astype(int).to_numpy()
        tr_mask = groups != 30
        a1 = nested_tune_ridge_alpha(X_df.values[tr_mask], y_nadir[tr_mask], groups[tr_mask], seed=42)
        y_mod = y_nadir.copy()
        y_mod[~tr_mask] = 40.0  # Poison held-out fold
        a2 = nested_tune_ridge_alpha(X_df.values[tr_mask], y_mod[tr_mask], groups[tr_mask], seed=42)
        assert a1 == a2

        ev = GroupedCVEvaluator(
            threshold_hz=49.50,
            schemes=("LOGO", "LOLO", "LORO"),
            seed=42,
            tuned_hyperparams={
                "gbdt": {"n_estimators": 15, "max_depth": 3},
                "lgbm": {"max_iter": 15, "max_depth": 3},
                "rf": {"n_estimators": 15, "max_depth": 5},
                "rf_clf": {"n_estimators": 15, "max_depth": 5},
                "lgbm_clf": {"max_iter": 15, "max_depth": 3},
                "mlp": {"hidden_layer_sizes": (16,), "max_iter": 200},
            },
        )
        out = ev.run(X_df, y_nadir, meta_df)
        s_df = out["summary_df"]
        f_df = out["folds_df"]

        assert set(s_df["scheme"].unique()) == {"LOGO", "LOLO", "LORO"}
        assert "mce" not in [c.lower() for c in s_df.columns]
        assert "mce" not in [c.lower() for c in f_df.columns]

        reg_keys = set(s_df[s_df["task"] == "regression"]["model_key"].unique())
        assert {"physics_sfr", "linear", "analytical", "gbdt", "lgbm", "rf", "mlp", "dt", "svr"}.issubset(reg_keys)
        clf_keys = set(s_df[s_df["task"] == "classification"]["model_key"].unique())
        assert {
            "calibrated_ridge_platt", "calibrated_ridge_iso",
            "calibrated_gb_platt", "calibrated_gb_iso",
            "logistic_clf", "rf_clf", "lgbm_clf",
        }.issubset(clf_keys)

        # Verify fold counts match unique groups: 4 gens, 3 loss fractions, 3 RES levels
        logo_reg = s_df[(s_df["scheme"] == "LOGO") & (s_df["model_key"] == "linear")].iloc[0]
        assert int(logo_reg["n_folds"]) == 4
        assert logo_reg["fold_mae_ci95_low_hz"] <= logo_reg["fold_mae_mean_hz"] <= logo_reg["fold_mae_ci95_high_hz"]
        assert logo_reg["worst_fold_mae_hz"] >= logo_reg["fold_mae_mean_hz"] - 1e-9
        assert str(logo_reg["worst_fold_id"]).startswith("gen_")

        # Reliability bins table
        rb = build_reliability_bins_table(
            out["y_sec_id"],
            out["pooled_clf_probs"]["LOGO"],
            split_label="LOGO_Pooled",
            n_bins=10,
            threshold_hz=49.50,
        )
        assert not rb.isna().any().any()
        for mk, sub in rb.groupby("model_key"):
            assert len(sub) == 10
            assert int(sub["bin_count"].sum()) == len(y_nadir)


class TestCOIPMuGapAndDetectionDelay:

    def test_coi_vs_pmu_exact_offset_and_dense_delta(self) -> None:
        s1 = _make_synth_scenario(
            "g1", "test", "id", 30, 0.7, 0.20, 1.0, seed=11,
            pmu_minus_coi_offset_hz=0.015, dense_refinement_hz=0.002,
        )
        s2 = _make_synth_scenario(
            "g2", "ood_test", "ood_res", 31, 1.0, 0.50, 1.0, seed=12,
            pmu_minus_coi_offset_hz=0.015, dense_refinement_hz=0.002,
        )
        m1 = compute_scenario_coi_pmu_metrics(s1, s1, t_obs=1.0)
        assert m1["window_rmse_hz"] == pytest.approx(0.015, abs=1e-9)
        assert m1["window_mae_hz"] == pytest.approx(0.015, abs=1e-9)
        assert m1["window_bias_hz"] == pytest.approx(0.015, abs=1e-9)
        assert m1["nadir_signed_pmu_minus_coi_hz"] == pytest.approx(0.015, abs=1e-9)
        assert m1["dense_nadir_delta_hz"] == pytest.approx(0.002, abs=1e-9)

        analyzer = COIPMuGapAnalyzer(t_obs=1.0)
        res = analyzer.evaluate_pairs([(s1, s1), (s2, s2)])
        df = res["summary_df"]
        assert not df.isna().any().any()
        all_row = df[df["Regime"] == "All"].iloc[0]
        assert all_row["Window_RMSE_Mean_mHz"] == pytest.approx(15.0, abs=1e-3)
        assert all_row["Dense_vs_50fps_Delta_Mean_mHz"] == pytest.approx(2.0, abs=1e-3)
        assert set(df["Regime"].unique()) >= {"All", "ID-All", "ID-Test", "OOD-All", "OOD-RES"}

    def test_pre_event_baseline_causality_and_delay_sweep(
        self, synth_grouped_scenarios: List[Dict[str, Any]]
    ) -> None:
        # 1. Pre-event baseline ignores post-event drop and recovers off-nominal steady state
        s_off = _make_synth_scenario(
            "off_nom", "test", "id", 30, 0.7, 0.20, 1.0, seed=77, f_pre_offset_hz=-0.03
        )
        f_pre = compute_pre_event_baseline_hz(s_off)
        assert f_pre == pytest.approx(49.97, abs=1e-6)

        s_poison_post = copy.deepcopy(s_off)
        post_mask = s_poison_post["timestamps"] >= 1.0
        s_poison_post["bus_frequencies"][post_mask] = 45.0
        assert compute_pre_event_baseline_hz(s_poison_post) == pytest.approx(f_pre, abs=1e-12)

        # 2. Causal exclusion when delay pushes window past t_nadir
        s_early = _make_synth_scenario(
            "early_nadir", "test", "id", 30, 0.7, 0.20, 1.0, seed=88, tau_nadir=1.10
        )
        # t_nadir ~ 2.10 s: eligible at delay=0 ms (t_end=2.0s), excluded at delay=160 ms (t_end=2.16s)
        b0 = extract_delayed_features_batch([s_early], delay_ms=0, t_obs=1.0, baseline_mode="nominal_50hz")
        b160 = extract_delayed_features_batch([s_early], delay_ms=160, t_obs=1.0, baseline_mode="nominal_50hz")
        assert b0["n_eligible"] == 1 and b0["n_excluded"] == 0 and b0["lead_time_min_s"] > 0.0
        assert b160["n_eligible"] == 0 and b160["n_excluded"] == 1

        # 3. Full detection-delay benchmark across nominal + pre_event_1s under 0 mHz and 5 mHz
        bench = DetectionDelayBenchmark(
            delays_ms=(0, 80, 200),
            noise_levels_hz=(0.0, 0.005),
            n_trials_noisy=2,
            seed=42,
        )
        res = bench.run(synth_grouped_scenarios)
        df = res["df"]
        assert not df.empty
        assert not df.isna().any().any()
        assert set(df["baseline_mode"].unique()) == {"nominal_50hz", "pre_event_1s"}
        assert set(df["noise_std_mhz"].unique()) == {0.0, 5.0}
        # Lead time decreases monotonically with delay
        sub = df[
            (df["model_key"] == "calibrated_ridge_platt")
            & (df["baseline_mode"] == "nominal_50hz")
            & (df["noise_std_mhz"] == 0.0)
        ].sort_values("delay_ms")
        leads = sub["id_lead_time_mean_s"].tolist()
        assert leads[0] > leads[1] > leads[2] > 0.0


REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"


@pytest.mark.skipif(
    not (TABLES_DIR / "grouped_cv_summary.csv").exists(),
    reason="Evaluation pipeline tables not present",
)
class TestArtifactAndSchemaContracts:
    """Verify generated evaluation tables and figures satisfy methodology contracts."""

    def test_required_new_tables_exist_and_have_no_forbidden_nans(self) -> None:
        required_stems = (
            "measurement_noise_matched",
            "threshold_sweep_safety",
            "threshold_selection_validation",
            "grouped_cv_summary",
            "grouped_cv_folds",
            "reliability_bins",
            "coi_vs_pmu_gap",
            "detection_delay_sweep",
            "hyperparameter_tuning",
            "uncertainty_coverage",
        )
        sparse_allowed = {
            "grouped_cv_summary": {
                "pooled_mae_hz", "fold_mae_mean_hz", "fold_mae_std_hz",
                "fold_mae_ci95_low_hz", "fold_mae_ci95_high_hz",
                "worst_fold_mae_hz", "pooled_rmse_hz", "pooled_r2",
                "pooled_bias_hz", "pooled_p95_ae_hz",
                "pooled_brier", "fold_brier_mean", "fold_brier_std",
                "fold_brier_ci95_low", "fold_brier_ci95_high",
                "worst_fold_brier", "pooled_ece", "pooled_f1",
                "pooled_fnr_insecure", "total_missed_insecure", "worst_fold_missed",
            },
            "grouped_cv_folds": {
                "nested_ridge_alpha", "mae_hz", "rmse_hz", "r2",
                "brier", "ece", "f1", "missed_insecure",
            },
            "hyperparameter_tuning": {
                "best_val_mae_hz", "default_val_mae_hz",
                "best_val_brier", "default_val_brier",
            },
        }
        for stem in required_stems:
            csv_p = TABLES_DIR / f"{stem}.csv"
            md_p = TABLES_DIR / f"{stem}.md"
            assert csv_p.exists(), f"Missing {csv_p}"
            assert md_p.exists(), f"Missing {md_p}"
            df = pd.read_csv(csv_p)
            assert not df.empty, f"Empty table {csv_p}"
            allowed = sparse_allowed.get(stem, set())
            for col in df.columns:
                if col not in allowed:
                    assert not df[col].isna().any(), f"Unexpected NaN in {stem}.csv column {col}"

    def test_oof_threshold_sweep_and_locked_validation_selection(self) -> None:
        df_sw = pd.read_csv(TABLES_DIR / "threshold_sweep_safety.csv")
        assert set(df_sw["split"].unique()) == {"oof_train_val_N218"}
        assert set(df_sw["n_samples"].astype(int).unique()) == {218}

        df_sel = pd.read_csv(TABLES_DIR / "threshold_selection_validation.csv")
        assert {
            "Val_Zero_Missed_Safe",
            "Bayes_Ratio_1", "Bayes_Ratio_5", "Bayes_Ratio_10", "Bayes_Ratio_20",
            "Val_Cost_Ratio_1", "Val_Cost_Ratio_5", "Val_Cost_Ratio_10", "Val_Cost_Ratio_20",
        }.issubset(
            set(df_sel["criterion"].unique())
        )
        assert (df_sel["oof_fnr_cp95_upper"] > 0.0).all()
        assert (df_sel["oof_fnr_cp95_upper"] <= 1.0).all()

    def test_mce_omitted_from_headline_tables_and_speedup_omitted_from_latency(self) -> None:
        for stem in ("security_classification", "calibration_comparison"):
            df = pd.read_csv(TABLES_DIR / f"{stem}.csv")
            assert not any("mce" in c.lower() for c in df.columns), f"MCE column leaked into {stem}.csv"
            md_txt = (TABLES_DIR / f"{stem}.md").read_text(encoding="utf-8").lower()
            assert "mce" not in md_txt, f"MCE leaked into {stem}.md"

        df_st = pd.read_csv(TABLES_DIR / "latency_stages.csv")
        assert any("20 ms" in c or "frame" in c.lower() for c in df_st.columns)
        assert not any("speedup" in c.lower() for c in df_st.columns)

        df_prof = pd.read_csv(TABLES_DIR / "latency_profile.csv")
        assert not any("speedup" in str(c).lower() for c in df_prof.columns)
        assert {"frame_budget_pct_median", "frame_budget_pct_p95", "frame_budget_pct_p99"}.issubset(set(df_prof.columns))
        prof_md = (TABLES_DIR / "latency_profile.md").read_text(encoding="utf-8").lower()
        assert "speedup" not in prof_md

    def test_conformal_grouped_cv_noise_and_17_figures(self) -> None:
        df_uc = pd.read_csv(TABLES_DIR / "uncertainty_coverage.csv")
        assert {"ID Test", "OOD-RES", "OOD-Load", "OOD-Combined", "OOD-All"}.issubset(set(df_uc["Regime"]))
        assert {
            "Coverage_Near_49_50_010Hz", "Mean_Width_Near_49_50_010Hz", "N_Near_49_50_010Hz",
            "Coverage_Near_49_50_015Hz", "Mean_Width_Near_49_50_015Hz", "N_Near_49_50_015Hz",
        }.issubset(set(df_uc.columns))
        assert (df_uc["N_Near_49_50_010Hz"].astype(int) > 0).all()
        assert (df_uc["N_Near_49_50_015Hz"].astype(int) > 0).all()

        df_gcv = pd.read_csv(TABLES_DIR / "grouped_cv_summary.csv")
        assert set(df_gcv["scheme"].unique()) == {"LOGO", "LOLO", "LORO"}
        assert set(df_gcv[df_gcv["scheme"] == "LOGO"]["n_folds"].astype(int).unique()) == {10}
        assert set(df_gcv[df_gcv["scheme"] == "LOLO"]["n_folds"].astype(int).unique()) == {3}
        assert set(df_gcv[df_gcv["scheme"] == "LORO"]["n_folds"].astype(int).unique()) == {3}
        assert set(df_gcv["n_scenarios"].astype(int).unique()) == {270}

        df_nm = pd.read_csv(TABLES_DIR / "measurement_noise_matched.csv")
        assert set(df_nm["protocol"].unique()) == {"matched_noise", "clean_mismatched"}
        assert set(df_nm["noise_std_mhz"].astype(float).unique()) == {0.0, 2.0, 5.0, 10.0, 20.0}
        assert set(df_nm[df_nm["noise_std_mhz"] > 0]["n_trials"].astype(int).unique()) == {5}

        pngs = sorted(FIGURES_DIR.glob("fig[0-9][0-9]_*.png"))
        pdfs = sorted(FIGURES_DIR.glob("fig[0-9][0-9]_*.pdf"))
        assert len(pngs) == 17
        assert len(pdfs) == 17
        assert (FIGURES_DIR / "fig16_grouped_cv_generalization.png").exists()
        assert (FIGURES_DIR / "fig16_grouped_cv_generalization.pdf").exists()
        assert (FIGURES_DIR / "fig17_detection_delay_sweep.png").exists()
        assert (FIGURES_DIR / "fig17_detection_delay_sweep.pdf").exists()
