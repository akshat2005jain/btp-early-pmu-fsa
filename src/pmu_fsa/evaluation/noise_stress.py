"""PMU measurement noise stress benchmark: matched-noise vs clean-trained mismatch (multi-trial MC)."""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold

from pmu_fsa.evaluation.sensitivity import WindowSensitivityBenchmark, split_scenarios_by_partition
from pmu_fsa.features.extractor import FeatureExtractor
from pmu_fsa.models.calibrated_gb import (
    CalibratedGBDTClassifier,
    CalibratedRidgeClassifier,
    _pava_isotonic,
)
from pmu_fsa.models.calibration_metrics import (
    brier_score as calc_brier_score,
    expected_calibration_error,
)
from pmu_fsa.models.classifiers import compute_binary_security_metrics, get_security_classifier
from pmu_fsa.models.regressors import LinearNadirRegressor, get_nadir_regressor
from pmu_fsa.simulation.pmu_recorder import (
    PMUNoiseConfig,
    apply_pmu_measurement_noise,
    estimate_pmu_system_frequency,
)

# Default noise grid covering zero noise, sub-5 mHz, Gaussian sigma_f = 5 mHz (equal to
# IEEE C37.118.1 / IEC/IEEE 60255-118-1 steady-state max-FE bound; stricter stochastic stress test),
# degraded (10 mHz), and high-noise stress (20 mHz).
DEFAULT_MATCHED_NOISE_LEVELS_HZ: List[float] = [0.0, 0.002, 0.005, 0.010, 0.020]
RIDGE_NOISE_ALPHA_GRID: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


class _ScenarioGroupedCalibratedModel:
    """Leak-free calibrated continuous-nadir model fitted with scenario-grouped OOF CV.

    Ensures augmented noisy copies of the same scenario never straddle CV folds during
    Platt or PAVA isotonic calibration.
    """

    def __init__(
        self,
        family: str,
        method: str,
        threshold: float = 49.50,
        alpha: float = 0.1,
        gbdt_params: Optional[Dict[str, Any]] = None,
        cv_folds: int = 5,
        seed: int = 42,
    ) -> None:
        self.family = family
        self.method = method
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.gbdt_params = dict(gbdt_params or {})
        self.cv_folds = int(cv_folds)
        self.seed = int(seed)

        self.base_model: Any = None
        self.effective_method_: str = method
        self.platt_a: float = 8.0
        self.platt_b: float = -self.threshold * 8.0
        self.isotonic_x: List[float] = []
        self.isotonic_y: List[float] = []

    def _make_base(self) -> Any:
        if self.family == "ridge":
            return LinearNadirRegressor(alpha=self.alpha, scale_features=True)
        n_est = int(self.gbdt_params.get("n_estimators", 100))
        lr = float(self.gbdt_params.get("learning_rate", 0.08))
        depth = int(self.gbdt_params.get("max_depth", 4))
        return GradientBoostingRegressor(
            n_estimators=n_est,
            learning_rate=lr,
            max_depth=depth,
            random_state=self.seed,
        )

    def fit_grouped(
        self,
        X_aug_blocks: List[np.ndarray],
        y_nadir: np.ndarray,
    ) -> "_ScenarioGroupedCalibratedModel":
        """Fit using K-fold scenario-grouped OOF calibration and refit on all augmented blocks.

        Args:
            X_aug_blocks: List of length n_aug, each array of shape (N_scenarios, n_features)
                representing independent noisy realizations of the SAME N_scenarios.
            y_nadir: Continuous nadir labels of shape (N_scenarios,).
        """
        n_scen = len(y_nadir)
        y_sec = (y_nadir >= self.threshold).astype(int)
        k = min(max(2, self.cv_folds), n_scen)

        unique_c, counts_c = np.unique(y_sec, return_counts=True)
        if len(unique_c) >= 2 and int(np.min(counts_c)) >= k:
            splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.seed)
            splits = list(splitter.split(np.zeros((n_scen, 1)), y_sec))
        else:
            splitter = KFold(n_splits=k, shuffle=True, random_state=self.seed)
            splits = list(splitter.split(np.zeros((n_scen, 1))))

        oof_scores = np.zeros(n_scen, dtype=np.float64)
        for tr_idx, va_idx in splits:
            X_tr_fold = np.vstack([blk[tr_idx] for blk in X_aug_blocks])
            y_tr_fold = np.concatenate([y_nadir[tr_idx] for _ in X_aug_blocks])
            fold_reg = self._make_base()
            fold_reg.fit(X_tr_fold, y_tr_fold)
            # Predict once per held-out scenario on the first noisy realization (N_cal == N_scenarios)
            oof_scores[va_idx] = np.asarray(
                fold_reg.predict(X_aug_blocks[0][va_idx]), dtype=np.float64
            ).ravel()

        # Fit final base regressor on all augmented training blocks
        X_full = np.vstack(X_aug_blocks)
        y_full = np.concatenate([y_nadir for _ in X_aug_blocks])
        self.base_model = self._make_base()
        self.base_model.fit(X_full, y_full)

        # Fit calibrator on strictly out-of-scenario OOF scores
        self.effective_method_ = self.method
        if self.method == "isotonic":
            if n_scen >= 30 and len(np.unique(y_sec)) >= 2:
                self.isotonic_x, self.isotonic_y = _pava_isotonic(
                    [float(s) for s in oof_scores], [float(y) for y in y_sec]
                )
            else:
                self.effective_method_ = "platt"

        if self.effective_method_ == "platt":
            if len(np.unique(y_sec)) >= 2 and len(np.unique(oof_scores)) >= 2:
                try:
                    lr_clf = LogisticRegression(
                        C=1e3, solver="lbfgs", max_iter=1000, random_state=self.seed
                    )
                    lr_clf.fit(oof_scores.reshape(-1, 1), y_sec)
                    a = float(lr_clf.coef_[0][0])
                    b = float(lr_clf.intercept_[0])
                    if a > 0.0 and math.isfinite(a) and math.isfinite(b):
                        self.platt_a = a
                        self.platt_b = b
                    else:
                        self.platt_a = 8.0
                        self.platt_b = -self.threshold * 8.0
                except Exception:
                    self.platt_a = 8.0
                    self.platt_b = -self.threshold * 8.0
            else:
                self.platt_a = 8.0
                self.platt_b = -self.threshold * 8.0

        return self

    def predict_nadir(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.base_model.predict(X), dtype=np.float64).ravel()

    def _calibrate_single(self, score: float) -> float:
        if math.isnan(score):
            return 0.5
        if math.isinf(score):
            return 1.0 if score > 0 else 0.0
        if self.effective_method_ == "isotonic" and self.isotonic_x:
            if score <= self.isotonic_x[0]:
                return float(self.isotonic_y[0])
            if score >= self.isotonic_x[-1]:
                return float(self.isotonic_y[-1])
            idx = int(np.searchsorted(self.isotonic_x, score, side="right")) - 1
            idx = max(0, min(idx, len(self.isotonic_x) - 2))
            x0, x1 = self.isotonic_x[idx], self.isotonic_x[idx + 1]
            y0, y1 = self.isotonic_y[idx], self.isotonic_y[idx + 1]
            span = x1 - x0
            if span <= 0.0:
                return float(y1)
            w = max(0.0, min(1.0, (score - x0) / span))
            return float((1.0 - w) * y0 + w * y1)

        z = self.platt_a * score + self.platt_b
        if z > 35.0:
            return 1.0
        if z < -35.0:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_nadir(X)
        probs = np.empty((len(scores), 2), dtype=np.float64)
        for i, s in enumerate(scores):
            p = max(0.0, min(1.0, self._calibrate_single(float(s))))
            probs[i, 0] = 1.0 - p
            probs[i, 1] = p
        return probs


def _tune_ridge_alpha_on_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray],
    y_val: Optional[np.ndarray],
    alpha_grid: Sequence[float] = RIDGE_NOISE_ALPHA_GRID,
    fallback_alpha: float = 0.1,
) -> float:
    """Tune Ridge alpha strictly on train -> val (min val MAE); zero test/OOD exposure."""
    if X_val is None or y_val is None or len(X_val) < 2 or len(X_train) < 2:
        return float(fallback_alpha)
    best_alpha = float(fallback_alpha)
    best_mae = float("inf")
    for alpha in alpha_grid:
        reg = LinearNadirRegressor(alpha=float(alpha), scale_features=True)
        reg.fit(X_train, y_train)
        pred = reg.predict(X_val)
        mae = float(np.mean(np.abs(pred - y_val)))
        if mae < best_mae - 1e-12:
            best_mae = mae
            best_alpha = float(alpha)
    return best_alpha


def _eval_regression_and_classification(
    y_hat: np.ndarray,
    p_sec: np.ndarray,
    y_true: np.ndarray,
    ys_true: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    err = y_hat - y_true
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    med_ae = float(np.median(abs_err))
    p95_ae = float(np.percentile(abs_err, 95.0))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    y_sec_pred = (p_sec >= 0.5).astype(int)
    cls_m = compute_binary_security_metrics(ys_true, y_sec_pred, p_secure=p_sec)
    ece = float(expected_calibration_error(ys_true, p_sec, n_bins=10, threshold=threshold))
    brier = float(calc_brier_score(ys_true, p_sec, threshold=threshold))

    return {
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "median_ae": med_ae,
        "p95_ae": p95_ae,
        "r2": float(r2),
        "precision": float(cls_m["precision"]),
        "recall": float(cls_m["recall"]),
        "f1": float(cls_m["f1"]),
        "fnr_insecure": float(cls_m["fnr_insecure"]),
        "missed_insecure_count": float(cls_m["missed_insecure_count"]),
        "fpr_secure": float(cls_m["fpr_secure"]),
        "brier_score": brier,
        "ece": ece,
    }


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


class MeasurementNoiseBenchmark:
    """Evaluates prediction and calibration degradation under additive Gaussian PMU noise.

    Supports both:
    - Multi-trial clean-trained noise stress (backward-compatible ``run()``), and
    - Unconfounded matched-noise vs. clean-trained mismatch Monte Carlo study
      (``run_matched_vs_mismatched()``) across IEEE C37.118 compliance (0-5 mHz),
      degraded (10 mHz), and high-noise stress (20 mHz) regimes.
    """

    def __init__(
        self,
        noise_levels: Optional[List[float]] = None,
        rocof_noise_levels: Optional[List[float]] = None,
        t_obs: float = 1.0,
        threshold: float = 49.50,
        f_nominal: float = 50.0,
        seed: int = 42,
        n_trials: int = 5,
    ) -> None:
        raw_levels = (
            noise_levels
            if noise_levels is not None
            else list(DEFAULT_MATCHED_NOISE_LEVELS_HZ)
        )
        for s in raw_levels:
            if s < 0.0:
                raise ValueError(f"Noise standard deviation must be non-negative, got {s}")
        if int(n_trials) < 1:
            raise ValueError(f"n_trials must be >= 1, got {n_trials}")

        self.noise_levels = sorted(list(dict.fromkeys([float(s) for s in raw_levels])))
        self.rocof_noise_levels = rocof_noise_levels
        self.t_obs = float(t_obs)
        self.threshold = float(threshold)
        self.f_nominal = float(f_nominal)
        self.seed = int(seed)
        self.n_trials = int(n_trials)

    def _inject_noise_into_scenarios(
        self,
        scenarios: List[Dict[str, Any]],
        noise_std: float,
        seed: int,
    ) -> List[Dict[str, Any]]:
        """Inject reproducible Gaussian noise into PMU bus frequencies, magnitudes, and angles,
        then recompute causal ROCOF and PMU system frequency through production PMURecorder functions.
        Never mutates the input scenarios.
        """
        if noise_std <= 0.0:
            return scenarios

        scale_ratio = float(noise_std / 0.005)
        sigma_v = min(0.02, 0.0005 * scale_ratio)
        sigma_theta_deg = min(2.0, 0.05 * scale_ratio)

        corrupted: List[Dict[str, Any]] = []
        for idx, s in enumerate(scenarios):
            s_copy = dict(s)
            meta = dict(s.get("metadata", {}))
            fps = float(meta.get("fps", 50.0))

            bf = np.asarray(s["bus_frequencies"], dtype=float)
            br = np.asarray(s.get("bus_rocof", np.zeros_like(bf)), dtype=float)
            vm = np.asarray(s["voltage_magnitudes"], dtype=float)
            va = np.asarray(s["voltage_angles"], dtype=float)

            cfg = PMUNoiseConfig(
                sigma_f=float(noise_std),
                sigma_rocof=0.0,
                sigma_v=sigma_v,
                sigma_theta_deg=sigma_theta_deg,
                seed=int(seed),
            )
            f_noisy, rocof_noisy, v_noisy, theta_noisy = apply_pmu_measurement_noise(
                bf, br, vm, va, noise_config=cfg, seed_offset=idx, fps=fps
            )
            f_sys_noisy = estimate_pmu_system_frequency(f_noisy)

            s_copy["bus_frequencies"] = f_noisy
            s_copy["bus_rocof"] = rocof_noisy
            s_copy["voltage_magnitudes"] = v_noisy
            s_copy["voltage_angles"] = theta_noisy
            s_copy["pmu_sys_frequency"] = f_sys_noisy
            # Overwrite coi_frequency with noisy PMU estimate so zero uncorrupted simulator COI can leak
            s_copy["coi_frequency"] = f_sys_noisy
            meta["is_noisy"] = True
            meta["noise_sigma_f_hz"] = float(noise_std)
            s_copy["metadata"] = meta
            corrupted.append(s_copy)
        return corrupted

    def _extract_noisy_features(
        self,
        scenarios: List[Dict[str, Any]],
        extractor: FeatureExtractor,
        noise_std: float,
        seed: int,
    ) -> np.ndarray:
        target = (
            scenarios
            if noise_std <= 0.0
            else self._inject_noise_into_scenarios(scenarios, noise_std=noise_std, seed=seed)
        )
        X_df, _, _, _ = extractor.transform_batch(target, t_obs=self.t_obs, as_dataframe=True)
        return X_df.values if hasattr(X_df, "values") else np.asarray(X_df, dtype=float)

    def run(
        self,
        scenarios: List[Dict[str, Any]],
        regressor_type: str = "gbdt",
        classifier_type: str = "calibrated_gb",
        regressor: Optional[Any] = None,
        classifier: Optional[Any] = None,
        n_trials: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Train on clean train (+ val) and evaluate across PMU noise levels on held-out test.

        Runs ``n_trials`` independent Monte Carlo realizations per non-zero noise level and
        reports both multi-trial mean (for backward-compatible columns) and standard deviation.
        """
        base_columns = ["noise_std_hz", "mae", "rmse", "ece"]
        if not scenarios:
            return {
                "columns": base_columns,
                "results": [],
                "partition_protocol": "empty",
            }

        eff_trials = self.n_trials if n_trials is None else max(1, int(n_trials))
        train_raw, val_raw, test_raw, _, protocol = split_scenarios_by_partition(
            scenarios, random_state=self.seed
        )
        train_scens, _ = WindowSensitivityBenchmark.filter_causal_scenarios(train_raw, self.t_obs)
        val_scens, _ = WindowSensitivityBenchmark.filter_causal_scenarios(val_raw, self.t_obs)
        test_scens, _ = WindowSensitivityBenchmark.filter_causal_scenarios(test_raw, self.t_obs)

        extractor = FeatureExtractor(t_obs=self.t_obs, f_nominal=self.f_nominal, strict_nadir=True)

        X_tr_df, y_tr_raw, _, _ = extractor.transform_batch(train_scens, t_obs=self.t_obs, as_dataframe=True)
        X_train = X_tr_df.values if hasattr(X_tr_df, "values") else np.asarray(X_tr_df, dtype=float)
        y_train = np.asarray(y_tr_raw, dtype=float)
        ys_train = np.where(y_train >= self.threshold, 1, 0).astype(int)

        if len(val_scens) > 0:
            X_va_df, y_va_raw, _, _ = extractor.transform_batch(val_scens, t_obs=self.t_obs, as_dataframe=True)
            X_val = X_va_df.values if hasattr(X_va_df, "values") else np.asarray(X_va_df, dtype=float)
            y_val = np.asarray(y_va_raw, dtype=float)
        else:
            X_val, y_val = None, None

        X_te_clean_df, y_te_raw, _, _ = extractor.transform_batch(test_scens, t_obs=self.t_obs, as_dataframe=True)
        X_test_clean = X_te_clean_df.values if hasattr(X_te_clean_df, "values") else np.asarray(X_te_clean_df, dtype=float)
        y_test = np.asarray(y_te_raw, dtype=float)
        ys_test = np.where(y_test >= self.threshold, 1, 0).astype(int)
        feature_names = list(X_te_clean_df.columns) if hasattr(X_te_clean_df, "columns") else []

        if regressor is not None and getattr(regressor, "n_features_in_", X_test_clean.shape[1]) == X_test_clean.shape[1]:
            reg = regressor
        else:
            try:
                reg = get_nadir_regressor(regressor_type, random_state=self.seed)
            except TypeError:
                reg = get_nadir_regressor(regressor_type)
            except Exception:
                reg = LinearNadirRegressor()
            reg.fit(X_train, y_train)

        if classifier is not None and getattr(classifier, "n_features_in_", X_test_clean.shape[1]) == X_test_clean.shape[1]:
            clf = classifier
        else:
            if classifier_type == "calibrated_gb":
                clf = CalibratedGBDTClassifier(
                    method="platt",
                    threshold=self.threshold,
                    random_state=self.seed,
                )
                if X_val is not None and y_val is not None and len(X_val) >= 2:
                    clf.fit(X_train, y_train, ys_train, X_cal=X_val, y_cal=y_val)
                else:
                    clf.fit(X_train, y_train, ys_train)
            else:
                try:
                    clf = get_security_classifier(classifier_type, threshold=self.threshold)
                except Exception:
                    clf = CalibratedGBDTClassifier(method="platt", threshold=self.threshold)
                clf.fit(X_train, ys_train)

        probs_clean_ref = clf.predict_proba(X_test_clean)
        p_clean_sec = np.asarray(
            probs_clean_ref[:, 1] if hasattr(probs_clean_ref, "ndim") and probs_clean_ref.ndim > 1 else probs_clean_ref,
            dtype=float,
        )

        rows: List[Dict[str, Any]] = []
        for idx, noise in enumerate(self.noise_levels):
            trial_count = 1 if noise == 0.0 else eff_trials
            trial_metrics: List[Dict[str, float]] = []
            trial_prob_mad: List[float] = []

            for t_idx in range(trial_count):
                if noise == 0.0:
                    X_eval = X_test_clean
                else:
                    trial_seed = (
                        self.seed
                        + 5_000_000
                        + idx * 100_000
                        + t_idx * 10_000
                        + int(round(noise * 100_000))
                    )
                    X_eval = self._extract_noisy_features(
                        test_scens, extractor, noise_std=noise, seed=trial_seed
                    )

                y_hat = np.asarray(reg.predict(X_eval), dtype=float).ravel()
                probs = clf.predict_proba(X_eval)
                p_sec = np.asarray(
                    probs[:, 1] if hasattr(probs, "ndim") and probs.ndim > 1 else probs,
                    dtype=float,
                )
                m = _eval_regression_and_classification(y_hat, p_sec, y_test, ys_test, self.threshold)
                trial_metrics.append(m)
                mad = float(np.mean(np.abs(p_sec - p_clean_sec))) if len(p_sec) > 0 else 0.0
                trial_prob_mad.append(mad)

            mae_mean, mae_std = _mean_std([m["mae"] for m in trial_metrics])
            rmse_mean, rmse_std = _mean_std([m["rmse"] for m in trial_metrics])
            bias_mean, _ = _mean_std([m["bias"] for m in trial_metrics])
            med_mean, _ = _mean_std([m["median_ae"] for m in trial_metrics])
            p95_mean, _ = _mean_std([m["p95_ae"] for m in trial_metrics])
            r2_mean, _ = _mean_std([m["r2"] for m in trial_metrics])
            prec_mean, _ = _mean_std([m["precision"] for m in trial_metrics])
            rec_mean, _ = _mean_std([m["recall"] for m in trial_metrics])
            f1_mean, f1_std = _mean_std([m["f1"] for m in trial_metrics])
            fnr_mean, fnr_std = _mean_std([m["fnr_insecure"] for m in trial_metrics])
            missed_mean, missed_std = _mean_std([m["missed_insecure_count"] for m in trial_metrics])
            fpr_mean, _ = _mean_std([m["fpr_secure"] for m in trial_metrics])
            brier_mean, brier_std = _mean_std([m["brier_score"] for m in trial_metrics])
            ece_mean, ece_std = _mean_std([m["ece"] for m in trial_metrics])
            mad_mean, _ = _mean_std(trial_prob_mad)

            rows.append({
                "noise_std_hz": float(noise),
                "mae": round(mae_mean, 4),
                "mae_std": round(mae_std, 4),
                "rmse": round(rmse_mean, 4),
                "rmse_std": round(rmse_std, 4),
                "bias": round(bias_mean, 4),
                "median_ae": round(med_mean, 4),
                "p95_ae": round(p95_mean, 4),
                "r2": round(r2_mean, 4),
                "precision": round(prec_mean, 4),
                "recall": round(rec_mean, 4),
                "f1": round(f1_mean, 4),
                "f1_std": round(f1_std, 4),
                "fnr_insecure": round(fnr_mean, 4),
                "fnr_std": round(fnr_std, 4),
                "missed_insecure_count": int(round(missed_mean)),
                "missed_insecure_mean": round(missed_mean, 4),
                "missed_insecure_std": round(missed_std, 4),
                "fpr_secure": round(fpr_mean, 4),
                "brier_score": round(brier_mean, 4),
                "brier_std": round(brier_std, 4),
                "ece": round(ece_mean, 4),
                "ece_std": round(ece_std, 4),
                "prob_stability_mad": round(mad_mean, 4),
                "n_trials": int(trial_count),
                "n_features_used": int(X_test_clean.shape[1]),
                "mae_raw": round(mae_mean, 4),
                "rmse_raw": round(rmse_mean, 4),
                "f1_raw": round(f1_mean, 4),
            })

        return {
            "columns": base_columns,
            "results": rows,
            "partition_protocol": protocol,
            "n_train": len(train_scens),
            "n_val": len(val_scens),
            "n_test": len(test_scens),
            "n_trials": eff_trials,
            "feature_names": feature_names,
        }

    def run_matched_vs_mismatched(
        self,
        scenarios: List[Dict[str, Any]],
        noise_levels: Optional[Sequence[float]] = None,
        n_trials: Optional[int] = None,
        n_train_aug: int = 3,
        ridge_alpha_grid: Sequence[float] = RIDGE_NOISE_ALPHA_GRID,
        gbdt_params: Optional[Dict[str, Any]] = None,
        include_ood: bool = True,
    ) -> Dict[str, Any]:
        """Run unconfounded matched-noise vs. clean-trained mismatch Monte Carlo study.

        - **Matched-noise protocol (primary)**: augments `train` and `val` with matched Gaussian PMU
          noise at `sigma_f` (disjoint seeds from test/OOD), tunes Ridge `alpha` strictly on noisy
          `train -> val`, fits `CalibratedRidge` (Platt & Isotonic) and `CalibratedGBDT` (Platt &
          Isotonic) via scenario-grouped 5-fold OOF calibration on `train+val`, and evaluates across
          `n_trials` independent test & OOD realizations.
        - **Clean-trained mismatch protocol (diagnostic)**: evaluates the `0 mHz`-trained models on
          the exact same `n_trials` noisy test & OOD draws to isolate train-test mismatch bias.
        """
        levels = sorted(
            list(dict.fromkeys([float(s) for s in (noise_levels if noise_levels is not None else self.noise_levels)]))
        )
        for s in levels:
            if s < 0.0:
                raise ValueError(f"Noise standard deviation must be non-negative, got {s}")
        if 0.0 not in levels:
            levels = [0.0] + levels

        eff_trials = self.n_trials if n_trials is None else max(1, int(n_trials))
        eff_aug = max(1, int(n_train_aug))
        gbdt_kw = dict(gbdt_params or {"n_estimators": 100, "learning_rate": 0.08, "max_depth": 4})

        if not scenarios:
            return {
                "rows": [],
                "mismatch_summary": [],
                "noise_levels_hz": levels,
                "n_trials": eff_trials,
                "n_train_aug": eff_aug,
            }

        train_raw, val_raw, test_raw, ood_raw, protocol = split_scenarios_by_partition(
            scenarios, random_state=self.seed
        )
        train_scens, _ = WindowSensitivityBenchmark.filter_causal_scenarios(train_raw, self.t_obs)
        val_scens, _ = WindowSensitivityBenchmark.filter_causal_scenarios(val_raw, self.t_obs)
        test_scens, _ = WindowSensitivityBenchmark.filter_causal_scenarios(test_raw, self.t_obs)
        ood_scens, _ = (
            WindowSensitivityBenchmark.filter_causal_scenarios(ood_raw, self.t_obs)
            if (include_ood and ood_raw)
            else ([], [])
        )

        extractor = FeatureExtractor(t_obs=self.t_obs, f_nominal=self.f_nominal, strict_nadir=True)
        X_tr_clean_df, y_tr_raw, _, _ = extractor.transform_batch(train_scens, t_obs=self.t_obs, as_dataframe=True)
        X_tr_clean = X_tr_clean_df.values if hasattr(X_tr_clean_df, "values") else np.asarray(X_tr_clean_df, dtype=float)
        y_tr = np.asarray(y_tr_raw, dtype=float)

        if val_scens:
            X_va_clean_df, y_va_raw, _, _ = extractor.transform_batch(val_scens, t_obs=self.t_obs, as_dataframe=True)
            X_va_clean = X_va_clean_df.values if hasattr(X_va_clean_df, "values") else np.asarray(X_va_clean_df, dtype=float)
            y_va = np.asarray(y_va_raw, dtype=float)
        else:
            X_va_clean = None
            y_va = None

        pool_scens = list(train_scens) + list(val_scens)
        y_pool = np.concatenate([y_tr, y_va]) if y_va is not None else y_tr.copy()
        X_pool_clean = np.vstack([X_tr_clean, X_va_clean]) if X_va_clean is not None else X_tr_clean.copy()
        n_tr = len(train_scens)

        X_te_clean_df, y_te_raw, _, _ = extractor.transform_batch(test_scens, t_obs=self.t_obs, as_dataframe=True)
        X_te_clean = X_te_clean_df.values if hasattr(X_te_clean_df, "values") else np.asarray(X_te_clean_df, dtype=float)
        y_te = np.asarray(y_te_raw, dtype=float)
        ys_te = (y_te >= self.threshold).astype(int)

        eval_splits: List[Tuple[str, List[Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, int]] = [
            ("ID Test", test_scens, X_te_clean, y_te, ys_te, 5_000_000),
        ]
        if ood_scens:
            X_ood_clean_df, y_ood_raw, _, _ = extractor.transform_batch(ood_scens, t_obs=self.t_obs, as_dataframe=True)
            X_ood_clean = X_ood_clean_df.values if hasattr(X_ood_clean_df, "values") else np.asarray(X_ood_clean_df, dtype=float)
            y_ood = np.asarray(y_ood_raw, dtype=float)
            ys_ood = (y_ood >= self.threshold).astype(int)
            eval_splits.append(("OOD-All", ood_scens, X_ood_clean, y_ood, ys_ood, 7_000_000))

        # 1. Fit clean (0 mHz) models strictly on train+val (alpha tuned on train -> val)
        clean_alpha = _tune_ridge_alpha_on_val(
            X_tr_clean, y_tr, X_va_clean, y_va, alpha_grid=ridge_alpha_grid, fallback_alpha=0.1
        )

        def _fit_four_models(
            aug_blocks: List[np.ndarray],
            ridge_alpha_val: float,
            is_clean: bool,
        ) -> Dict[str, Tuple[str, Any]]:
            if is_clean:
                ys_tr_loc = (y_tr >= self.threshold).astype(int)
                has_va = X_va_clean is not None and y_va is not None and len(X_va_clean) >= 2
                m_rp = CalibratedRidgeClassifier(
                    method="platt",
                    threshold=self.threshold,
                    alpha=ridge_alpha_val,
                    random_state=self.seed,
                    cv_folds=5,
                    fit_full_after_cal=has_va,
                )
                m_ri = CalibratedRidgeClassifier(
                    method="isotonic",
                    threshold=self.threshold,
                    alpha=ridge_alpha_val,
                    random_state=self.seed,
                    cv_folds=5,
                    fit_full_after_cal=has_va,
                )
                m_gp = CalibratedGBDTClassifier(
                    method="platt",
                    threshold=self.threshold,
                    n_estimators=int(gbdt_kw.get("n_estimators", 100)),
                    learning_rate=float(gbdt_kw.get("learning_rate", 0.08)),
                    max_depth=int(gbdt_kw.get("max_depth", 4)),
                    random_state=self.seed,
                    cv_folds=5,
                    fit_full_after_cal=has_va,
                )
                m_gi = CalibratedGBDTClassifier(
                    method="isotonic",
                    threshold=self.threshold,
                    n_estimators=int(gbdt_kw.get("n_estimators", 100)),
                    learning_rate=float(gbdt_kw.get("learning_rate", 0.08)),
                    max_depth=int(gbdt_kw.get("max_depth", 4)),
                    random_state=self.seed,
                    cv_folds=5,
                    fit_full_after_cal=has_va,
                )
                for m_obj in (m_rp, m_ri, m_gp, m_gi):
                    if has_va:
                        m_obj.fit(X_tr_clean, y_tr, ys_tr_loc, X_cal=X_va_clean, y_cal=y_va)
                    else:
                        m_obj.fit(X_tr_clean, y_tr, ys_tr_loc)
            else:
                m_rp = _ScenarioGroupedCalibratedModel(
                    family="ridge", method="platt", threshold=self.threshold,
                    alpha=ridge_alpha_val, cv_folds=5, seed=self.seed,
                ).fit_grouped(aug_blocks, y_pool)
                m_ri = _ScenarioGroupedCalibratedModel(
                    family="ridge", method="isotonic", threshold=self.threshold,
                    alpha=ridge_alpha_val, cv_folds=5, seed=self.seed,
                ).fit_grouped(aug_blocks, y_pool)
                m_gp = _ScenarioGroupedCalibratedModel(
                    family="gbdt", method="platt", threshold=self.threshold,
                    gbdt_params=gbdt_kw, cv_folds=5, seed=self.seed,
                ).fit_grouped(aug_blocks, y_pool)
                m_gi = _ScenarioGroupedCalibratedModel(
                    family="gbdt", method="isotonic", threshold=self.threshold,
                    gbdt_params=gbdt_kw, cv_folds=5, seed=self.seed,
                ).fit_grouped(aug_blocks, y_pool)

            return {
                "calibrated_ridge_platt": ("Calibrated Ridge (Platt)", m_rp),
                "calibrated_ridge_iso": ("Calibrated Ridge (Isotonic)", m_ri),
                "calibrated_gb_platt": ("Calibrated GBDT (Platt)", m_gp),
                "calibrated_gb_iso": ("Calibrated GBDT (Isotonic)", m_gi),
            }

        clean_models = _fit_four_models([X_pool_clean], clean_alpha, is_clean=True)

        rows: List[Dict[str, Any]] = []
        matched_lookup: Dict[Tuple[str, str, float], Dict[str, Any]] = {}
        mismatch_lookup: Dict[Tuple[str, str, float], Dict[str, Any]] = {}

        for level_idx, noise_hz in enumerate(levels):
            noise_mhz = round(noise_hz * 1000.0, 2)
            trial_count = 1 if noise_hz == 0.0 else eff_trials

            # Fit matched-noise models on disjoint training seeds at sigma_f
            if noise_hz == 0.0:
                matched_models = clean_models
                matched_alpha = clean_alpha
            else:
                aug_blocks: List[np.ndarray] = []
                for aug_idx in range(eff_aug):
                    tr_seed = (
                        self.seed
                        + 1_000_000
                        + level_idx * 100_000
                        + aug_idx * 10_000
                        + int(round(noise_hz * 100_000))
                    )
                    X_blk = self._extract_noisy_features(
                        pool_scens, extractor, noise_std=noise_hz, seed=tr_seed
                    )
                    aug_blocks.append(X_blk)

                # Tune matched Ridge alpha strictly on noisy train -> noisy val
                if y_va is not None and len(y_va) >= 2:
                    X_tr_noisy = np.vstack([blk[:n_tr] for blk in aug_blocks])
                    y_tr_noisy = np.concatenate([y_tr for _ in aug_blocks])
                    X_va_noisy = np.vstack([blk[n_tr:] for blk in aug_blocks])
                    y_va_noisy = np.concatenate([y_va for _ in aug_blocks])
                    matched_alpha = _tune_ridge_alpha_on_val(
                        X_tr_noisy, y_tr_noisy, X_va_noisy, y_va_noisy,
                        alpha_grid=ridge_alpha_grid, fallback_alpha=clean_alpha,
                    )
                else:
                    matched_alpha = clean_alpha

                matched_models = _fit_four_models(aug_blocks, matched_alpha, is_clean=False)

            # Generate paired test & OOD noisy draws shared identically by both protocols
            for split_label, split_scens, X_split_clean, y_split, ys_split, seed_ns in eval_splits:
                X_eval_trials: List[np.ndarray] = []
                if noise_hz == 0.0:
                    X_eval_trials.append(X_split_clean)
                else:
                    for t_idx in range(trial_count):
                        eval_seed = (
                            self.seed
                            + seed_ns
                            + level_idx * 100_000
                            + t_idx * 10_000
                            + int(round(noise_hz * 100_000))
                        )
                        X_eval_trials.append(
                            self._extract_noisy_features(
                                split_scens, extractor, noise_std=noise_hz, seed=eval_seed
                            )
                        )

                for protocol_name, model_bundle, used_alpha in (
                    ("matched_noise", matched_models, matched_alpha),
                    ("clean_mismatched", clean_models, clean_alpha),
                ):
                    for m_key, (m_label, m_obj) in model_bundle.items():
                        t_metrics: List[Dict[str, float]] = []
                        for X_ev in X_eval_trials:
                            y_hat = m_obj.predict_nadir(X_ev)
                            p_sec = m_obj.predict_proba(X_ev)[:, 1]
                            t_metrics.append(
                                _eval_regression_and_classification(
                                    y_hat, p_sec, y_split, ys_split, self.threshold
                                )
                            )

                        mae_m, mae_s = _mean_std([x["mae"] for x in t_metrics])
                        rmse_m, rmse_s = _mean_std([x["rmse"] for x in t_metrics])
                        r2_m, _ = _mean_std([x["r2"] for x in t_metrics])
                        brier_m, brier_s = _mean_std([x["brier_score"] for x in t_metrics])
                        ece_m, ece_s = _mean_std([x["ece"] for x in t_metrics])
                        f1_m, f1_s = _mean_std([x["f1"] for x in t_metrics])
                        fnr_m, fnr_s = _mean_std([x["fnr_insecure"] for x in t_metrics])
                        miss_m, miss_s = _mean_std([x["missed_insecure_count"] for x in t_metrics])

                        rec = {
                            "protocol": protocol_name,
                            "model": m_label,
                            "model_key": m_key,
                            "split": split_label,
                            "noise_std_hz": round(noise_hz, 5),
                            "noise_std_mhz": round(noise_mhz, 2),
                            "n_trials": int(trial_count),
                            "n_scenarios": int(len(y_split)),
                            "tuned_param": (
                                f"alpha={used_alpha:g}" if "ridge" in m_key else "gbdt_tuned"
                            ),
                            "mae_mean_hz": round(mae_m, 4),
                            "mae_std_hz": round(mae_s, 4),
                            "rmse_mean_hz": round(rmse_m, 4),
                            "rmse_std_hz": round(rmse_s, 4),
                            "r2_mean": round(r2_m, 4),
                            "brier_mean": round(brier_m, 4),
                            "brier_std": round(brier_s, 4),
                            "ece_mean": round(ece_m, 4),
                            "ece_std": round(ece_s, 4),
                            "f1_mean": round(f1_m, 4),
                            "f1_std": round(f1_s, 4),
                            "fnr_insecure_mean": round(fnr_m, 4),
                            "fnr_insecure_std": round(fnr_s, 4),
                            "missed_insecure_mean": round(miss_m, 4),
                            "missed_insecure_std": round(miss_s, 4),
                        }
                        rows.append(rec)
                        if protocol_name == "matched_noise":
                            matched_lookup[(m_key, split_label, noise_hz)] = rec
                        else:
                            mismatch_lookup[(m_key, split_label, noise_hz)] = rec

        mismatch_summary: List[Dict[str, Any]] = []
        for (m_key, split_label, noise_hz), m_rec in matched_lookup.items():
            c_rec = mismatch_lookup[(m_key, split_label, noise_hz)]
            mismatch_summary.append({
                "model": m_rec["model"],
                "model_key": m_key,
                "split": split_label,
                "noise_std_hz": m_rec["noise_std_hz"],
                "noise_std_mhz": m_rec["noise_std_mhz"],
                "matched_mae_hz": m_rec["mae_mean_hz"],
                "mismatched_mae_hz": c_rec["mae_mean_hz"],
                "mismatch_mae_bias_hz": round(c_rec["mae_mean_hz"] - m_rec["mae_mean_hz"], 4),
                "matched_brier": m_rec["brier_mean"],
                "mismatched_brier": c_rec["brier_mean"],
                "mismatch_brier_delta": round(c_rec["brier_mean"] - m_rec["brier_mean"], 4),
                "matched_f1": m_rec["f1_mean"],
                "mismatched_f1": c_rec["f1_mean"],
            })

        return {
            "rows": rows,
            "mismatch_summary": mismatch_summary,
            "partition_protocol": protocol,
            "noise_levels_hz": levels,
            "n_trials": eff_trials,
            "n_train_aug": eff_aug,
            "n_train_val": len(pool_scens),
            "n_test": len(test_scens),
            "n_ood": len(ood_scens),
            "clean_ridge_alpha": clean_alpha,
        }

    @staticmethod
    def matched_to_dataframe(results: Dict[str, Any]) -> pd.DataFrame:
        rows = results.get("rows", [])
        return pd.DataFrame(rows)

    @staticmethod
    def compare_ols_vs_endpoint_rocof(
        scenarios: Optional[List[Dict[str, Any]]] = None,
        noise_std: float = 0.03,
        n_trials: int = 50,
        seed: int = 99,
    ) -> Dict[str, Any]:
        """Compare Monte Carlo slope variance of windowed OLS vs 2-point finite difference."""
        if n_trials <= 0:
            raise ValueError("n_trials must be >= 1")

        rng = random.Random(seed)
        true_slope = -0.50
        dt = 0.02
        n_points = 26
        t_vals = [i * dt for i in range(n_points)]

        ols_slopes: List[float] = []
        ols_5pt_slopes: List[float] = []
        fd_slopes: List[float] = []
        fps_eff = 1.0 / dt

        for _ in range(n_trials):
            noisy_f = [50.0 + true_slope * t + rng.gauss(0.0, noise_std) for t in t_vals]

            fd = (noisy_f[1] - noisy_f[0]) / dt
            fd_slopes.append(fd)

            # Instantaneous 5-point causal backward OLS ROCOF: 0.1*fps*(2*(f_4-f_0) + (f_3-f_1))
            ols5 = 0.1 * fps_eff * (2.0 * (noisy_f[4] - noisy_f[0]) + (noisy_f[3] - noisy_f[1]))
            ols_5pt_slopes.append(ols5)

            n = len(t_vals)
            mean_t = sum(t_vals) / n
            mean_f = sum(noisy_f) / n
            ss_tt = sum((t - mean_t) ** 2 for t in t_vals)
            ss_tf = sum((t - mean_t) * (f - mean_f) for t, f in zip(t_vals, noisy_f))
            ols = ss_tf / ss_tt if ss_tt > 0 else 0.0
            ols_slopes.append(ols)

        mean_fd = sum(fd_slopes) / len(fd_slopes)
        var_fd = sum((v - mean_fd) ** 2 for v in fd_slopes) / len(fd_slopes)

        mean_ols = sum(ols_slopes) / len(ols_slopes)
        var_ols = sum((v - mean_ols) ** 2 for v in ols_slopes) / len(ols_slopes)

        mean_ols5 = sum(ols_5pt_slopes) / len(ols_5pt_slopes)
        var_ols5 = sum((v - mean_ols5) ** 2 for v in ols_5pt_slopes) / len(ols_5pt_slopes)

        variance_ratio = float(var_ols / var_fd) if var_fd > 0 else 0.0
        variance_ratio_5pt = float(var_ols5 / var_fd) if var_fd > 0 else 0.0
        verified = bool(variance_ratio < 0.15)

        return {
            "var_ols": float(round(var_ols, 6)),
            "var_ols_5pt": float(round(var_ols5, 6)),
            "var_endpoint": float(round(var_fd, 6)),
            "variance_ratio": float(round(variance_ratio, 4)),
            "variance_ratio_5pt": float(round(variance_ratio_5pt, 4)),
            "n_points_window": int(n_points),
            "n_points_instantaneous": 5,
            "analytical_reduction_5pt_pct": 95.0,
            "analytical_reduction_26pt_pct": 99.97,
            "noise_resilience_verified": verified,
        }

    def to_dataframe(self, results: Dict[str, Any]) -> pd.DataFrame:
        rows = results.get("results", [])
        cols = results.get("columns", ["noise_std_hz", "mae", "rmse", "ece"])
        df = pd.DataFrame(rows)
        present_cols = [c for c in cols if c in df.columns]
        extra_cols = [c for c in df.columns if c not in present_cols]
        return df[present_cols + extra_cols] if not df.empty else pd.DataFrame(columns=cols)

    def to_markdown(self, results: Dict[str, Any]) -> str:
        df = self.to_dataframe(results)
        if df.empty:
            return ""
        headers = [str(c) for c in df.columns]
        lines = ["| " + " | ".join(headers) + " |"]
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, row in df.iterrows():
            vals = []
            for v in row:
                if isinstance(v, (int, np.integer)):
                    vals.append(str(int(v)))
                elif isinstance(v, (float, np.floating)):
                    vals.append(f"{v:.4f}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)
