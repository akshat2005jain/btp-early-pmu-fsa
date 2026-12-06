"""Detection-delay sensitivity sweep & pre-event 1 s baseline evaluation (Task 5.6c/d).

Re-extracts strictly causal ``T_obs = 1.0 s`` PMU windows starting at ``t_start = t_event + delay``
across ``delay_ms in [0, 40, 80, 120, 160, 200] ms``, comparing:
1. Nominal frequency reference (``f_ref = 50.000 Hz``), and
2. Measured pre-event 1 s baseline (``f_ref = mean(f_sys_pmu[t_event - 1.0, t_event))``),
under both clean (``0 mHz``) and realistic IEEE C37.118 steady-state PMU noise (``5 mHz``, 5 trials).

The deployed models are trained on delay-0 windows only. A delay-augmented Calibrated Ridge (Platt),
trained and calibrated on train/val windows at every swept delay, is evaluated alongside them to
measure how much of the delay degradation is train/serve misalignment.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from pmu_fsa.evaluation.noise_stress import MeasurementNoiseBenchmark, _eval_regression_and_classification, _mean_std
from pmu_fsa.evaluation.sensitivity import split_scenarios_by_partition
from pmu_fsa.features.extractor import CANONICAL_FEATURE_NAMES, extract_features
from pmu_fsa.features.window_slicer import extract_causal_window
from pmu_fsa.models.calibrated_gb import CalibratedGBDTClassifier, CalibratedRidgeClassifier
from pmu_fsa.simulation.pmu_recorder import estimate_pmu_system_frequency

DEFAULT_DELAY_MS: Tuple[int, ...] = (0, 40, 80, 120, 160, 200)


def compute_pre_event_baseline_hz(
    scenario: Dict[str, Any],
    pre_window_s: float = 1.0,
    fallback_f_nominal: float = 50.0,
) -> float:
    """Compute strictly pre-event mean PMU system frequency over ``[t_event - pre_window_s, t_event)``."""
    ts = np.asarray(scenario["timestamps"], dtype=np.float64)
    meta = scenario.get("metadata", {})
    t_event = float(meta.get("t_disturb", 1.0))

    if "bus_frequencies" in scenario:
        bf = np.asarray(scenario["bus_frequencies"], dtype=np.float64)
        f_sys = estimate_pmu_system_frequency(bf)
    elif "pmu_sys_frequency" in scenario:
        f_sys = np.asarray(scenario["pmu_sys_frequency"], dtype=np.float64).ravel()
    else:
        return float(meta.get("f_nominal", fallback_f_nominal))

    pre_mask = (ts >= t_event - float(pre_window_s) - 1e-9) & (ts < t_event - 1e-9)
    if not np.any(pre_mask):
        pre_mask = ts <= t_event + 1e-9
    if not np.any(pre_mask):
        return float(meta.get("f_nominal", fallback_f_nominal))
    return float(np.mean(f_sys[pre_mask]))


def extract_delayed_features_batch(
    scenarios: Sequence[Dict[str, Any]],
    delay_ms: float,
    t_obs: float = 1.0,
    baseline_mode: str = "nominal_50hz",
    f_nominal: float = 50.0,
    pre_window_s: float = 1.0,
) -> Dict[str, Any]:
    """Extract canonical 14 features from ``[t_event + delay, t_event + delay + t_obs]``.

    Returns strictly pre-nadir eligible features, nadir targets, exclusion count, and
    remaining lead times ``t_nadir - (t_event + delay + t_obs)``.
    """
    if baseline_mode not in ("nominal_50hz", "pre_event_1s"):
        raise ValueError(
            f"Unsupported baseline_mode '{baseline_mode}' (expected 'nominal_50hz' or 'pre_event_1s')"
        )

    delay_s = float(delay_ms) / 1000.0
    X_rows: List[List[float]] = []
    y_nadir: List[float] = []
    lead_times: List[float] = []
    excluded_ids: List[str] = []

    for s in scenarios:
        meta = s.get("metadata", {})
        t_event = float(meta.get("t_disturb", 1.0))
        t_start = t_event + delay_s
        t_end = t_start + float(t_obs)
        t_nadir = float(meta.get("ground_truth_t_nadir", float("inf")))

        if not (t_end < t_nadir - 1e-6):
            excluded_ids.append(str(meta.get("scenario_id", "unknown")))
            continue

        cw = extract_causal_window(s, t_obs=t_obs, t_0=t_start, strict_nadir=True)
        if baseline_mode == "pre_event_1s":
            f_ref = compute_pre_event_baseline_hz(
                s, pre_window_s=pre_window_s, fallback_f_nominal=f_nominal
            )
            # Pass f_ref explicitly and override metadata f_nominal on a shallow copy so
            # extract_features never snaps 50.0 back to metadata nominal if f_ref == 50.0.
            cw_mod = dict(cw)
            cw_meta = dict(cw.get("metadata", {}))
            cw_meta["f_nominal"] = float(f_ref)
            cw_mod["metadata"] = cw_meta
            feats = extract_features(cw_mod, t_obs=None, f_nominal=float(f_ref))
            # Reference end frequency drop to pre-event steady-state baseline rather than delayed trigger sample
            f_sys_w = estimate_pmu_system_frequency(np.asarray(cw["bus_frequencies"], dtype=np.float64))
            feats["freq_drop_end"] = float(f_sys_w[-1] - f_ref)
        else:
            feats = extract_features(cw, t_obs=None, f_nominal=float(f_nominal))

        X_rows.append([float(feats[k]) for k in CANONICAL_FEATURE_NAMES])
        y_nadir.append(float(meta["ground_truth_nadir"]))
        lead_times.append(float(t_nadir - t_end))

    X_arr = (
        np.asarray(X_rows, dtype=np.float64)
        if X_rows
        else np.empty((0, len(CANONICAL_FEATURE_NAMES)), dtype=np.float64)
    )
    y_arr = np.asarray(y_nadir, dtype=np.float64)
    lt_arr = np.asarray(lead_times, dtype=np.float64)

    return {
        "X": X_arr,
        "y_nadir": y_arr,
        "lead_times_s": lt_arr,
        "n_eligible": int(len(y_arr)),
        "n_excluded": int(len(excluded_ids)),
        "excluded_ids": excluded_ids,
        "lead_time_min_s": float(np.min(lt_arr)) if len(lt_arr) > 0 else 0.0,
        "lead_time_median_s": float(np.median(lt_arr)) if len(lt_arr) > 0 else 0.0,
        "lead_time_mean_s": float(np.mean(lt_arr)) if len(lt_arr) > 0 else 0.0,
    }


class DetectionDelayBenchmark:
    """Evaluates deployed PMU-FSA models under event-detection trigger delays and pre-event baselines."""

    def __init__(
        self,
        delays_ms: Sequence[int] = DEFAULT_DELAY_MS,
        t_obs: float = 1.0,
        threshold_hz: float = 49.50,
        f_nominal: float = 50.0,
        noise_levels_hz: Sequence[float] = (0.0, 0.005),
        n_trials_noisy: int = 5,
        seed: int = 42,
    ) -> None:
        self.delays_ms = tuple(int(d) for d in delays_ms)
        for d in self.delays_ms:
            if d < 0:
                raise ValueError(f"Detection delay must be non-negative, got {d} ms")
        self.t_obs = float(t_obs)
        self.threshold_hz = float(threshold_hz)
        self.f_nominal = float(f_nominal)
        self.noise_levels_hz = tuple(float(s) for s in noise_levels_hz)
        self.n_trials_noisy = max(1, int(n_trials_noisy))
        self.seed = int(seed)

    def _resolve_or_fit_models(
        self,
        train_scens: List[Dict[str, Any]],
        val_scens: List[Dict[str, Any]],
        models: Optional[Dict[str, Any]] = None,
        ridge_alpha: float = 0.1,
    ) -> Dict[str, Tuple[str, Any]]:
        required = (
            ("calibrated_ridge_platt", "Calibrated Ridge (Platt)"),
            ("calibrated_ridge_iso", "Calibrated Ridge (Isotonic)"),
            ("calibrated_gb_platt", "Calibrated GBDT (Platt)"),
            ("calibrated_gb_iso", "Calibrated GBDT (Isotonic)"),
        )
        resolved: Dict[str, Tuple[str, Any]] = {}
        missing_keys: List[str] = []
        for k, label in required:
            if models is not None and k in models and models[k] is not None:
                resolved[k] = (label, models[k])
            else:
                missing_keys.append(k)

        if missing_keys:
            tr_batch = extract_delayed_features_batch(
                train_scens, delay_ms=0.0, t_obs=self.t_obs, baseline_mode="nominal_50hz", f_nominal=self.f_nominal
            )
            va_batch = (
                extract_delayed_features_batch(
                    val_scens, delay_ms=0.0, t_obs=self.t_obs, baseline_mode="nominal_50hz", f_nominal=self.f_nominal
                )
                if val_scens
                else None
            )
            X_tr, y_tr = tr_batch["X"], tr_batch["y_nadir"]
            ys_tr = (y_tr >= self.threshold_hz).astype(int)
            has_va = va_batch is not None and len(va_batch["y_nadir"]) >= 2

            for k, label in required:
                if k in resolved:
                    continue
                method = "platt" if "platt" in k else "isotonic"
                if "ridge" in k:
                    m = CalibratedRidgeClassifier(
                        method=method,
                        threshold=self.threshold_hz,
                        alpha=float(ridge_alpha),
                        random_state=self.seed,
                        cv_folds=5,
                        fit_full_after_cal=has_va,
                    )
                else:
                    m = CalibratedGBDTClassifier(
                        method=method,
                        threshold=self.threshold_hz,
                        random_state=self.seed,
                        cv_folds=5,
                        fit_full_after_cal=has_va,
                    )
                if has_va:
                    m.fit(X_tr, y_tr, ys_tr, X_cal=va_batch["X"], y_cal=va_batch["y_nadir"])
                else:
                    m.fit(X_tr, y_tr, ys_tr)
                resolved[k] = (label, m)

        return resolved

    def _fit_delay_augmented_ridge(
        self,
        train_scens: List[Dict[str, Any]],
        val_scens: List[Dict[str, Any]],
        baseline_mode: str,
        ridge_alpha: float,
    ) -> CalibratedRidgeClassifier:
        """Calibrated Ridge (Platt) trained on windows at EVERY swept delay, not only delay 0.

        Train windows from the train split at each delay in ``self.delays_ms`` are stacked; Platt
        calibration uses the val split's windows at the same delays. Test and OOD windows are never
        touched, so the comparison with the delay-0 model is leakage-free.
        """
        def _stack(scens: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
            Xs, ys = [], []
            for d in self.delays_ms:
                b = extract_delayed_features_batch(
                    scens, delay_ms=d, t_obs=self.t_obs, baseline_mode=baseline_mode, f_nominal=self.f_nominal
                )
                if b["n_eligible"]:
                    Xs.append(b["X"])
                    ys.append(b["y_nadir"])
            return np.vstack(Xs), np.concatenate(ys)

        X_tr, y_tr = _stack(train_scens)
        has_va = bool(val_scens)
        m = CalibratedRidgeClassifier(
            method="platt",
            threshold=self.threshold_hz,
            alpha=float(ridge_alpha),
            random_state=self.seed,
            cv_folds=5,
            fit_full_after_cal=has_va,
        )
        ys_tr = (y_tr >= self.threshold_hz).astype(int)
        if has_va:
            X_va, y_va = _stack(val_scens)
            m.fit(X_tr, y_tr, ys_tr, X_cal=X_va, y_cal=y_va)
        else:
            m.fit(X_tr, y_tr, ys_tr)
        return m

    def run(
        self,
        scenarios: List[Dict[str, Any]],
        models: Optional[Dict[str, Any]] = None,
        baseline_modes: Sequence[str] = ("nominal_50hz", "pre_event_1s"),
        ridge_alpha: float = 0.1,
    ) -> Dict[str, Any]:
        """Run full detection-delay and pre-event baseline sweep across ID Test and OOD-All."""
        if not scenarios:
            return {"df": pd.DataFrame(), "rows": []}

        train_raw, val_raw, test_raw, ood_raw, protocol = split_scenarios_by_partition(
            scenarios, random_state=self.seed
        )
        model_bundle = self._resolve_or_fit_models(
            train_raw, val_raw, models=models, ridge_alpha=ridge_alpha
        )
        aug_models = {
            b_mode: self._fit_delay_augmented_ridge(train_raw, val_raw, b_mode, ridge_alpha)
            for b_mode in baseline_modes
        }
        noise_helper = MeasurementNoiseBenchmark(
            t_obs=self.t_obs, threshold=self.threshold_hz, f_nominal=self.f_nominal, seed=self.seed
        )

        rows: List[Dict[str, Any]] = []
        for noise_idx, noise_hz in enumerate(self.noise_levels_hz):
            noise_mhz = round(noise_hz * 1000.0, 2)
            n_trials = 1 if noise_hz <= 0.0 else self.n_trials_noisy

            # Pre-generate noisy waveforms once per trial so all delays & baseline modes share paired draws
            test_trials: List[List[Dict[str, Any]]] = []
            ood_trials: List[List[Dict[str, Any]]] = []
            for t_idx in range(n_trials):
                if noise_hz <= 0.0:
                    test_trials.append(test_raw)
                    ood_trials.append(ood_raw)
                else:
                    seed_te = self.seed + 9_100_000 + noise_idx * 100_000 + t_idx * 10_000
                    seed_oo = self.seed + 9_500_000 + noise_idx * 100_000 + t_idx * 10_000
                    test_trials.append(
                        noise_helper._inject_noise_into_scenarios(test_raw, noise_std=noise_hz, seed=seed_te)
                    )
                    ood_trials.append(
                        noise_helper._inject_noise_into_scenarios(ood_raw, noise_std=noise_hz, seed=seed_oo)
                        if ood_raw
                        else []
                    )

            for b_mode in baseline_modes:
                for delay_ms in self.delays_ms:
                    id_batches = [
                        extract_delayed_features_batch(
                            sc_t, delay_ms=delay_ms, t_obs=self.t_obs, baseline_mode=b_mode, f_nominal=self.f_nominal
                        )
                        for sc_t in test_trials
                    ]
                    ood_batches = (
                        [
                            extract_delayed_features_batch(
                                sc_o, delay_ms=delay_ms, t_obs=self.t_obs, baseline_mode=b_mode, f_nominal=self.f_nominal
                            )
                            for sc_o in ood_trials
                        ]
                        if ood_raw
                        else []
                    )

                    id_ref = id_batches[0]
                    ood_ref = ood_batches[0] if ood_batches else None

                    bundle_b = dict(model_bundle)
                    bundle_b["calibrated_ridge_platt_aug"] = (
                        "Calibrated Ridge (Platt, delay-augmented)",
                        aug_models[b_mode],
                    )
                    for m_key, (m_label, m_obj) in bundle_b.items():
                        id_trial_m: List[Dict[str, float]] = []
                        for b in id_batches:
                            if b["n_eligible"] == 0:
                                continue
                            y_hat = m_obj.predict_nadir(b["X"])
                            p_sec = m_obj.predict_proba(b["X"])[:, 1]
                            ys_t = (b["y_nadir"] >= self.threshold_hz).astype(int)
                            id_trial_m.append(
                                _eval_regression_and_classification(
                                    y_hat, p_sec, b["y_nadir"], ys_t, self.threshold_hz
                                )
                            )

                        id_mae, id_mae_std = _mean_std([m["mae"] for m in id_trial_m])
                        id_brier, id_brier_std = _mean_std([m["brier_score"] for m in id_trial_m])
                        id_f1, id_f1_std = _mean_std([m["f1"] for m in id_trial_m])
                        id_miss, _ = _mean_std([m["missed_insecure_count"] for m in id_trial_m])
                        id_fnr, _ = _mean_std([m["fnr_insecure"] for m in id_trial_m])

                        ood_trial_m: List[Dict[str, float]] = []
                        for b in ood_batches:
                            if b["n_eligible"] == 0:
                                continue
                            y_hat = m_obj.predict_nadir(b["X"])
                            p_sec = m_obj.predict_proba(b["X"])[:, 1]
                            ys_o = (b["y_nadir"] >= self.threshold_hz).astype(int)
                            ood_trial_m.append(
                                _eval_regression_and_classification(
                                    y_hat, p_sec, b["y_nadir"], ys_o, self.threshold_hz
                                )
                            )

                        ood_mae, ood_mae_std = _mean_std([m["mae"] for m in ood_trial_m])
                        ood_brier, ood_brier_std = _mean_std([m["brier_score"] for m in ood_trial_m])
                        ood_f1, ood_f1_std = _mean_std([m["f1"] for m in ood_trial_m])
                        ood_miss, _ = _mean_std([m["missed_insecure_count"] for m in ood_trial_m])
                        ood_fnr, _ = _mean_std([m["fnr_insecure"] for m in ood_trial_m])

                        rows.append({
                            "delay_ms": int(delay_ms),
                            "baseline_mode": b_mode,
                            "noise_std_mhz": round(noise_mhz, 2),
                            "n_trials": int(n_trials),
                            "model": m_label,
                            "model_key": m_key,
                            "id_n_eligible": int(id_ref["n_eligible"]),
                            "id_causal_exclusions": int(id_ref["n_excluded"]),
                            "id_lead_time_min_s": round(float(id_ref["lead_time_min_s"]), 4),
                            "id_lead_time_median_s": round(float(id_ref["lead_time_median_s"]), 4),
                            "id_lead_time_mean_s": round(float(id_ref["lead_time_mean_s"]), 4),
                            "id_mae_hz": round(id_mae, 4),
                            "id_mae_std_hz": round(id_mae_std, 4),
                            "id_brier": round(id_brier, 4),
                            "id_brier_std": round(id_brier_std, 4),
                            "id_f1": round(id_f1, 4),
                            "id_f1_std": round(id_f1_std, 4),
                            "id_missed_insecure_mean": round(id_miss, 4),
                            "id_fnr_insecure": round(id_fnr, 4),
                            "ood_n_eligible": int(ood_ref["n_eligible"]) if ood_ref is not None else 0,
                            "ood_causal_exclusions": int(ood_ref["n_excluded"]) if ood_ref is not None else 0,
                            "ood_lead_time_min_s": round(float(ood_ref["lead_time_min_s"]), 4) if ood_ref is not None else 0.0,
                            "ood_lead_time_median_s": round(float(ood_ref["lead_time_median_s"]), 4) if ood_ref is not None else 0.0,
                            "ood_lead_time_mean_s": round(float(ood_ref["lead_time_mean_s"]), 4) if ood_ref is not None else 0.0,
                            "ood_mae_hz": round(ood_mae, 4),
                            "ood_mae_std_hz": round(ood_mae_std, 4),
                            "ood_brier": round(ood_brier, 4),
                            "ood_brier_std": round(ood_brier_std, 4),
                            "ood_f1": round(ood_f1, 4),
                            "ood_f1_std": round(ood_f1_std, 4),
                            "ood_missed_insecure_mean": round(ood_miss, 4),
                            "ood_fnr_insecure": round(ood_fnr, 4),
                        })

        return {
            "df": pd.DataFrame(rows),
            "rows": rows,
            "partition_protocol": protocol,
            "delays_ms": list(self.delays_ms),
        }
