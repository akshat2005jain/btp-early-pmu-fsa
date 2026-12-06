"""Validation-selected probability decision thresholds & cost-sensitive Bayes framing (Task 5.3).

Strictly forbids test-set or OOD-set threshold tuning:
1. Generates 5-fold strictly out-of-fold (OOF) calibrated probabilities on ``train+val`` (N=218).
2. Sweeps ``tau in [0.10, 0.99]`` on OOF ``train+val`` to produce ``threshold_sweep_safety.{csv,md}``.
3. Selects thresholds strictly on OOF ``train+val`` via:
   - Cost-sensitive Bayes framing for ``C_FN / C_FP in {1, 5, 10, 20}``: theoretical Bayes
     ``tau_bayes = C_FN / (C_FN + C_FP)`` and empirical OOF cost-minimizing ``tau_val_cost``.
   - Safety-target rule: smallest ``tau_val_safe`` achieving 0 missed insecure emergencies on OOF
     validation, paired with the exact one-sided 95% Clopper-Pearson upper bound on FNR.
4. Locks every selected threshold and evaluates ONCE on held-out ``ID Test`` and ``OOD-All``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.model_selection import KFold, StratifiedKFold

from pmu_fsa.models.calibrated_gb import CalibratedGBDTClassifier, CalibratedRidgeClassifier
from pmu_fsa.models.classifiers import compute_binary_security_metrics

DEFAULT_COST_RATIOS: Tuple[float, ...] = (1.0, 5.0, 10.0, 20.0)
DEFAULT_SWEEP_DISPLAY_TAUS: Tuple[float, ...] = (
    0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99,
)


def clopper_pearson_upper_bound(
    k_events: int,
    n_trials: int,
    alpha: float = 0.05,
    one_sided: bool = True,
) -> float:
    """Exact Clopper-Pearson upper confidence bound for a binomial proportion k / n.

    For k=0 missed emergencies out of n insecure cases at 95% one-sided confidence (alpha=0.05),
    returns ``1 - alpha**(1/n) = Beta^{-1}(1 - alpha; 1, n)``.
    """
    n = int(n_trials)
    k = int(k_events)
    if n <= 0:
        return 1.0
    if k < 0 or k > n:
        raise ValueError(f"k_events={k} must lie in [0, {n}]")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if k >= n:
        return 1.0
    q = 1.0 - float(alpha) if one_sided else 1.0 - 0.5 * float(alpha)
    if k == 0:
        return float(1.0 - (1.0 - q) ** (1.0 / n))
    return float(beta_dist.ppf(q, k + 1, n - k))


def bayes_optimal_threshold(cost_ratio_fn_to_fp: float) -> float:
    """Theoretical Bayes threshold tau* = C_FN / (C_FN + C_FP) for predicting Secure (y=1).

    In binary security encoding (1=Secure, 0=Insecure):
    - Predicting Secure (y_hat=1) incurs expected cost (1 - p) * C_FN (missed insecure emergency).
    - Predicting Insecure (y_hat=0) incurs expected cost p * C_FP (false alarm).
    Hence predicting Secure is Bayes-optimal iff p >= C_FN / (C_FN + C_FP).
    """
    r = float(cost_ratio_fn_to_fp)
    if r <= 0.0 or not math.isfinite(r):
        raise ValueError(f"Cost ratio C_FN/C_FP must be positive finite, got {r}")
    return float(r / (r + 1.0))


def _evaluate_at_threshold(
    y_true: np.ndarray,
    p_sec: np.ndarray,
    tau: float,
    cost_ratio: float = 1.0,
    alpha_ci: float = 0.05,
) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(p_sec, dtype=float).ravel()
    y_pred = (p >= float(tau)).astype(int)
    m = compute_binary_security_metrics(y_t, y_pred, p_secure=p)

    n_total = int(len(y_t))
    n_insec = int(np.sum(y_t == 0))
    missed = int(m["missed_insecure_count"])
    false_alarms = int(m["false_alarm_count"])
    fnr = float(m["fnr_insecure"])
    fpr = float(m["fpr_secure"])
    cp95 = clopper_pearson_upper_bound(missed, n_insec, alpha=alpha_ci, one_sided=True)
    expected_cost = (
        float(cost_ratio * missed + 1.0 * false_alarms) / float(max(1, n_total))
    )

    return {
        "n_samples": n_total,
        "n_insecure": n_insec,
        "tp": int(m["tp"]),
        "tn": int(m["tn"]),
        "fp": int(m["fp"]),
        "fn": int(m["fn"]),
        "missed_insecure": missed,
        "false_alarms": false_alarms,
        "fnr_insecure": round(fnr, 6),
        "fnr_cp95_upper": round(cp95, 6),
        "sensitivity_insecure": round(1.0 - fnr, 6),
        "fpr_secure": round(fpr, 6),
        "precision": round(float(m["precision"]), 6),
        "recall": round(float(m["recall"]), 6),
        "f1": round(float(m["f1"]), 6),
        "accuracy": round(float(m["accuracy"]), 6),
        "pr_auc": round(float(m["pr_auc"]), 6),
        "roc_auc": round(float(m["roc_auc"]), 6),
        "expected_cost": round(expected_cost, 6),
    }


def select_validation_thresholds(
    y_oof: np.ndarray,
    p_oof: np.ndarray,
    cost_ratios: Sequence[float] = DEFAULT_COST_RATIOS,
    tau_grid: Optional[Sequence[float]] = None,
    alpha_ci: float = 0.05,
) -> Dict[str, Any]:
    """Select Bayes, empirical cost-minimizing, and zero-missed safety thresholds strictly on OOF data."""
    y_t = np.asarray(y_oof, dtype=int).ravel()
    p = np.asarray(p_oof, dtype=float).ravel()
    if len(y_t) == 0 or len(y_t) != len(p):
        raise ValueError("y_oof and p_oof must be non-empty and have identical lengths")

    if tau_grid is None:
        grid = np.round(np.linspace(0.10, 0.99, 90), 4)
    else:
        grid = np.asarray(sorted(list(dict.fromkeys([float(t) for t in tau_grid]))), dtype=float)

    # Precompute OOF metrics along the fine tau grid
    grid_evals = [_evaluate_at_threshold(y_t, p, float(t), cost_ratio=1.0, alpha_ci=alpha_ci) for t in grid]

    # 1. Cost-sensitive selections
    cost_selections: List[Dict[str, Any]] = []
    for r in cost_ratios:
        r_f = float(r)
        tau_b = bayes_optimal_threshold(r_f)
        n_tot = max(1, len(y_t))
        costs = [
            (r_f * ev["missed_insecure"] + 1.0 * ev["false_alarms"]) / float(n_tot)
            for ev in grid_evals
        ]
        min_cost = min(costs)
        # Tie-break min-cost plateau deterministically by proximity to theoretical Bayes threshold
        best_idx = min(
            (i for i, c in enumerate(costs) if c <= min_cost + 1e-12),
            key=lambda i: (abs(float(grid[i]) - tau_b), float(grid[i])),
        )
        tau_emp = float(grid[best_idx])
        cost_selections.append({
            "cost_ratio": r_f,
            "tau_bayes": round(tau_b, 4),
            "tau_val_cost": round(tau_emp, 4),
            "oof_min_expected_cost": round(float(min_cost), 6),
        })

    # 2. Safety-target selection: smallest tau in [0.10, 0.99] achieving 0 missed insecure on OOF
    zero_missed_indices = [i for i, ev in enumerate(grid_evals) if ev["missed_insecure"] == 0]
    if zero_missed_indices:
        safe_idx = zero_missed_indices[0]
        zero_achieved = True
    else:
        min_missed = min(ev["missed_insecure"] for ev in grid_evals)
        safe_idx = next(i for i, ev in enumerate(grid_evals) if ev["missed_insecure"] == min_missed)
        zero_achieved = False

    tau_safe = float(grid[safe_idx])
    safe_oof = grid_evals[safe_idx]

    return {
        "cost_selections": cost_selections,
        "tau_val_safe": round(tau_safe, 4),
        "zero_missed_oof_achieved": bool(zero_achieved),
        "oof_safe_missed_insecure": int(safe_oof["missed_insecure"]),
        "oof_safe_false_alarms": int(safe_oof["false_alarms"]),
        "oof_safe_fnr_cp95_upper": float(safe_oof["fnr_cp95_upper"]),
        "oof_n": int(len(y_t)),
        "oof_n_insecure": int(np.sum(y_t == 0)),
    }


def _compute_outer_oof_probabilities(
    model_factory: Any,
    X_pool: np.ndarray,
    y_nadir_pool: np.ndarray,
    y_sec_pool: np.ndarray,
    cv_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Compute strictly out-of-fold calibrated probabilities across train+val (N=218)."""
    n = len(X_pool)
    k = min(max(2, int(cv_folds)), n)
    unique_c, counts_c = np.unique(y_sec_pool, return_counts=True)
    if len(unique_c) >= 2 and int(np.min(counts_c)) >= k:
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        splits = list(splitter.split(X_pool, y_sec_pool))
    else:
        splitter = KFold(n_splits=k, shuffle=True, random_state=seed)
        splits = list(splitter.split(X_pool))

    p_oof = np.zeros(n, dtype=np.float64)
    for tr_idx, va_idx in splits:
        clf = model_factory()
        clf.fit(X_pool[tr_idx], y_nadir_pool[tr_idx], y_sec_pool[tr_idx])
        probs = clf.predict_proba(X_pool[va_idx])
        p_oof[va_idx] = np.asarray(probs[:, 1], dtype=np.float64).ravel()
    return p_oof


class ValidationThresholdSelector:
    """Zero-leakage OOF validation threshold selector and single-shot test/OOD evaluator."""

    def __init__(
        self,
        threshold_hz: float = 49.50,
        cost_ratios: Sequence[float] = DEFAULT_COST_RATIOS,
        sweep_taus: Sequence[float] = DEFAULT_SWEEP_DISPLAY_TAUS,
        cv_folds: int = 5,
        alpha_ci: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.threshold_hz = float(threshold_hz)
        self.cost_ratios = tuple(float(r) for r in cost_ratios)
        self.sweep_taus = tuple(float(t) for t in sweep_taus)
        self.cv_folds = int(cv_folds)
        self.alpha_ci = float(alpha_ci)
        self.seed = int(seed)

    def _build_model_specs(
        self,
        ridge_alpha: float = 0.1,
        gbdt_params: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, str, Any]]:
        gp = dict(gbdt_params or {})
        n_est = int(gp.get("n_estimators", 100))
        lr = float(gp.get("learning_rate", 0.08))
        depth = int(gp.get("max_depth", 4))

        return [
            (
                "calibrated_ridge_platt",
                "Calibrated Ridge (Platt)",
                lambda: CalibratedRidgeClassifier(
                    method="platt",
                    threshold=self.threshold_hz,
                    alpha=float(ridge_alpha),
                    random_state=self.seed,
                    cv_folds=self.cv_folds,
                    fit_full_after_cal=False,
                ),
            ),
            (
                "calibrated_ridge_iso",
                "Calibrated Ridge (Isotonic)",
                lambda: CalibratedRidgeClassifier(
                    method="isotonic",
                    threshold=self.threshold_hz,
                    alpha=float(ridge_alpha),
                    random_state=self.seed,
                    cv_folds=self.cv_folds,
                    fit_full_after_cal=False,
                ),
            ),
            (
                "calibrated_gb_platt",
                "Calibrated GBDT (Platt)",
                lambda: CalibratedGBDTClassifier(
                    method="platt",
                    threshold=self.threshold_hz,
                    n_estimators=n_est,
                    learning_rate=lr,
                    max_depth=depth,
                    random_state=self.seed,
                    cv_folds=self.cv_folds,
                    fit_full_after_cal=False,
                ),
            ),
            (
                "calibrated_gb_iso",
                "Calibrated GBDT (Isotonic)",
                lambda: CalibratedGBDTClassifier(
                    method="isotonic",
                    threshold=self.threshold_hz,
                    n_estimators=n_est,
                    learning_rate=lr,
                    max_depth=depth,
                    random_state=self.seed,
                    cv_folds=self.cv_folds,
                    fit_full_after_cal=False,
                ),
            ),
        ]

    def run(
        self,
        X_train: np.ndarray,
        y_train_nadir: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val_nadir: Optional[np.ndarray],
        X_test: np.ndarray,
        y_test_nadir: np.ndarray,
        X_ood: Optional[np.ndarray] = None,
        y_ood_nadir: Optional[np.ndarray] = None,
        fitted_models: Optional[Dict[str, Any]] = None,
        ridge_alpha: float = 0.1,
        gbdt_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run OOF train+val sweep, select locked thresholds, and evaluate ONCE on ID Test & OOD-All."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train_nadir, dtype=np.float64).ravel()
        if X_val is not None and y_val_nadir is not None and len(X_val) > 0:
            X_va = np.asarray(X_val, dtype=np.float64)
            y_va = np.asarray(y_val_nadir, dtype=np.float64).ravel()
            X_pool = np.vstack([X_tr, X_va])
            y_pool = np.concatenate([y_tr, y_va])
            has_val = True
        else:
            X_va, y_va = None, None
            X_pool = X_tr.copy()
            y_pool = y_tr.copy()
            has_val = False

        ys_pool = (y_pool >= self.threshold_hz).astype(int)
        X_te = np.asarray(X_test, dtype=np.float64)
        y_te = np.asarray(y_test_nadir, dtype=np.float64).ravel()
        ys_te = (y_te >= self.threshold_hz).astype(int)

        has_ood = X_ood is not None and y_ood_nadir is not None and len(X_ood) > 0
        if has_ood:
            X_oo = np.asarray(X_ood, dtype=np.float64)
            y_oo = np.asarray(y_ood_nadir, dtype=np.float64).ravel()
            ys_oo = (y_oo >= self.threshold_hz).astype(int)
        else:
            X_oo = np.empty((0, X_pool.shape[1]), dtype=np.float64)
            y_oo = np.empty(0, dtype=np.float64)
            ys_oo = np.empty(0, dtype=int)

        specs = self._build_model_specs(ridge_alpha=ridge_alpha, gbdt_params=gbdt_params)
        sweep_rows: List[Dict[str, Any]] = []
        selection_rows: List[Dict[str, Any]] = []
        oof_probabilities: Dict[str, np.ndarray] = {}

        for m_key, m_label, factory in specs:
            # 1. Strictly out-of-fold probabilities on train+val (ZERO test/OOD access)
            p_oof = _compute_outer_oof_probabilities(
                factory, X_pool, y_pool, ys_pool, cv_folds=self.cv_folds, seed=self.seed
            )
            oof_probabilities[m_key] = p_oof

            # 2. OOF validation sweep across display taus in [0.10, 0.99]
            for tau in self.sweep_taus:
                ev = _evaluate_at_threshold(ys_pool, p_oof, tau, cost_ratio=1.0, alpha_ci=self.alpha_ci)
                sweep_rows.append({
                    "model": m_label,
                    "model_key": m_key,
                    "split": f"oof_train_val_N{len(ys_pool)}",
                    "proba_threshold": round(float(tau), 4),
                    "n_samples": ev["n_samples"],
                    "n_insecure": ev["n_insecure"],
                    "tp": ev["tp"],
                    "tn": ev["tn"],
                    "fp": ev["fp"],
                    "fn": ev["fn"],
                    "missed_insecure_count": ev["missed_insecure"],
                    "false_alarm_count": ev["false_alarms"],
                    "fnr_insecure": ev["fnr_insecure"],
                    "fnr_cp95_upper": ev["fnr_cp95_upper"],
                    "sensitivity_insecure": ev["sensitivity_insecure"],
                    "fpr_secure": ev["fpr_secure"],
                    "precision": ev["precision"],
                    "recall": ev["recall"],
                    "f1": ev["f1"],
                    "accuracy": ev["accuracy"],
                    "pr_auc": ev["pr_auc"],
                    "roc_auc": ev["roc_auc"],
                })

            # 3. Select validation thresholds strictly from (ys_pool, p_oof)
            sel = select_validation_thresholds(
                ys_pool, p_oof, cost_ratios=self.cost_ratios, alpha_ci=self.alpha_ci
            )

            # 4. Obtain full train+val fitted model for single-shot held-out evaluation
            model_obj = (fitted_models or {}).get(m_key)
            if model_obj is None:
                model_obj = factory()
                model_obj.fit_full_after_cal = has_val
                if has_val:
                    model_obj.fit(X_tr, y_tr, (y_tr >= self.threshold_hz).astype(int), X_cal=X_va, y_cal=y_va)
                else:
                    model_obj.fit(X_pool, y_pool, ys_pool)

            p_te = np.asarray(model_obj.predict_proba(X_te)[:, 1], dtype=np.float64).ravel()
            p_oo = (
                np.asarray(model_obj.predict_proba(X_oo)[:, 1], dtype=np.float64).ravel()
                if has_ood
                else np.empty(0, dtype=np.float64)
            )

            # Build list of locked criteria -> evaluate ONCE on ID Test and OOD-All
            criteria_to_eval: List[Tuple[str, float, float, str]] = []
            for cs in sel["cost_selections"]:
                r_int = int(round(cs["cost_ratio"]))
                criteria_to_eval.append((
                    f"Bayes_Ratio_{r_int}",
                    cs["cost_ratio"],
                    cs["tau_bayes"],
                    "theoretical_bayes",
                ))
                criteria_to_eval.append((
                    f"Val_Cost_Ratio_{r_int}",
                    cs["cost_ratio"],
                    cs["tau_val_cost"],
                    f"oof_train_val_N{len(ys_pool)}",
                ))
            criteria_to_eval.append((
                "Val_Zero_Missed_Safe",
                10.0,
                sel["tau_val_safe"],
                f"oof_train_val_N{len(ys_pool)}",
            ))

            for crit_name, ratio_val, tau_locked, source_lbl in criteria_to_eval:
                ev_oof = _evaluate_at_threshold(ys_pool, p_oof, tau_locked, cost_ratio=ratio_val, alpha_ci=self.alpha_ci)
                ev_te = _evaluate_at_threshold(ys_te, p_te, tau_locked, cost_ratio=ratio_val, alpha_ci=self.alpha_ci)
                if has_ood:
                    ev_oo = _evaluate_at_threshold(ys_oo, p_oo, tau_locked, cost_ratio=ratio_val, alpha_ci=self.alpha_ci)
                else:
                    ev_oo = {
                        "n_samples": 0,
                        "missed_insecure": 0,
                        "false_alarms": 0,
                        "fnr_insecure": 0.0,
                        "fnr_cp95_upper": 1.0,
                        "fpr_secure": 0.0,
                        "f1": 0.0,
                        "expected_cost": 0.0,
                    }

                selection_rows.append({
                    "model": m_label,
                    "model_key": m_key,
                    "criterion": crit_name,
                    "cost_ratio": round(float(ratio_val), 2),
                    "tau_selected": round(float(tau_locked), 4),
                    "selection_source": source_lbl,
                    "oof_n": ev_oof["n_samples"],
                    "oof_n_insecure": ev_oof["n_insecure"],
                    "oof_missed_insecure": ev_oof["missed_insecure"],
                    "oof_false_alarms": ev_oof["false_alarms"],
                    "oof_fnr_insecure": ev_oof["fnr_insecure"],
                    "oof_fnr_cp95_upper": ev_oof["fnr_cp95_upper"],
                    "oof_fpr_secure": ev_oof["fpr_secure"],
                    "oof_f1": ev_oof["f1"],
                    "oof_expected_cost": ev_oof["expected_cost"],
                    "id_test_n": ev_te["n_samples"],
                    "id_test_missed_insecure": ev_te["missed_insecure"],
                    "id_test_false_alarms": ev_te["false_alarms"],
                    "id_test_fnr_insecure": ev_te["fnr_insecure"],
                    "id_test_fnr_cp95_upper": ev_te["fnr_cp95_upper"],
                    "id_test_fpr_secure": ev_te["fpr_secure"],
                    "id_test_f1": ev_te["f1"],
                    "id_test_expected_cost": ev_te["expected_cost"],
                    "ood_all_n": ev_oo["n_samples"],
                    "ood_all_missed_insecure": ev_oo["missed_insecure"],
                    "ood_all_false_alarms": ev_oo["false_alarms"],
                    "ood_all_fnr_insecure": ev_oo["fnr_insecure"],
                    "ood_all_fnr_cp95_upper": ev_oo["fnr_cp95_upper"],
                    "ood_all_fpr_secure": ev_oo["fpr_secure"],
                    "ood_all_f1": ev_oo["f1"],
                    "ood_all_expected_cost": ev_oo["expected_cost"],
                })

        return {
            "oof_sweep_df": pd.DataFrame(sweep_rows),
            "selection_df": pd.DataFrame(selection_rows),
            "oof_probabilities": oof_probabilities,
            "n_oof": int(len(ys_pool)),
            "n_oof_insecure": int(np.sum(ys_pool == 0)),
            "n_id_test": int(len(ys_te)),
            "n_ood_all": int(len(ys_oo)),
        }
