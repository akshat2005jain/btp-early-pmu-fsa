"""Strict zero-group-leakage Grouped Cross-Validation (LOGO, LOLO, LORO) & Reliability Bins (Tasks 5.5, 7.2).

Evaluates all core regressors and security classifiers across all 270 ID scenarios under three
physically structured hold-out schemes:
- **LOGO (10-fold Leave-One-Generator-Out)**: hold out each generator bus 30..39 (27 scenarios each).
- **LOLO (3-fold Leave-One-Loss-Fraction-Out)**: hold out each outage fraction {0.4, 0.7, 1.0} (90 each).
- **LORO (3-fold Leave-One-RES-Out)**: hold out each RES penetration {10%, 20%, 30%} (90 each).

Ridge regularization ``alpha`` is tuned strictly inside each fold's training set via nested inner
grouped CV (zero outer test-fold leakage).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.model_selection import GroupKFold, KFold

from pmu_fsa.models.calibrated_gb import CalibratedGBDTClassifier, CalibratedRidgeClassifier
from pmu_fsa.models.calibration_metrics import (
    brier_score as calc_brier_score,
    expected_calibration_error,
    reliability_diagram,
)
from pmu_fsa.models.classifiers import (
    HistGradientBoostingSecurityClassifier,
    LogisticSecurityClassifier,
    RandomForestSecurityClassifier,
    compute_binary_security_metrics,
)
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

NESTED_RIDGE_ALPHA_GRID: Tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)

NESTED_MODEL_GRIDS: Dict[str, List[Dict[str, Any]]] = {
    "analytical": [{"alpha": 1e-4}, {"alpha": 1e-2}, {"alpha": 1.0}],
    "gbdt": [
        {"n_estimators": 100, "learning_rate": 0.08, "max_depth": 4, "min_samples_leaf": 1},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 1},
        {"n_estimators": 200, "learning_rate": 0.08, "max_depth": 4, "min_samples_leaf": 1},
    ],
    "lgbm": [
        {"n_estimators": 100, "learning_rate": 0.08, "num_leaves": 15, "max_depth": 5, "min_child_samples": 5},
        {"n_estimators": 200, "learning_rate": 0.08, "num_leaves": 15, "max_depth": 4, "min_child_samples": 5},
        {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31, "max_depth": 5, "min_child_samples": 5},
    ],
    "rf": [
        {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 1},
        {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 2},
    ],
    "mlp": [
        {"hidden_layer_sizes": (64, 32), "alpha": 1e-3, "max_iter": 2000},
        {"hidden_layer_sizes": (64, 32), "alpha": 1e-2, "max_iter": 2000},
        {"hidden_layer_sizes": (64, 64), "alpha": 1e-2, "max_iter": 2000},
    ],
    "dt": [
        {"max_depth": 5, "min_samples_leaf": 1},
        {"max_depth": 8, "min_samples_leaf": 1},
        {"max_depth": None, "min_samples_leaf": 2},
    ],
    "svr": [
        {"C": 10.0, "epsilon": 0.005},
        {"C": 50.0, "epsilon": 0.001},
        {"C": 100.0, "epsilon": 0.001},
    ],
    "logistic_clf": [
        {"C": 0.1, "class_weight": None},
        {"C": 1.0, "class_weight": None},
        {"C": 10.0, "class_weight": None},
        {"C": 100.0, "class_weight": None},
    ],
    "rf_clf": [
        {"n_estimators": 100, "max_depth": 8, "min_samples_leaf": 1},
        {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 1},
    ],
    "lgbm_clf": [
        {"n_estimators": 100, "learning_rate": 0.08, "num_leaves": 15, "max_depth": 4, "min_child_samples": 5},
        {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15, "max_depth": 4, "min_child_samples": 5},
    ],
}


def _fold_mean_t_ci95(values: Sequence[float], lower_clip: Optional[float] = 0.0) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    k = int(arr.size)
    if k == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "ci95_halfwidth": 0.0}
    mean_v = float(np.mean(arr))
    if k == 1:
        return {
            "mean": mean_v,
            "std": 0.0,
            "ci95_low": mean_v,
            "ci95_high": mean_v,
            "ci95_halfwidth": 0.0,
        }
    std_v = float(np.std(arr, ddof=1))
    t_crit = float(student_t.ppf(0.975, df=k - 1))
    half = t_crit * std_v / math.sqrt(k)
    lo = mean_v - half
    if lower_clip is not None:
        lo = max(lower_clip, lo)
    hi = mean_v + half
    return {
        "mean": mean_v,
        "std": std_v,
        "ci95_low": lo,
        "ci95_high": hi,
        "ci95_halfwidth": half,
    }


def nested_tune_ridge_alpha(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_groups: np.ndarray,
    alpha_grid: Sequence[float] = NESTED_RIDGE_ALPHA_GRID,
    seed: int = 42,
) -> float:
    """Tune Ridge alpha strictly inside a fold's training set via nested inner grouped split.

    Never touches the outer held-out fold. Uses inner Leave-One-Group-Out over the remaining
    training groups whenever >= 2 non-trivial groups exist; otherwise falls back to 3-fold KFold.
    """
    unique_g = list(dict.fromkeys(train_groups.tolist()))
    inner_splits: List[Tuple[np.ndarray, np.ndarray]] = []

    if len(unique_g) >= 2:
        for g in unique_g:
            va_mask = train_groups == g
            tr_mask = ~va_mask
            if int(np.sum(tr_mask)) >= 3 and int(np.sum(va_mask)) >= 1:
                inner_splits.append((np.flatnonzero(tr_mask), np.flatnonzero(va_mask)))

    if not inner_splits:
        k_in = min(3, max(2, len(X_train)))
        if len(X_train) < 3:
            return float(alpha_grid[len(alpha_grid) // 2])
        kf = KFold(n_splits=k_in, shuffle=True, random_state=seed)
        inner_splits = list(kf.split(X_train))

    best_alpha = float(alpha_grid[0])
    best_mae = float("inf")
    for alpha in alpha_grid:
        errs: List[np.ndarray] = []
        for itr, iva in inner_splits:
            reg = LinearNadirRegressor(alpha=float(alpha), scale_features=True)
            reg.fit(X_train[itr], y_train[itr])
            pred = reg.predict(X_train[iva])
            errs.append(np.abs(pred - y_train[iva]))
        mae = float(np.mean(np.concatenate(errs)))
        if mae < best_mae - 1e-12:
            best_mae = mae
            best_alpha = float(alpha)
    return best_alpha


def _format_fold_id(scheme: str, group_val: Any) -> str:
    if scheme == "LOGO":
        return f"gen_{int(round(float(group_val)))}"
    if scheme == "LOLO":
        return f"loss_{float(group_val):.2f}"
    if scheme == "LORO":
        return f"res_{int(round(float(group_val) * 100.0))}pct"
    return str(group_val)


def _extract_group_vector(meta_df: pd.DataFrame, scheme: str) -> np.ndarray:
    if scheme == "LOGO":
        return meta_df["disturbed_gen"].astype(int).to_numpy()
    if scheme == "LOLO":
        return np.round(meta_df["loss_fraction"].astype(float).to_numpy(), 2)
    if scheme == "LORO":
        col = "renewable_penetration" if "renewable_penetration" in meta_df.columns else "p_ren_requested"
        return np.round(meta_df[col].astype(float).to_numpy(), 2)
    raise ValueError(f"Unsupported grouped CV scheme: '{scheme}' (expected LOGO, LOLO, or LORO)")


def build_reliability_bins_table(
    y_true: np.ndarray,
    model_probs: Dict[str, Tuple[str, np.ndarray]],
    split_label: str,
    n_bins: int = 10,
    threshold_hz: float = 49.50,
) -> pd.DataFrame:
    """Build reliability curve bin table with explicit per-bin sample counts (Task 7.2)."""
    y_arr = np.asarray(y_true, dtype=float).ravel()
    y_bin = (y_arr >= threshold_hz).astype(int) if np.any(y_arr > 1.5) else (y_arr >= 0.5).astype(int)
    n_total = max(1, len(y_bin))

    rows: List[Dict[str, Any]] = []
    for m_key, (m_label, p_raw) in model_probs.items():
        p_arr = np.asarray(p_raw, dtype=float).ravel()
        diag = reliability_diagram(y_bin, p_arr, n_bins=n_bins, threshold=threshold_hz)
        edges = diag["bin_edges"]
        accs = diag["bin_accuracies"]
        confs = diag["bin_confidences"]
        counts = diag["bin_counts"]
        for b_idx in range(n_bins):
            cnt = int(counts[b_idx])
            acc = float(accs[b_idx])
            conf = float(confs[b_idx])
            gap = abs(acc - conf) if cnt > 0 else 0.0
            rows.append({
                "split": split_label,
                "model": m_label,
                "model_key": m_key,
                "bin_index": int(b_idx + 1),
                "bin_low": round(float(edges[b_idx]), 4),
                "bin_high": round(float(edges[b_idx + 1]), 4),
                "bin_count": cnt,
                "bin_fraction": round(cnt / float(n_total), 4),
                "mean_predicted_prob": round(conf, 4),
                "empirical_secure_rate": round(acc, 4),
                "abs_calibration_gap": round(gap, 4),
                "is_empty": bool(cnt == 0),
            })
    return pd.DataFrame(rows)


class GroupedCVEvaluator:
    """Zero-group-leakage LOGO, LOLO, and LORO cross-validation across all core models."""

    def __init__(
        self,
        threshold_hz: float = 49.50,
        schemes: Sequence[str] = ("LOGO", "LOLO", "LORO"),
        seed: int = 42,
        ridge_alpha_grid: Sequence[float] = NESTED_RIDGE_ALPHA_GRID,
        tuned_hyperparams: Optional[Dict[str, Dict[str, Any]]] = None,
        nested_tune_models: bool = False,
    ) -> None:
        self.threshold_hz = float(threshold_hz)
        self.schemes = tuple(str(s).upper() for s in schemes)
        self.seed = int(seed)
        self.ridge_alpha_grid = tuple(float(a) for a in ridge_alpha_grid)
        self.tuned_hyperparams = dict(tuned_hyperparams or {})
        self.nested_tune_models = bool(nested_tune_models)

    @staticmethod
    def _build_inner_group_splits(
        n_train: int,
        train_groups: np.ndarray,
        seed: int,
        max_splits: int = 3,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Build zero-group-leakage inner CV splits strictly inside an outer fold's training pool."""
        unique_g = list(dict.fromkeys(train_groups.tolist()))
        if len(unique_g) >= 2:
            n_splits = min(max_splits, len(unique_g))
            gkf = GroupKFold(n_splits=n_splits)
            splits = [
                (tr, va)
                for tr, va in gkf.split(np.zeros((n_train, 1)), groups=train_groups)
                if len(tr) >= 3 and len(va) >= 1
            ]
            if splits:
                return splits
        if n_train < 3:
            return []
        k_in = min(max_splits, max(2, n_train))
        kf = KFold(n_splits=k_in, shuffle=True, random_state=seed)
        return list(kf.split(np.zeros((n_train, 1))))

    def _build_single_regressor(self, key: str, hp: Dict[str, Any], fold_seed: int) -> Any:
        if key == "physics_sfr":
            return PhysicsSFRNadirRegressor()
        if key == "linear":
            return LinearNadirRegressor(alpha=float(hp.get("alpha", 1e-2)), scale_features=True)
        if key == "analytical":
            return AnalyticalSwingNadirRegressor(alpha=float(hp.get("alpha", 1e-2)))
        if key == "gbdt":
            return GradientBoostingNadirRegressor(
                n_estimators=int(hp.get("n_estimators", 100)),
                learning_rate=float(hp.get("learning_rate", 0.08)),
                max_depth=int(hp.get("max_depth", 4)),
                min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
                random_state=fold_seed,
            )
        if key == "lgbm":
            return HistGradientBoostingNadirRegressor(
                n_estimators=int(hp.get("n_estimators", hp.get("max_iter", 150))),
                learning_rate=float(hp.get("learning_rate", 0.08)),
                num_leaves=int(hp.get("num_leaves", 15)),
                max_depth=hp.get("max_depth", 5),
                min_child_samples=int(hp.get("min_child_samples", 5)),
                random_state=fold_seed,
            )
        if key == "rf":
            return RandomForestNadirRegressor(
                n_estimators=int(hp.get("n_estimators", 100)),
                max_depth=hp.get("max_depth", 10),
                min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
                random_state=fold_seed,
            )
        if key == "mlp":
            return MLPNadirRegressor(
                hidden_layer_sizes=tuple(hp.get("hidden_layer_sizes", (64, 32))),
                alpha=float(hp.get("alpha", 1e-2)),
                solver="lbfgs",
                max_iter=int(hp.get("max_iter", 2000)),
                random_state=fold_seed,
            )
        if key == "dt":
            return DecisionTreeNadirRegressor(
                max_depth=hp.get("max_depth", 6),
                min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
                random_state=fold_seed,
            )
        if key == "svr":
            return SVRNadirRegressor(
                kernel="rbf",
                C=float(hp.get("C", 10.0)),
                epsilon=float(hp.get("epsilon", 0.005)),
            )
        raise ValueError(f"Unknown regressor key: {key!r}")

    def _build_single_classifier(self, key: str, hp: Dict[str, Any], fold_seed: int) -> Any:
        if key == "logistic_clf":
            return LogisticSecurityClassifier(
                C=float(hp.get("C", 1.0)),
                class_weight=hp.get("class_weight", None),
                threshold=self.threshold_hz,
                random_state=fold_seed,
            )
        if key == "rf_clf":
            return RandomForestSecurityClassifier(
                n_estimators=int(hp.get("n_estimators", 100)),
                max_depth=hp.get("max_depth", 8),
                min_samples_leaf=int(hp.get("min_samples_leaf", 1)),
                threshold=self.threshold_hz,
                random_state=fold_seed,
            )
        if key == "lgbm_clf":
            return HistGradientBoostingSecurityClassifier(
                n_estimators=int(hp.get("n_estimators", hp.get("max_iter", 100))),
                learning_rate=float(hp.get("learning_rate", 0.08)),
                num_leaves=int(hp.get("num_leaves", 15)),
                max_depth=hp.get("max_depth", 4),
                min_child_samples=int(hp.get("min_child_samples", 5)),
                threshold=self.threshold_hz,
                random_state=fold_seed,
            )
        raise ValueError(f"Unknown classifier key: {key!r}")

    def _nested_tune_fold_hyperparams(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_sec_train: np.ndarray,
        train_groups: np.ndarray,
        fold_seed: int,
    ) -> Dict[str, Dict[str, Any]]:
        """Tune model hyperparameters strictly inside an outer fold's training groups."""
        if not self.nested_tune_models or self.tuned_hyperparams:
            return dict(self.tuned_hyperparams)

        inner_splits = self._build_inner_group_splits(len(X_train), train_groups, seed=fold_seed, max_splits=3)
        if not inner_splits:
            return {}

        selected: Dict[str, Dict[str, Any]] = {}
        for m_key in ("analytical", "gbdt", "lgbm", "rf", "mlp", "dt", "svr"):
            cands = NESTED_MODEL_GRIDS[m_key]
            best_hp = dict(cands[0])
            best_mae = float("inf")
            for cand in cands:
                errs: List[np.ndarray] = []
                for itr, iva in inner_splits:
                    est = self._build_single_regressor(m_key, cand, fold_seed)
                    est.fit(X_train[itr], y_train[itr])
                    pred = np.asarray(est.predict(X_train[iva]), dtype=np.float64).ravel()
                    errs.append(np.abs(pred - y_train[iva]))
                mae = float(np.mean(np.concatenate(errs)))
                if mae < best_mae - 1e-12:
                    best_mae = mae
                    best_hp = dict(cand)
            selected[m_key] = best_hp

        for c_key in ("logistic_clf", "rf_clf", "lgbm_clf"):
            cands = NESTED_MODEL_GRIDS[c_key]
            best_hp = dict(cands[0])
            best_brier = float("inf")
            for cand in cands:
                briers: List[float] = []
                for itr, iva in inner_splits:
                    est = self._build_single_classifier(c_key, cand, fold_seed)
                    est.fit(X_train[itr], y_sec_train[itr])
                    probs = est.predict_proba(X_train[iva])
                    p_sec = np.asarray(probs[:, 1] if probs.ndim > 1 else probs, dtype=np.float64).ravel()
                    briers.append(float(calc_brier_score(y_sec_train[iva], p_sec, threshold=self.threshold_hz)))
                mean_b = float(np.mean(briers))
                if mean_b < best_brier - 1e-12:
                    best_brier = mean_b
                    best_hp = dict(cand)
            selected[c_key] = best_hp

        return selected

    def _make_regressors(
        self,
        ridge_alpha: float,
        fold_seed: int,
        fold_hyperparams: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Tuple[str, str, Any]]:
        hp = fold_hyperparams if fold_hyperparams is not None else self.tuned_hyperparams
        gbdt_hp = hp.get("gbdt", {})
        hgb_hp = hp.get("lgbm", hp.get("hgb", {}))
        rf_hp = hp.get("rf", {})
        dt_hp = hp.get("dt", {})
        mlp_hp = hp.get("mlp", {})
        svr_hp = hp.get("svr", {})
        an_hp = hp.get("analytical", {})

        return [
            ("physics_sfr", "Physics SFR", self._build_single_regressor("physics_sfr", {}, fold_seed)),
            ("linear", "Ridge", self._build_single_regressor("linear", {"alpha": ridge_alpha}, fold_seed)),
            ("analytical", "Poly Swing Surrogate", self._build_single_regressor("analytical", an_hp, fold_seed)),
            ("gbdt", "Gradient Boosting (GBDT)", self._build_single_regressor("gbdt", gbdt_hp, fold_seed)),
            ("lgbm", "GBDT (HGB)", self._build_single_regressor("lgbm", hgb_hp, fold_seed)),
            ("rf", "Random Forest", self._build_single_regressor("rf", rf_hp, fold_seed)),
            ("mlp", "MLP", self._build_single_regressor("mlp", mlp_hp, fold_seed)),
            ("dt", "Decision Tree", self._build_single_regressor("dt", dt_hp, fold_seed)),
            ("svr", "SVR", self._build_single_regressor("svr", svr_hp, fold_seed)),
        ]

    def _make_classifiers(
        self,
        ridge_alpha: float,
        fold_seed: int,
        fold_hyperparams: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Tuple[str, str, Any, bool]]:
        """Return list of (key, display_name, estimator, needs_continuous_y_nadir)."""
        hp = fold_hyperparams if fold_hyperparams is not None else self.tuned_hyperparams
        gbdt_hp = hp.get("gbdt", {})
        rf_clf_hp = hp.get("rf_clf", {})
        hgb_clf_hp = hp.get("lgbm_clf", {})
        log_hp = hp.get("logistic_clf", {})

        return [
            (
                "calibrated_ridge_platt",
                "Calibrated Ridge (Platt)",
                CalibratedRidgeClassifier(
                    method="platt",
                    threshold=self.threshold_hz,
                    alpha=float(ridge_alpha),
                    random_state=fold_seed,
                    cv_folds=5,
                    fit_full_after_cal=False,
                ),
                True,
            ),
            (
                "calibrated_ridge_iso",
                "Calibrated Ridge (Isotonic)",
                CalibratedRidgeClassifier(
                    method="isotonic",
                    threshold=self.threshold_hz,
                    alpha=float(ridge_alpha),
                    random_state=fold_seed,
                    cv_folds=5,
                    fit_full_after_cal=False,
                ),
                True,
            ),
            (
                "calibrated_gb_platt",
                "Calibrated GBDT (Platt)",
                CalibratedGBDTClassifier(
                    method="platt",
                    threshold=self.threshold_hz,
                    n_estimators=int(gbdt_hp.get("n_estimators", 100)),
                    learning_rate=float(gbdt_hp.get("learning_rate", 0.08)),
                    max_depth=int(gbdt_hp.get("max_depth", 4)),
                    random_state=fold_seed,
                    cv_folds=5,
                    fit_full_after_cal=False,
                ),
                True,
            ),
            (
                "calibrated_gb_iso",
                "Calibrated GBDT (Isotonic)",
                CalibratedGBDTClassifier(
                    method="isotonic",
                    threshold=self.threshold_hz,
                    n_estimators=int(gbdt_hp.get("n_estimators", 100)),
                    learning_rate=float(gbdt_hp.get("learning_rate", 0.08)),
                    max_depth=int(gbdt_hp.get("max_depth", 4)),
                    random_state=fold_seed,
                    cv_folds=5,
                    fit_full_after_cal=False,
                ),
                True,
            ),
            (
                "logistic_clf",
                "Logistic Regression",
                self._build_single_classifier("logistic_clf", log_hp, fold_seed),
                False,
            ),
            (
                "rf_clf",
                "Random Forest Classifier",
                self._build_single_classifier("rf_clf", rf_clf_hp, fold_seed),
                False,
            ),
            (
                "lgbm_clf",
                "HistGradientBoosting (sklearn)",
                self._build_single_classifier("lgbm_clf", hgb_clf_hp, fold_seed),
                False,
            ),
        ]

    def run(
        self,
        X_id: Any,
        y_nadir_id: np.ndarray,
        meta_id: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Run LOGO, LOLO, and LORO grouped cross-validation on all ID scenarios."""
        if hasattr(X_id, "values"):
            X_arr = np.asarray(X_id.values, dtype=np.float64)
        else:
            X_arr = np.asarray(X_id, dtype=np.float64)
        y_nadir = np.asarray(y_nadir_id, dtype=np.float64).ravel()
        y_sec = (y_nadir >= self.threshold_hz).astype(int)
        meta = meta_id.reset_index(drop=True)

        if len(X_arr) != len(y_nadir) or len(X_arr) != len(meta):
            raise ValueError("X_id, y_nadir_id, and meta_id must have identical row counts")

        summary_rows: List[Dict[str, Any]] = []
        fold_rows: List[Dict[str, Any]] = []
        pooled_clf_probs: Dict[str, Dict[str, Tuple[str, np.ndarray]]] = {}
        nested_alphas: Dict[str, Dict[str, float]] = {}

        for scheme in self.schemes:
            groups = _extract_group_vector(meta, scheme)
            unique_groups = sorted(list(dict.fromkeys(groups.tolist())))
            if len(unique_groups) < 2:
                continue

            n = len(y_nadir)
            reg_keys_labels: Dict[str, str] = {}
            clf_keys_labels: Dict[str, str] = {}
            reg_oof: Dict[str, np.ndarray] = {}
            clf_oof: Dict[str, np.ndarray] = {}
            reg_fold_maes: Dict[str, List[Tuple[str, float]]] = {}
            clf_fold_briers: Dict[str, List[Tuple[str, float, int]]] = {}
            nested_alphas[scheme] = {}

            for f_idx, g_val in enumerate(unique_groups):
                te_mask = groups == g_val
                tr_mask = ~te_mask
                tr_idx = np.flatnonzero(tr_mask)
                te_idx = np.flatnonzero(te_mask)

                # Explicit zero-group-leakage assertion
                if not set(groups[tr_idx].tolist()).isdisjoint(set(groups[te_idx].tolist())):
                    raise RuntimeError(f"Group leakage detected in {scheme} fold {g_val}")

                fold_id = _format_fold_id(scheme, g_val)
                fold_seed = self.seed + f_idx

                # Nested inner Ridge alpha tuning strictly inside tr_idx
                best_alpha = nested_tune_ridge_alpha(
                    X_arr[tr_idx],
                    y_nadir[tr_idx],
                    groups[tr_idx],
                    alpha_grid=self.ridge_alpha_grid,
                    seed=fold_seed,
                )
                nested_alphas[scheme][fold_id] = best_alpha

                fold_hp = self._nested_tune_fold_hyperparams(
                    X_arr[tr_idx],
                    y_nadir[tr_idx],
                    y_sec[tr_idx],
                    groups[tr_idx],
                    fold_seed=fold_seed,
                )

                # 1. Regressors
                for r_key, r_label, r_obj in self._make_regressors(best_alpha, fold_seed, fold_hyperparams=fold_hp):
                    if r_key not in reg_oof:
                        reg_oof[r_key] = np.zeros(n, dtype=np.float64)
                        reg_keys_labels[r_key] = r_label
                        reg_fold_maes[r_key] = []

                    r_obj.fit(X_arr[tr_idx], y_nadir[tr_idx])
                    preds = np.asarray(r_obj.predict(X_arr[te_idx]), dtype=np.float64).ravel()
                    reg_oof[r_key][te_idx] = preds

                    err = preds - y_nadir[te_idx]
                    f_mae = float(np.mean(np.abs(err)))
                    f_rmse = float(np.sqrt(np.mean(err ** 2)))
                    ss_tot = float(np.sum((y_nadir[te_idx] - float(np.mean(y_nadir[te_idx]))) ** 2))
                    f_r2 = 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0
                    reg_fold_maes[r_key].append((fold_id, f_mae))

                    fold_rows.append({
                        "scheme": scheme,
                        "task": "regression",
                        "model": r_label,
                        "model_key": r_key,
                        "fold_id": fold_id,
                        "n_train": int(len(tr_idx)),
                        "n_test": int(len(te_idx)),
                        "nested_ridge_alpha": round(best_alpha, 6) if r_key == "linear" else np.nan,
                        "mae_hz": round(f_mae, 4),
                        "rmse_hz": round(f_rmse, 4),
                        "r2": round(f_r2, 4),
                        "brier": np.nan,
                        "ece": np.nan,
                        "f1": np.nan,
                        "missed_insecure": np.nan,
                    })

                # 2. Classifiers
                for c_key, c_label, c_obj, uses_nadir in self._make_classifiers(best_alpha, fold_seed, fold_hyperparams=fold_hp):
                    if c_key not in clf_oof:
                        clf_oof[c_key] = np.zeros(n, dtype=np.float64)
                        clf_keys_labels[c_key] = c_label
                        clf_fold_briers[c_key] = []

                    if uses_nadir:
                        c_obj.fit(X_arr[tr_idx], y_nadir[tr_idx], y_sec[tr_idx])
                    else:
                        c_obj.fit(X_arr[tr_idx], y_sec[tr_idx])

                    probs = c_obj.predict_proba(X_arr[te_idx])
                    p_sec = np.asarray(probs[:, 1] if probs.ndim > 1 else probs, dtype=np.float64).ravel()
                    clf_oof[c_key][te_idx] = p_sec

                    f_brier = float(calc_brier_score(y_sec[te_idx], p_sec, threshold=self.threshold_hz))
                    f_ece = float(expected_calibration_error(y_sec[te_idx], p_sec, n_bins=10, threshold=self.threshold_hz))
                    cls_m = compute_binary_security_metrics(y_sec[te_idx], (p_sec >= 0.5).astype(int), p_secure=p_sec)
                    f_missed = int(cls_m["missed_insecure_count"])
                    clf_fold_briers[c_key].append((fold_id, f_brier, f_missed))

                    fold_rows.append({
                        "scheme": scheme,
                        "task": "classification",
                        "model": c_label,
                        "model_key": c_key,
                        "fold_id": fold_id,
                        "n_train": int(len(tr_idx)),
                        "n_test": int(len(te_idx)),
                        "nested_ridge_alpha": round(best_alpha, 6) if "ridge" in c_key else np.nan,
                        "mae_hz": np.nan,
                        "rmse_hz": np.nan,
                        "r2": np.nan,
                        "brier": round(f_brier, 4),
                        "ece": round(f_ece, 4),
                        "f1": round(float(cls_m["f1"]), 4),
                        "missed_insecure": f_missed,
                    })

            # Aggregate pooled + fold statistics for regression
            for r_key, r_label in reg_keys_labels.items():
                preds_all = reg_oof[r_key]
                err_all = preds_all - y_nadir
                abs_all = np.abs(err_all)
                pooled_mae = float(np.mean(abs_all))
                pooled_rmse = float(np.sqrt(np.mean(err_all ** 2)))
                pooled_bias = float(np.mean(err_all))
                pooled_p95 = float(np.percentile(abs_all, 95.0))
                ss_tot = float(np.sum((y_nadir - float(np.mean(y_nadir))) ** 2))
                pooled_r2 = 1.0 - float(np.sum(err_all ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0

                fold_pairs = reg_fold_maes[r_key]
                ci = _fold_mean_t_ci95([v for _, v in fold_pairs], lower_clip=0.0)
                worst_fid, worst_mae = max(fold_pairs, key=lambda kv: kv[1])

                summary_rows.append({
                    "scheme": scheme,
                    "task": "regression",
                    "model": r_label,
                    "model_key": r_key,
                    "n_folds": len(unique_groups),
                    "n_scenarios": n,
                    "pooled_mae_hz": round(pooled_mae, 4),
                    "fold_mae_mean_hz": round(ci["mean"], 4),
                    "fold_mae_std_hz": round(ci["std"], 4),
                    "fold_mae_ci95_low_hz": round(ci["ci95_low"], 4),
                    "fold_mae_ci95_high_hz": round(ci["ci95_high"], 4),
                    "worst_fold_mae_hz": round(worst_mae, 4),
                    "pooled_rmse_hz": round(pooled_rmse, 4),
                    "pooled_r2": round(pooled_r2, 4),
                    "pooled_bias_hz": round(pooled_bias, 4),
                    "pooled_p95_ae_hz": round(pooled_p95, 4),
                    "pooled_brier": np.nan,
                    "fold_brier_mean": np.nan,
                    "fold_brier_std": np.nan,
                    "fold_brier_ci95_low": np.nan,
                    "fold_brier_ci95_high": np.nan,
                    "worst_fold_brier": np.nan,
                    "pooled_ece": np.nan,
                    "pooled_f1": np.nan,
                    "pooled_fnr_insecure": np.nan,
                    "total_missed_insecure": np.nan,
                    "worst_fold_missed": np.nan,
                    "worst_fold_id": worst_fid,
                })

            # Aggregate pooled + fold statistics for classification (omitting noisy MCE)
            pooled_clf_probs[scheme] = {}
            for c_key, c_label in clf_keys_labels.items():
                p_all = clf_oof[c_key]
                pooled_clf_probs[scheme][c_key] = (c_label, p_all)
                pooled_brier = float(calc_brier_score(y_sec, p_all, threshold=self.threshold_hz))
                pooled_ece = float(expected_calibration_error(y_sec, p_all, n_bins=10, threshold=self.threshold_hz))
                cls_all = compute_binary_security_metrics(y_sec, (p_all >= 0.5).astype(int), p_secure=p_all)

                fold_triples = clf_fold_briers[c_key]
                ci_b = _fold_mean_t_ci95([b for _, b, _ in fold_triples], lower_clip=0.0)
                worst_fid, worst_brier, _ = max(fold_triples, key=lambda kv: kv[1])
                worst_missed = max(m for _, _, m in fold_triples)

                summary_rows.append({
                    "scheme": scheme,
                    "task": "classification",
                    "model": c_label,
                    "model_key": c_key,
                    "n_folds": len(unique_groups),
                    "n_scenarios": n,
                    "pooled_mae_hz": np.nan,
                    "fold_mae_mean_hz": np.nan,
                    "fold_mae_std_hz": np.nan,
                    "fold_mae_ci95_low_hz": np.nan,
                    "fold_mae_ci95_high_hz": np.nan,
                    "worst_fold_mae_hz": np.nan,
                    "pooled_rmse_hz": np.nan,
                    "pooled_r2": np.nan,
                    "pooled_bias_hz": np.nan,
                    "pooled_p95_ae_hz": np.nan,
                    "pooled_brier": round(pooled_brier, 4),
                    "fold_brier_mean": round(ci_b["mean"], 4),
                    "fold_brier_std": round(ci_b["std"], 4),
                    "fold_brier_ci95_low": round(ci_b["ci95_low"], 4),
                    "fold_brier_ci95_high": round(ci_b["ci95_high"], 4),
                    "worst_fold_brier": round(worst_brier, 4),
                    "pooled_ece": round(pooled_ece, 4),
                    "pooled_f1": round(float(cls_all["f1"]), 4),
                    "pooled_fnr_insecure": round(float(cls_all["fnr_insecure"]), 4),
                    "total_missed_insecure": int(cls_all["missed_insecure_count"]),
                    "worst_fold_missed": int(worst_missed),
                    "worst_fold_id": worst_fid,
                })

        return {
            "summary_df": pd.DataFrame(summary_rows),
            "folds_df": pd.DataFrame(fold_rows),
            "pooled_clf_probs": pooled_clf_probs,
            "nested_alphas": nested_alphas,
            "n_id_scenarios": int(len(y_nadir)),
            "y_sec_id": y_sec,
        }
