"""Finite-sample distribution-free Split Conformal Prediction for nadir regression.

Implements three leak-free split conformal methods calibrated strictly on a disjoint
validation set (N_cal = 70 in the canonical IEEE 39-bus split) with zero test/OOD exposure:

1. ``SplitConformalPredictor`` — Unweighted split conformal prediction
   (Lei et al., 2018, JASA, Theorem 2.2).
2. ``LocallyWeightedSplitConformalPredictor`` — Locally-weighted / normalized split
   conformal prediction with a strictly causal feature-space shift scale
   ``sigma_hat(x) = 1 + gamma * d_std(x)`` fitted exclusively on the proper training split
   (Lei et al., 2018, JASA, Sec. 5.2).
3. ``ConformalizedQuantileRegressor`` — Conformalized Quantile Regression (CQR) using
   converged quantile gradient-boosted trees calibrated via signed conformity scores
   (Romano, Patterson & Candes, 2019, NeurIPS).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


DEFAULT_GAMMA_GRID: Tuple[float, ...] = (0.10, 0.25, 0.50, 1.00, 1.50, 2.00)


def _as_2d_float(X: Any) -> np.ndarray:
    arr = np.asarray(X.values if hasattr(X, "values") else X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _as_1d_float(y: Any) -> np.ndarray:
    arr = np.asarray(y.values if hasattr(y, "values") else y, dtype=np.float64)
    return arr.ravel()


def finite_sample_conformal_level(n_cal: int, alpha: float = 0.05) -> Tuple[int, float, bool]:
    """Return ``(k_order_stat, q_level, finite_sample_valid)`` for exact split conformal.

    By exchangeability of ``n_cal`` calibration scores and a fresh test point,
    picking the ``k``-th smallest calibration score with ``k = ceil((n_cal + 1) * (1 - alpha))``
    guarantees marginal coverage ``>= k / (n_cal + 1) >= 1 - alpha`` whenever ``k <= n_cal``.
    """
    n = int(n_cal)
    if n <= 0:
        raise ValueError(f"n_cal must be positive, got {n_cal!r}")
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"Miscoverage alpha must lie strictly in (0, 1), got {alpha!r}")
    k = int(math.ceil((n + 1) * (1.0 - a)))
    finite_sample_valid = k <= n
    q_level = min(1.0, float(k) / float(n))
    return k, q_level, finite_sample_valid


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float = 0.05) -> float:
    """Exact finite-sample split conformal quantile ``s_(k)``, ``k = ceil((n+1)(1-alpha))``."""
    s = _as_1d_float(scores)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile from an empty score array")
    k, _, _ = finite_sample_conformal_level(n, alpha)
    s_sorted = np.sort(s)
    idx = min(n - 1, max(0, k - 1))
    return float(s_sorted[idx])


def compute_interval_coverage_metrics(
    y_true: np.ndarray,
    y_low: np.ndarray,
    y_high: np.ndarray,
    *,
    alpha: float = 0.05,
    threshold_hz: float = 49.50,
    boundary_margins: Sequence[float] = (0.10, 0.15),
) -> Dict[str, Any]:
    """Compute marginal and near-threshold conditional coverage & interval width metrics."""
    yt = _as_1d_float(y_true)
    lo = _as_1d_float(y_low)
    hi = _as_1d_float(y_high)
    if not (len(yt) == len(lo) == len(hi)):
        raise ValueError(
            f"Length mismatch: y_true={len(yt)}, y_low={len(lo)}, y_high={len(hi)}"
        )
    if len(yt) == 0:
        return {
            "n": 0,
            "nominal_coverage": float(1.0 - alpha),
            "empirical_coverage": float("nan"),
            "mean_width_hz": float("nan"),
            "median_width_hz": float("nan"),
            "p95_width_hz": float("nan"),
            "boundary": {},
        }

    covered = (yt >= lo) & (yt <= hi)
    widths = hi - lo

    boundary_stats: Dict[str, Dict[str, Any]] = {}
    for margin in boundary_margins:
        m_val = float(margin)
        b_key = f"within_{int(round(m_val * 1000.0))}mHz"
        mask = np.abs(yt - float(threshold_hz)) <= m_val + 1e-12
        n_b = int(np.sum(mask))
        boundary_stats[b_key] = {
            "margin_hz": m_val,
            "n": n_b,
            "coverage": float(np.mean(covered[mask])) if n_b > 0 else None,
            "mean_width_hz": float(np.mean(widths[mask])) if n_b > 0 else None,
        }

    return {
        "n": int(len(yt)),
        "nominal_coverage": float(1.0 - alpha),
        "empirical_coverage": float(np.mean(covered)),
        "mean_width_hz": float(np.mean(widths)),
        "median_width_hz": float(np.median(widths)),
        "p95_width_hz": float(np.percentile(widths, 95.0)),
        "boundary": boundary_stats,
    }


def _safe_predict(estimator: Any, X: np.ndarray) -> np.ndarray:
    """Invoke estimator.predict safely whether fitted on ndarray or DataFrame."""
    return _as_1d_float(estimator.predict(X))


class SplitConformalPredictor:
    """Unweighted Split Conformal Prediction (Lei et al., 2018, JASA, Theorem 2.2).

    Nonconformity scores on the disjoint calibration set are ``s_i = |y_i - y_hat_i|``.
    The prediction interval at miscoverage ``alpha`` is ``y_hat(x) +/- q_{1-alpha}``,
    where ``q_{1-alpha}`` is the ``ceil((n_cal + 1)(1 - alpha))``-th order statistic.
    """

    def __init__(
        self,
        base_estimator: Optional[Any] = None,
        alpha: float = 0.05,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
        self.base_estimator = base_estimator
        self.alpha = float(alpha)

        self.estimator_: Optional[Any] = None
        self.scores_: Optional[np.ndarray] = None
        self.n_cal_: int = 0
        self.q_hat_: float = float("nan")
        self.k_order_stat_: int = 0
        self.finite_sample_valid_: bool = False

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_cal: Any,
        y_cal: Any,
    ) -> SplitConformalPredictor:
        """Fit ``base_estimator`` strictly on ``(X_train, y_train)``, then calibrate on ``(X_cal, y_cal)``."""
        if self.base_estimator is None:
            raise ValueError("base_estimator must be provided when calling fit()")
        X_tr = _as_2d_float(X_train)
        y_tr = _as_1d_float(y_train)
        est = clone(self.base_estimator) if hasattr(self.base_estimator, "get_params") else self.base_estimator
        est.fit(X_tr, y_tr)
        self.estimator_ = est
        return self.calibrate(X_cal, y_cal)

    def calibrate(
        self,
        X_cal: Any,
        y_cal: Any,
        y_pred_cal: Optional[Any] = None,
    ) -> SplitConformalPredictor:
        """Calibrate nonconformity scores strictly on disjoint calibration data."""
        X_c = _as_2d_float(X_cal)
        y_c = _as_1d_float(y_cal)
        if len(X_c) != len(y_c):
            raise ValueError(f"Sample count mismatch: X_cal={len(X_c)}, y_cal={len(y_c)}")
        if y_pred_cal is None:
            est = self.estimator_ if self.estimator_ is not None else self.base_estimator
            if est is None:
                raise RuntimeError("No fitted estimator available and y_pred_cal was not provided")
            self.estimator_ = est
            preds = _safe_predict(est, X_c)
        else:
            preds = _as_1d_float(y_pred_cal)
            if self.estimator_ is None and self.base_estimator is not None:
                self.estimator_ = self.base_estimator

        if len(preds) != len(y_c):
            raise ValueError(f"Prediction length {len(preds)} != y_cal length {len(y_c)}")

        scores = np.abs(y_c - preds)
        scores = scores[np.isfinite(scores)]
        if len(scores) == 0:
            raise ValueError("All calibration nonconformity scores are non-finite")

        self.scores_ = scores
        self.n_cal_ = int(len(scores))
        k, _, valid = finite_sample_conformal_level(self.n_cal_, self.alpha)
        self.k_order_stat_ = k
        self.finite_sample_valid_ = valid
        self.q_hat_ = finite_sample_conformal_quantile(self.scores_, self.alpha)
        return self

    def quantile(self, alpha: Optional[float] = None) -> float:
        """Return exact finite-sample conformal half-width ``q_{1-alpha}``."""
        if self.scores_ is None or len(self.scores_) == 0:
            raise RuntimeError("SplitConformalPredictor is not calibrated")
        eff_alpha = self.alpha if alpha is None else float(alpha)
        return finite_sample_conformal_quantile(self.scores_, eff_alpha)

    def predict_interval(
        self,
        X: Any,
        alpha: Optional[float] = None,
        y_pred: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(y_hat, y_low, y_high)`` conformal prediction intervals."""
        X_arr = _as_2d_float(X)
        if len(X_arr) == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty
        if y_pred is None:
            if self.estimator_ is None:
                raise RuntimeError("SplitConformalPredictor has no fitted estimator")
            y_hat = _safe_predict(self.estimator_, X_arr)
        else:
            y_hat = _as_1d_float(y_pred)
        q = self.quantile(alpha)
        return y_hat, y_hat - q, y_hat + q

    def evaluate_coverage(
        self,
        X: Any,
        y: Any,
        alpha: Optional[float] = None,
        threshold_hz: float = 49.50,
        boundary_margins: Sequence[float] = (0.10, 0.15),
    ) -> Dict[str, Any]:
        eff_alpha = self.alpha if alpha is None else float(alpha)
        _, lo, hi = self.predict_interval(X, alpha=eff_alpha)
        metrics = compute_interval_coverage_metrics(
            y, lo, hi, alpha=eff_alpha, threshold_hz=threshold_hz, boundary_margins=boundary_margins
        )
        metrics["method"] = "split_conformal_unweighted"
        metrics["n_cal"] = self.n_cal_
        metrics["q_hat_hz"] = self.quantile(eff_alpha)
        return metrics


class LocallyWeightedSplitConformalPredictor:
    """Locally-Weighted (Normalized) Split Conformal Prediction (Lei et al., 2018, Sec. 5.2).

    Fits a strictly causal feature-space shift scale exclusively on ``X_train``:

        sigma_hat(x) = 1.0 + gamma * d_std(x)

    where ``d_std(x) = d_raw(x) / median_{i in train} d_raw(x_i)`` in standardized
    ``X_train`` feature space (k-NN mean L2 distance by default, or RMS centroid L2
    distance), and ``gamma > 0`` is selected strictly via inner K-fold OOF Laplace
    negative log-likelihood on ``(X_train, y_train)`` (never inspecting ``val``, ``test``,
    or ``OOD``). Normalized calibration scores ``r_i = |y_i - y_hat_i| / sigma_hat(x_i)``
    are then computed on the disjoint calibration split ``(X_cal, y_cal)``, yielding exact
    finite-sample coverage under ID exchangeability while widening smoothly under OOD shift.
    """

    def __init__(
        self,
        base_estimator: Optional[Any] = None,
        alpha: float = 0.05,
        gamma: Optional[float] = None,
        gamma_grid: Sequence[float] = DEFAULT_GAMMA_GRID,
        distance_metric: str = "knn",
        n_neighbors: int = 5,
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
        if distance_metric not in ("knn", "centroid"):
            raise ValueError(
                f"distance_metric must be 'knn' or 'centroid', got {distance_metric!r}"
            )
        self.base_estimator = base_estimator
        self.alpha = float(alpha)
        self.gamma = None if gamma is None else float(gamma)
        self.gamma_grid = tuple(float(g) for g in gamma_grid)
        self.distance_metric = str(distance_metric)
        self.n_neighbors = int(n_neighbors)
        self.cv_folds = int(cv_folds)
        self.random_state = int(random_state)

        self.estimator_: Optional[Any] = None
        self.scaler_: Optional[StandardScaler] = None
        self.nn_: Optional[NearestNeighbors] = None
        self.effective_distance_metric_: str = self.distance_metric
        self.effective_k_: int = 0
        self.train_dist_median_: float = 1.0
        self.gamma_: float = 0.50 if gamma is None else float(gamma)
        self.gamma_nll_curve_: Dict[str, float] = {}

        self.scores_: Optional[np.ndarray] = None
        self.raw_abs_residuals_: Optional[np.ndarray] = None
        self.cal_scales_: Optional[np.ndarray] = None
        self.n_cal_: int = 0
        self.q_norm_: float = float("nan")
        self.k_order_stat_: int = 0
        self.finite_sample_valid_: bool = False

    def _raw_distance(self, Z: np.ndarray, is_train_loo: bool = False) -> np.ndarray:
        if self.effective_distance_metric_ == "knn" and self.nn_ is not None:
            if is_train_loo:
                dists, _ = self.nn_.kneighbors(Z, n_neighbors=self.effective_k_ + 1)
                return np.mean(dists[:, 1:], axis=1)
            dists, _ = self.nn_.kneighbors(Z, n_neighbors=self.effective_k_)
            return np.mean(dists, axis=1)
        return np.sqrt(np.mean(Z ** 2, axis=1))

    def fit_scale(
        self,
        X_train: Any,
        oof_abs_residuals: Optional[np.ndarray] = None,
    ) -> LocallyWeightedSplitConformalPredictor:
        """Fit ``StandardScaler``, distance reference, and ``gamma`` strictly on ``X_train``."""
        X_tr = _as_2d_float(X_train)
        n_tr = len(X_tr)
        if n_tr == 0:
            raise ValueError("Cannot fit scale model on empty X_train")

        scaler = StandardScaler()
        Z_tr = scaler.fit_transform(X_tr)
        # Guard zero-variance columns (StandardScaler already sets scale_=1.0, keep finite)
        Z_tr = np.where(np.isfinite(Z_tr), Z_tr, 0.0)
        self.scaler_ = scaler

        if self.distance_metric == "knn" and n_tr >= 3:
            k_eff = min(max(1, self.n_neighbors), n_tr - 1)
            nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean")
            nn.fit(Z_tr)
            self.nn_ = nn
            self.effective_k_ = k_eff
            self.effective_distance_metric_ = "knn"
            d_tr_raw = self._raw_distance(Z_tr, is_train_loo=True)
        else:
            self.nn_ = None
            self.effective_k_ = 0
            self.effective_distance_metric_ = "centroid"
            d_tr_raw = self._raw_distance(Z_tr, is_train_loo=False)

        med = float(np.median(d_tr_raw))
        if not math.isfinite(med) or med <= 1e-8:
            mean_d = float(np.mean(d_tr_raw))
            med = mean_d if (math.isfinite(mean_d) and mean_d > 1e-8) else 1.0
        self.train_dist_median_ = med
        d_tr_std = d_tr_raw / self.train_dist_median_

        self.gamma_nll_curve_ = {}
        if self.gamma is not None:
            self.gamma_ = max(1e-4, float(self.gamma))
        elif oof_abs_residuals is not None and len(oof_abs_residuals) == n_tr and n_tr >= 6:
            abs_e = np.asarray(oof_abs_residuals, dtype=np.float64).ravel()
            valid_mask = np.isfinite(abs_e) & np.isfinite(d_tr_std)
            if int(np.sum(valid_mask)) >= 6 and float(np.max(abs_e[valid_mask])) > 1e-12:
                e_use = np.maximum(abs_e[valid_mask], 1e-12)
                d_use = d_tr_std[valid_mask]
                best_g = self.gamma_grid[0] if self.gamma_grid else 0.50
                best_nll = float("inf")
                for g in self.gamma_grid:
                    if g <= 0.0:
                        continue
                    sig = 1.0 + g * d_use
                    nll = math.log(max(1e-12, float(np.mean(e_use / sig)))) + float(np.mean(np.log(sig)))
                    self.gamma_nll_curve_[f"{g:.4g}"] = round(nll, 6)
                    if nll < best_nll:
                        best_nll = nll
                        best_g = g
                self.gamma_ = float(best_g)
            else:
                self.gamma_ = 0.50
        else:
            self.gamma_ = 0.50

        return self

    def predict_scale(self, X: Any) -> np.ndarray:
        """Evaluate smooth feature-space shift scale ``sigma_hat(x) = 1 + gamma * d_std(x) >= 1``."""
        X_arr = _as_2d_float(X)
        if len(X_arr) == 0:
            return np.empty(0, dtype=np.float64)
        if self.scaler_ is None:
            return np.ones(len(X_arr), dtype=np.float64)
        Z = self.scaler_.transform(X_arr)
        Z = np.where(np.isfinite(Z), Z, 0.0)
        d_raw = self._raw_distance(Z, is_train_loo=False)
        d_std = d_raw / max(self.train_dist_median_, 1e-8)
        return 1.0 + self.gamma_ * d_std

    def _compute_train_oof_abs_residuals(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        estimator_factory: Callable[[], Any],
    ) -> Optional[np.ndarray]:
        n = len(X_tr)
        if n < 6:
            return None
        k = min(max(2, self.cv_folds), n)
        kf = KFold(n_splits=k, shuffle=True, random_state=self.random_state)
        oof_err = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in kf.split(X_tr):
            fold_est = estimator_factory()
            fold_est.fit(X_tr[tr_i], y_tr[tr_i])
            oof_err[va_i] = np.abs(y_tr[va_i] - _safe_predict(fold_est, X_tr[va_i]))
        return oof_err

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_cal: Any,
        y_cal: Any,
        estimator_factory: Optional[Callable[[], Any]] = None,
    ) -> LocallyWeightedSplitConformalPredictor:
        """Fit base regressor and local scale strictly on ``train``, then calibrate on ``val``."""
        X_tr = _as_2d_float(X_train)
        y_tr = _as_1d_float(y_train)

        if estimator_factory is None:
            if self.base_estimator is None:
                raise ValueError("Provide either base_estimator or estimator_factory")

            def _factory() -> Any:
                return clone(self.base_estimator) if hasattr(self.base_estimator, "get_params") else self.base_estimator

            factory = _factory
        else:
            factory = estimator_factory

        oof_abs = (
            self._compute_train_oof_abs_residuals(X_tr, y_tr, factory)
            if self.gamma is None
            else None
        )
        self.fit_scale(X_tr, oof_abs_residuals=oof_abs)

        est = factory()
        est.fit(X_tr, y_tr)
        self.estimator_ = est
        return self.calibrate(X_cal, y_cal)

    def calibrate(
        self,
        X_cal: Any,
        y_cal: Any,
        y_pred_cal: Optional[Any] = None,
    ) -> LocallyWeightedSplitConformalPredictor:
        """Compute normalized nonconformity scores ``|y - y_hat| / sigma_hat(x)`` on ``X_cal``."""
        X_c = _as_2d_float(X_cal)
        y_c = _as_1d_float(y_cal)
        if len(X_c) != len(y_c):
            raise ValueError(f"Sample count mismatch: X_cal={len(X_c)}, y_cal={len(y_c)}")
        if self.scaler_ is None:
            raise RuntimeError("Call fit_scale(X_train) before calibrate(X_cal, y_cal)")

        if y_pred_cal is None:
            est = self.estimator_ if self.estimator_ is not None else self.base_estimator
            if est is None:
                raise RuntimeError("No fitted estimator available and y_pred_cal was not provided")
            self.estimator_ = est
            preds = _safe_predict(est, X_c)
        else:
            preds = _as_1d_float(y_pred_cal)
            if self.estimator_ is None and self.base_estimator is not None:
                self.estimator_ = self.base_estimator

        scales = self.predict_scale(X_c)
        abs_res = np.abs(y_c - preds)
        norm_scores = abs_res / np.maximum(scales, 1e-8)
        finite_mask = np.isfinite(norm_scores)
        if not np.any(finite_mask):
            raise ValueError("All normalized calibration scores are non-finite")

        self.raw_abs_residuals_ = abs_res[finite_mask]
        self.cal_scales_ = scales[finite_mask]
        self.scores_ = norm_scores[finite_mask]
        self.n_cal_ = int(len(self.scores_))
        k, _, valid = finite_sample_conformal_level(self.n_cal_, self.alpha)
        self.k_order_stat_ = k
        self.finite_sample_valid_ = valid
        self.q_norm_ = finite_sample_conformal_quantile(self.scores_, self.alpha)
        return self

    def quantile(self, alpha: Optional[float] = None) -> float:
        """Return exact finite-sample normalized conformal quantile ``q_{norm, 1-alpha}``."""
        if self.scores_ is None or len(self.scores_) == 0:
            raise RuntimeError("LocallyWeightedSplitConformalPredictor is not calibrated")
        eff_alpha = self.alpha if alpha is None else float(alpha)
        return finite_sample_conformal_quantile(self.scores_, eff_alpha)

    def predict_interval(
        self,
        X: Any,
        alpha: Optional[float] = None,
        y_pred: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(y_hat, y_low, y_high)`` with locally-weighted half-widths ``q_norm * sigma_hat(x)``."""
        X_arr = _as_2d_float(X)
        if len(X_arr) == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty
        if y_pred is None:
            if self.estimator_ is None:
                raise RuntimeError("LocallyWeightedSplitConformalPredictor has no fitted estimator")
            y_hat = _safe_predict(self.estimator_, X_arr)
        else:
            y_hat = _as_1d_float(y_pred)
        q_norm = self.quantile(alpha)
        half_w = q_norm * self.predict_scale(X_arr)
        return y_hat, y_hat - half_w, y_hat + half_w

    def evaluate_coverage(
        self,
        X: Any,
        y: Any,
        alpha: Optional[float] = None,
        threshold_hz: float = 49.50,
        boundary_margins: Sequence[float] = (0.10, 0.15),
    ) -> Dict[str, Any]:
        eff_alpha = self.alpha if alpha is None else float(alpha)
        _, lo, hi = self.predict_interval(X, alpha=eff_alpha)
        metrics = compute_interval_coverage_metrics(
            y, lo, hi, alpha=eff_alpha, threshold_hz=threshold_hz, boundary_margins=boundary_margins
        )
        metrics["method"] = "split_conformal_locally_weighted"
        metrics["distance_metric"] = self.effective_distance_metric_
        metrics["gamma"] = self.gamma_
        metrics["n_cal"] = self.n_cal_
        metrics["q_norm"] = self.quantile(eff_alpha)
        metrics["mean_scale"] = float(np.mean(self.predict_scale(X))) if len(_as_2d_float(X)) else float("nan")
        return metrics


class ConformalizedQuantileRegressor:
    """Conformalized Quantile Regression (Romano, Patterson & Candes, 2019, NeurIPS).

    Fits lower (``alpha/2``) and upper (``1 - alpha/2``) quantile GBDT regressors strictly on
    ``(X_train, y_train)``, computes signed conformity scores on disjoint ``(X_cal, y_cal)``:

        E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))

    and shifts both quantile bounds by the exact finite-sample conformal quantile ``Q_{1-alpha}``:

        [q_lo(x) - Q_{1-alpha},  q_hi(x) + Q_{1-alpha}]
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_iter: int = 200,
        learning_rate: float = 0.08,
        max_depth: Optional[int] = 4,
        max_leaf_nodes: int = 15,
        min_samples_leaf: int = 5,
        l2_regularization: float = 0.0,
        random_state: int = 42,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.max_depth = max_depth
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2_regularization = float(l2_regularization)
        self.random_state = int(random_state)

        self.q_low_model_: Optional[Any] = None
        self.q_high_model_: Optional[Any] = None
        self.backend_: str = "sklearn_hist_gbdt"
        self.scores_: Optional[np.ndarray] = None
        self.n_cal_: int = 0
        self.q_cqr_: float = float("nan")
        self.k_order_stat_: int = 0
        self.finite_sample_valid_: bool = False

    def _make_quantile_estimator(self, quantile: float, n_train: int) -> Any:
        if n_train >= 12:
            self.backend_ = "sklearn_hist_gbdt"
            eff_leaf = max(2, min(self.min_samples_leaf, max(2, n_train // 6)))
            return HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(quantile),
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                max_leaf_nodes=max(2, self.max_leaf_nodes),
                min_samples_leaf=eff_leaf,
                l2_regularization=self.l2_regularization,
                random_state=self.random_state,
            )
        self.backend_ = "sklearn_gbr"
        return GradientBoostingRegressor(
            loss="quantile",
            alpha=float(quantile),
            n_estimators=min(self.max_iter, 100),
            learning_rate=self.learning_rate,
            max_depth=min(3, self.max_depth or 3),
            random_state=self.random_state,
        )

    def _raw_quantiles(self, X_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.q_low_model_ is None or self.q_high_model_ is None:
            raise RuntimeError("ConformalizedQuantileRegressor is not fitted")
        q_lo = _as_1d_float(self.q_low_model_.predict(X_arr))
        q_hi = _as_1d_float(self.q_high_model_.predict(X_arr))
        return np.minimum(q_lo, q_hi), np.maximum(q_lo, q_hi)

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_cal: Any,
        y_cal: Any,
    ) -> ConformalizedQuantileRegressor:
        """Fit lower/upper quantile GBDT regressors on ``train`` and calibrate CQR on ``val``."""
        X_tr = _as_2d_float(X_train)
        y_tr = _as_1d_float(y_train)
        if len(X_tr) != len(y_tr) or len(X_tr) == 0:
            raise ValueError("Invalid (X_train, y_train) passed to ConformalizedQuantileRegressor.fit")

        q_lo_tau = max(1e-3, min(0.49, self.alpha / 2.0))
        q_hi_tau = max(0.51, min(1.0 - 1e-3, 1.0 - self.alpha / 2.0))

        self.q_low_model_ = self._make_quantile_estimator(q_lo_tau, len(X_tr))
        self.q_low_model_.fit(X_tr, y_tr)
        self.q_high_model_ = self._make_quantile_estimator(q_hi_tau, len(X_tr))
        self.q_high_model_.fit(X_tr, y_tr)

        return self.calibrate(X_cal, y_cal)

    def calibrate(self, X_cal: Any, y_cal: Any) -> ConformalizedQuantileRegressor:
        """Compute signed CQR conformity scores ``E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))``."""
        X_c = _as_2d_float(X_cal)
        y_c = _as_1d_float(y_cal)
        if len(X_c) != len(y_c) or len(X_c) == 0:
            raise ValueError("Invalid (X_cal, y_cal) passed to ConformalizedQuantileRegressor.calibrate")

        lo_raw, hi_raw = self._raw_quantiles(X_c)
        scores = np.maximum(lo_raw - y_c, y_c - hi_raw)
        scores = scores[np.isfinite(scores)]
        if len(scores) == 0:
            raise ValueError("All CQR calibration scores are non-finite")

        self.scores_ = scores
        self.n_cal_ = int(len(scores))
        k, _, valid = finite_sample_conformal_level(self.n_cal_, self.alpha)
        self.k_order_stat_ = k
        self.finite_sample_valid_ = valid
        self.q_cqr_ = finite_sample_conformal_quantile(self.scores_, self.alpha)
        return self

    def quantile(self, alpha: Optional[float] = None) -> float:
        """Return exact finite-sample CQR conformal shift ``Q_{1-alpha}``."""
        if self.scores_ is None or len(self.scores_) == 0:
            raise RuntimeError("ConformalizedQuantileRegressor is not calibrated")
        eff_alpha = self.alpha if alpha is None else float(alpha)
        return finite_sample_conformal_quantile(self.scores_, eff_alpha)

    def predict_interval(
        self,
        X: Any,
        alpha: Optional[float] = None,
        y_pred: Optional[Any] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(y_hat, y_low, y_high)`` CQR intervals ``[q_lo(x) - Q, q_hi(x) + Q]``."""
        X_arr = _as_2d_float(X)
        if len(X_arr) == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty
        lo_raw, hi_raw = self._raw_quantiles(X_arr)
        q_shift = self.quantile(alpha)
        y_low = lo_raw - q_shift
        y_high = hi_raw + q_shift
        # Guard against negative shift inversion if raw quantiles strongly over-cover
        lo_final = np.minimum(y_low, y_high)
        hi_final = np.maximum(y_low, y_high)
        if y_pred is None:
            y_hat = 0.5 * (lo_final + hi_final)
        else:
            y_hat = _as_1d_float(y_pred)
        return y_hat, lo_final, hi_final

    def evaluate_coverage(
        self,
        X: Any,
        y: Any,
        alpha: Optional[float] = None,
        threshold_hz: float = 49.50,
        boundary_margins: Sequence[float] = (0.10, 0.15),
    ) -> Dict[str, Any]:
        eff_alpha = self.alpha if alpha is None else float(alpha)
        _, lo, hi = self.predict_interval(X, alpha=eff_alpha)
        metrics = compute_interval_coverage_metrics(
            y, lo, hi, alpha=eff_alpha, threshold_hz=threshold_hz, boundary_margins=boundary_margins
        )
        metrics["method"] = "cqr_gbdt"
        metrics["backend"] = self.backend_
        metrics["n_cal"] = self.n_cal_
        metrics["q_cqr_hz"] = self.quantile(eff_alpha)
        return metrics


__all__ = [
    "DEFAULT_GAMMA_GRID",
    "finite_sample_conformal_level",
    "finite_sample_conformal_quantile",
    "compute_interval_coverage_metrics",
    "SplitConformalPredictor",
    "LocallyWeightedSplitConformalPredictor",
    "ConformalizedQuantileRegressor",
]
