"""Continuous frequency nadir regression models (50.0 Hz system standard)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from pmu_fsa.simulation.ieee39_data import (
    BASE_MVA,
    NOMINAL_FREQ,
    get_ieee39_gen_data,
)


SWING_FEATURE_NAMES: Tuple[str, ...] = (
    "rocof_init",
    "freq_drop_end",
    "freq_curvature_mean",
)
# Canonical 0-based indices for (rocof_init, freq_drop_end, freq_curvature_mean) in CANONICAL_FEATURE_NAMES
SWING_CANONICAL_INDICES: Tuple[int, int, int] = (0, 4, 13)

CANONICAL_ROCOF_INDICES: Dict[str, int] = {
    "rocof_init": 0,
    "rocof_peak_neg": 1,
    "rocof_end": 2,
    "rocof_mean": 3,
}


class BaseNadirRegressor(BaseEstimator, RegressorMixin):
    """Base estimator for frequency nadir regressors."""

    def __init__(
        self,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: bool = False,
    ) -> None:
        self.clip_bounds = clip_bounds
        self.scale_features = scale_features
        self.model_name = "base"
        self.model_: Any = None
        self.scaler_: Optional[StandardScaler] = None
        self.n_features_in_: Optional[int] = None
        self.feature_names_in_: Optional[List[str]] = None

    def _prepare_X(self, X: Any, is_fit: bool = False) -> np.ndarray:
        if X is None:
            if is_fit:
                raise ValueError("Cannot fit on None dataset")
            return np.empty((0, self.n_features_in_ or 0), dtype=float)

        if hasattr(X, "shape") and len(X.shape) > 0 and X.shape[0] == 0:
            if is_fit:
                raise ValueError("Cannot fit on empty dataset")
            return np.empty((0, self.n_features_in_ or 0), dtype=float)

        if isinstance(X, (list, tuple)) and len(X) == 0:
            if is_fit:
                raise ValueError("Cannot fit on empty dataset")
            return np.empty((0, self.n_features_in_ or 0), dtype=float)

        if hasattr(X, "columns"):
            cols = [str(c) for c in X.columns]
            if is_fit:
                self.feature_names_in_ = cols
            X_arr = np.asarray(X.values, dtype=float)
        else:
            if is_fit:
                self.feature_names_in_ = None
            X_arr = np.asarray(X, dtype=float)

        if X_arr.ndim == 1:
            if is_fit:
                X_arr = X_arr.reshape(-1, 1)
            else:
                if self.n_features_in_ is not None and len(X_arr) == self.n_features_in_:
                    X_arr = X_arr.reshape(1, -1)
                else:
                    X_arr = X_arr.reshape(-1, 1)

        if is_fit:
            if X_arr.shape[0] == 0:
                raise ValueError("Cannot fit on empty dataset")
            self.n_features_in_ = X_arr.shape[1]
        else:
            if self.n_features_in_ is not None and X_arr.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"Feature dimension mismatch: expected {self.n_features_in_}, got {X_arr.shape[1]}"
                )

        return X_arr

    def _prepare_y(self, y: Any) -> np.ndarray:
        if y is None:
            raise ValueError("Target vector y cannot be None")
        if hasattr(y, "values"):
            y_arr = np.asarray(y.values, dtype=float)
        else:
            y_arr = np.asarray(y, dtype=float)

        y_flat = y_arr.ravel()
        if len(y_flat) == 0:
            raise ValueError("Cannot fit on empty target vector")
        return y_flat

    def fit(self, X: Any, y: Any) -> BaseNadirRegressor:
        """Fit regressor on training data."""
        X_proc = self._prepare_X(X, is_fit=True)
        y_proc = self._prepare_y(y)

        if len(X_proc) != len(y_proc):
            raise ValueError(
                f"Sample count mismatch: X has {len(X_proc)} samples, y has {len(y_proc)}"
            )

        self._effective_clip_bounds_ = self.clip_bounds

        if self.scale_features:
            self.scaler_ = StandardScaler()
            X_proc = self.scaler_.fit_transform(X_proc)

        self._fit_underlying_model(X_proc, y_proc)
        return self

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def _predict_raw(self, X_proc: np.ndarray) -> np.ndarray:
        return np.asarray(self.model_.predict(X_proc), dtype=float).ravel()

    def predict(self, X: Any) -> np.ndarray:
        """Predict frequency nadir in Hz, clipped to physical bounds if configured."""
        if self.model_ is None:
            raise RuntimeError("Model is not fitted")

        X_proc = self._prepare_X(X, is_fit=False)
        if len(X_proc) == 0:
            return np.array([], dtype=float)

        if self.scale_features and self.scaler_ is not None:
            X_proc = self.scaler_.transform(X_proc)

        preds = self._predict_raw(X_proc)

        eff_bounds = getattr(self, "_effective_clip_bounds_", self.clip_bounds)
        if eff_bounds is not None:
            low, high = eff_bounds
            preds = np.clip(preds, low, high)

        return preds

    @property
    def feature_importances_(self) -> Optional[np.ndarray]:
        if self.model_ is None:
            return None
        if hasattr(self.model_, "feature_importances_"):
            return np.asarray(self.model_.feature_importances_, dtype=float)
        if hasattr(self.model_, "coef_"):
            coef = np.abs(np.asarray(self.model_.coef_, dtype=float)).ravel()
            total = float(np.sum(coef))
            return coef / total if total > 0 else coef
        return None

    def evaluate(self, X: Any, y: Any) -> Dict[str, float]:
        """Compute MAE, RMSE, R2, bias, median_ae, and p95_ae on (X, y)."""
        y_true = self._prepare_y(y)
        y_pred = self.predict(X)

        if len(y_true) != len(y_pred):
            raise ValueError(
                f"Sample count mismatch: y_true has {len(y_true)}, y_pred has {len(y_pred)}"
            )

        diff = y_pred - y_true
        abs_err = np.abs(diff)
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(math.sqrt(float(np.mean(diff ** 2))))
        bias = float(np.mean(diff))
        median_ae = float(np.median(abs_err))
        p95_ae = float(np.percentile(abs_err, 95.0))

        y_var = float(np.var(y_true))
        if y_var < 1e-12:
            r2 = 1.0 if np.allclose(y_true, y_pred, atol=1e-4) else 0.0
        else:
            r2 = float(r2_score(y_true, y_pred))

        return {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "bias": bias,
            "median_ae": median_ae,
            "p95_ae": p95_ae,
        }


class MeanNadirRegressor(BaseNadirRegressor):
    """Constant training-mean nadir baseline."""

    def __init__(
        self,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=False)
        self.model_name = "mean_baseline"
        self.mean_value_: Optional[float] = None

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        self.mean_value_ = float(np.mean(y))
        self.model_ = self.mean_value_

    def _predict_raw(self, X_proc: np.ndarray) -> np.ndarray:
        return np.full(len(X_proc), float(self.mean_value_), dtype=float)


class PhysicsSFRNadirRegressor(BaseNadirRegressor):
    """Zero-fit closed-form aggregated System Frequency Response (SFR) physics baseline.

    Solves the non-reheat (F_H = 0) single-lag governor specialization of the
    Anderson & Mirheydar (1990) aggregated SFR ODE in exact closed form using
    nominal IEEE 39-bus aggregate synchronous parameters derived directly from
    ``ieee39_data.py`` with ZERO training-data parameter fitting:

        2 H_nom d(df/f_0)/dt + D_nom (df/f_0) = dP_m - dP_L
        T_g d(dP_m)/dt = -dP_m - (1/R_nom) (df/f_0)

    From the causal PMU initial ROCOF (``rocof_init``, 0-100 ms OLS slope, which is
    the closest causal feature to the exact t=0+ COI step ROCOF), the active power
    imbalance is estimated via the swing equation at t=0+:

        dP_L_est = -2 * H_nom * (rocof_init / f_0)

    yielding exact closed-form ``t_nadir`` (smallest positive root of d(df)/dt = 0,
    supporting underdamped zeta < 1, critically damped zeta == 1, and overdamped
    zeta > 1 regimes) and ``f_nadir = f_0 + df(t_nadir)``.

    Note: ``GENERATOR_DATA[i]["H"]`` and ``GENERATOR_DATA[i]["D"]`` in
    ``ieee39_data.py`` are already expressed on the 100 MVA system base
    (``BASE_MVA = 100.0``), while droop ``R = 0.05`` is on each machine's ``S_mva``
    rating so ``1/R_nom = sum((1/R_i) * (S_i / BASE_MVA)) = sum(1 / R_sys_pu_i)``.
    """

    def __init__(
        self,
        H_nom: Optional[float] = None,
        D_nom: Optional[float] = None,
        inv_R_nom: Optional[float] = None,
        T_g: Optional[float] = None,
        f_nominal: float = NOMINAL_FREQ,
        rocof_feature: str = "rocof_init",
        macro_intertie: bool = False,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=False)
        self.H_nom = H_nom
        self.D_nom = D_nom
        self.inv_R_nom = inv_R_nom
        self.T_g = T_g
        self.f_nominal = float(f_nominal)
        self.rocof_feature = str(rocof_feature)
        self.macro_intertie = bool(macro_intertie)
        self.model_name = "physics_sfr"

        gens = get_ieee39_gen_data(macro_intertie=self.macro_intertie)
        self.H_nom_: float = float(H_nom) if H_nom is not None else float(sum(float(g["H"]) for g in gens))
        self.D_nom_: float = float(D_nom) if D_nom is not None else float(sum(float(g["D"]) for g in gens))
        self.inv_R_nom_: float = (
            float(inv_R_nom)
            if inv_R_nom is not None
            else float(sum((1.0 / float(g["R"])) * (float(g["S_mva"]) / BASE_MVA) for g in gens))
        )
        self.T_g_: float = (
            float(T_g)
            if T_g is not None
            else float(np.mean([float(g["Tg"]) for g in gens]))
        )

        if self.H_nom_ <= 0.0 or self.T_g_ <= 0.0:
            raise ValueError(f"H_nom ({self.H_nom_}) and T_g ({self.T_g_}) must be strictly positive")
        if self.D_nom_ < 0.0 or self.inv_R_nom_ < 0.0 or (self.D_nom_ + self.inv_R_nom_) <= 0.0:
            raise ValueError(
                f"D_nom ({self.D_nom_}) and inv_R_nom ({self.inv_R_nom_}) must be non-negative with positive sum"
            )

        # Exact second-order SFR characteristic parameters
        self.omega_n_sq_: float = (self.D_nom_ + self.inv_R_nom_) / (2.0 * self.H_nom_ * self.T_g_)
        self.omega_n_: float = math.sqrt(self.omega_n_sq_)
        self.alpha_: float = 0.5 * (1.0 / self.T_g_ + self.D_nom_ / (2.0 * self.H_nom_))
        self.zeta_: float = self.alpha_ / self.omega_n_
        self.beta_: float = (1.0 / self.T_g_) - self.alpha_
        self.omega_d_: float = self.omega_n_ * math.sqrt(max(1.0 - self.zeta_ ** 2, 0.0))
        self.steady_state_gain_s_: float = (1.0 / self.T_g_) / self.omega_n_sq_

        t_nadir, nadir_gain = self._solve_unit_rocof_nadir()
        self.t_nadir_s_: float = t_nadir
        self.nadir_gain_s_: float = nadir_gain
        self.rocof_col_idx_: int = CANONICAL_ROCOF_INDICES.get(self.rocof_feature, 0)
        # Zero-fit analytical model is ready to predict even prior to calling fit()
        self.model_ = "physics_sfr_closed_form"

    def _solve_unit_rocof_nadir(self) -> Tuple[float, float]:
        """Compute exact closed-form (t_nadir_s, df(t_nadir)/r_0) for the linear SFR ODE."""
        A = self.steady_state_gain_s_
        alpha = self.alpha_
        beta = self.beta_
        inv_tg = 1.0 / self.T_g_

        if self.zeta_ < 1.0 - 1e-9:
            # Underdamped regime: df'(t) = r_0 * exp(-alpha*t) * [cos(w_d*t) + (beta/w_d)*sin(w_d*t)]
            w_d = self.omega_d_
            t_n = math.atan2(w_d, -beta) / w_d
            e_fac = math.exp(-alpha * t_n)
            gain = (
                A
                - A * e_fac * math.cos(w_d * t_n)
                + ((1.0 - alpha * A) / w_d) * e_fac * math.sin(w_d * t_n)
            )
            return float(t_n), float(gain)

        if self.zeta_ <= 1.0 + 1e-9:
            # Critically damped regime: df'(t) = r_0 * exp(-alpha*t) * (1 + beta*t)
            if beta < -1e-12:
                t_n = -1.0 / beta
                e_fac = math.exp(-alpha * t_n)
                gain = A - A * e_fac * (1.0 + alpha * t_n) + t_n * e_fac
                return float(t_n), float(gain)
            return float("inf"), float(A)

        # Overdamped regime (zeta > 1): two real negative poles -p1, -p2 with 0 < p1 < p2
        gamma = self.omega_n_ * math.sqrt(max(self.zeta_ ** 2 - 1.0, 0.0))
        p1 = alpha - gamma
        p2 = alpha + gamma
        if inv_tg < p1 - 1e-12:
            t_n = math.log((p2 - inv_tg) / (p1 - inv_tg)) / (p2 - p1)
            gain = (1.0 / (2.0 * gamma)) * (
                ((inv_tg - p1) / p1) * (1.0 - math.exp(-p1 * t_n))
                + ((p2 - inv_tg) / p2) * (1.0 - math.exp(-p2 * t_n))
            )
            return float(t_n), float(gain)
        return float("inf"), float(A)

    def estimate_power_imbalance_pu(self, rocof_hz_s: Any) -> np.ndarray:
        """Estimate active power deficit dP_L_est (pu on 100 MVA base) from initial ROCOF."""
        r0 = np.asarray(rocof_hz_s, dtype=float)
        return -2.0 * self.H_nom_ * (r0 / self.f_nominal)

    def solve_sfr_nadir(self, rocof_hz_s: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Return unclipped closed-form (f_nadir_hz, t_nadir_s) for initial ROCOF array."""
        r0 = np.asarray(rocof_hz_s, dtype=float)
        # Note: Delta_P_est = -2 * H_nom * (r0 / f_0) enters the ODE as -dP_L/(2*H_nom) = r0/f_0
        dP_est_pu = self.estimate_power_imbalance_pu(r0)
        r0_eff = -self.f_nominal * dP_est_pu / (2.0 * self.H_nom_)
        f_nadir = self.f_nominal + self.nadir_gain_s_ * r0_eff
        t_nadir = np.where(np.abs(r0_eff) > 0.0, self.t_nadir_s_, 0.0)
        return np.asarray(f_nadir, dtype=float), np.asarray(t_nadir, dtype=float)

    def _resolve_rocof_index(self, n_cols: int, columns: Optional[List[str]] = None) -> int:
        col_names = columns if columns is not None else self.feature_names_in_
        if col_names is not None and self.rocof_feature in col_names:
            return int(col_names.index(self.rocof_feature))
        canon_idx = CANONICAL_ROCOF_INDICES.get(self.rocof_feature, 0)
        return canon_idx if canon_idx < n_cols else 0

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        # Strictly zero-fit: never read y or fit any statistical parameter from X!
        self.rocof_col_idx_ = self._resolve_rocof_index(X.shape[1])
        self.model_ = "physics_sfr_closed_form"

    def predict(self, X: Any) -> np.ndarray:
        """Predict frequency nadir in Hz directly from causal initial ROCOF (zero training fit)."""
        cols = [str(c) for c in X.columns] if hasattr(X, "columns") else None
        X_proc = self._prepare_X(X, is_fit=False)
        if len(X_proc) == 0:
            return np.array([], dtype=float)
        col_idx = self._resolve_rocof_index(X_proc.shape[1], columns=cols)
        r0 = X_proc[:, col_idx]
        preds, _ = self.solve_sfr_nadir(r0)
        eff_bounds = getattr(self, "_effective_clip_bounds_", self.clip_bounds)
        if eff_bounds is not None:
            low, high = eff_bounds
            preds = np.clip(preds, low, high)
        return preds

    def _predict_raw(self, X_proc: np.ndarray) -> np.ndarray:
        col_idx = self._resolve_rocof_index(X_proc.shape[1])
        preds, _ = self.solve_sfr_nadir(X_proc[:, col_idx])
        return preds


class AnalyticalSwingNadirRegressor(BaseNadirRegressor):
    """Fitted polynomial swing surrogate on [rocof_init, freq_drop_end, freq_curvature_mean].

    Fits an L2-regularized degree-2 polynomial basis plus rational parabolic vertex proxy
    (-r_0^2 / (2 * max(|curvature|, eps))) on training data. Displayed in benchmark tables
    as "Poly Swing Surrogate" to distinguish it cleanly from the zero-fit closed-form
    ``PhysicsSFRNadirRegressor`` baseline.
    """

    def __init__(
        self,
        alpha: float = 1e-2,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=False)
        self.alpha = float(alpha)
        self.model_name = "analytical_swing"
        self.selected_indices_: Tuple[int, ...] = ()
        self.basis_scaler_: Optional[StandardScaler] = None
        self.single_target_: Optional[float] = None

    def _select_indices(self, n_cols: int) -> Tuple[int, ...]:
        if self.feature_names_in_ is not None:
            idx = [self.feature_names_in_.index(k) for k in SWING_FEATURE_NAMES if k in self.feature_names_in_]
            if len(idx) == len(SWING_FEATURE_NAMES):
                return tuple(idx)
        if n_cols >= 14:
            return SWING_CANONICAL_INDICES
        return tuple(range(min(3, n_cols)))

    def _build_swing_basis(self, X: np.ndarray) -> np.ndarray:
        sub = X[:, list(self.selected_indices_)]
        k = sub.shape[1]
        terms = [sub]
        for i in range(k):
            for j in range(i, k):
                terms.append((sub[:, i] * sub[:, j]).reshape(-1, 1))
        if k >= 3:
            r0 = sub[:, 0]
            curv = sub[:, 2]
            parabolic_vertex = -(r0 ** 2) / (2.0 * np.maximum(np.abs(curv), 0.05))
            terms.append(parabolic_vertex.reshape(-1, 1))
        return np.hstack(terms)

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        self.selected_indices_ = self._select_indices(X.shape[1])
        if len(X) == 1:
            self.single_target_ = float(y[0])
            self.model_ = self.single_target_
            return
        self.single_target_ = None
        basis = self._build_swing_basis(X)
        self.basis_scaler_ = StandardScaler()
        basis_scaled = self.basis_scaler_.fit_transform(basis)
        self.model_ = Ridge(alpha=self.alpha, fit_intercept=True, solver="auto")
        self.model_.fit(basis_scaled, y)

    def _predict_raw(self, X_proc: np.ndarray) -> np.ndarray:
        if self.single_target_ is not None:
            return np.full(len(X_proc), self.single_target_, dtype=float)
        basis = self._build_swing_basis(X_proc)
        if self.basis_scaler_ is not None:
            basis = self.basis_scaler_.transform(basis)
        return np.asarray(self.model_.predict(basis), dtype=float).ravel()


class LinearNadirRegressor(BaseNadirRegressor):
    """Ridge regression baseline with feature scaling for nadir prediction."""

    def __init__(
        self,
        alpha: float = 1e-3,
        fit_intercept: bool = True,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: bool = True,
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=scale_features)
        self.alpha = float(alpha)
        self.fit_intercept = fit_intercept
        self.model_name = "linear_ridge"

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model_ = Ridge(
            alpha=self.alpha,
            fit_intercept=self.fit_intercept,
            solver="auto",
        )
        self.model_.fit(X, y)

    @property
    def weights(self) -> Optional[np.ndarray]:
        return self.model_.coef_ if self.model_ is not None else None

    @property
    def intercept(self) -> Optional[float]:
        return float(self.model_.intercept_) if self.model_ is not None else None


class DecisionTreeNadirRegressor(BaseNadirRegressor):
    """CART decision tree regressor for nadir prediction."""

    def __init__(
        self,
        max_depth: Optional[int] = 6,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: Optional[int] = 42,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: bool = False,
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=scale_features)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.model_name = "decision_tree"

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model_ = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
        )
        self.model_.fit(X, y)


class RandomForestNadirRegressor(BaseNadirRegressor):
    """Random forest regressor for nadir prediction."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: Optional[int] = 42,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: bool = False,
        n_jobs: Optional[int] = None,
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=scale_features)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model_name = "random_forest"

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X, y)


class GradientBoostingNadirRegressor(BaseNadirRegressor):
    """Gradient boosted decision tree regressor for nadir prediction."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: Optional[int] = 42,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: bool = False,
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=scale_features)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.subsample = float(subsample)
        self.random_state = random_state
        self.model_name = "gradient_boosting"

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model_ = GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            subsample=self.subsample,
            random_state=self.random_state,
        )
        self.model_.fit(X, y)


class HistGradientBoostingNadirRegressor(BaseNadirRegressor):
    """Histogram-based gradient boosting regressor backed deterministically by scikit-learn.

    Uses ``sklearn.ensemble.HistGradientBoostingRegressor`` exclusively (avoiding the
    broken/unportable ``lightgbm`` OpenMP shared-library dependency on macOS). Exported
    also under the backward-compatible alias ``LightGBMNadirRegressor``.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.08,
        num_leaves: int = 15,
        max_depth: Optional[int] = 5,
        min_child_samples: int = 5,
        subsample: float = 1.0,
        reg_lambda: float = 1e-2,
        random_state: Optional[int] = 42,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: bool = False,
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=scale_features)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.max_depth = max_depth
        self.min_child_samples = int(min_child_samples)
        self.subsample = float(subsample)
        self.reg_lambda = float(reg_lambda)
        self.random_state = random_state
        self.model_name = "hist_gradient_boosting"
        self.backend_: str = "sklearn_hist_gbdt"
        self.single_target_: Optional[float] = None

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(X) == 1:
            self.single_target_ = float(y[0])
            self.model_ = self.single_target_
            return
        self.single_target_ = None
        eff_min_samples = max(1, min(self.min_child_samples, max(1, len(X) // 3)))

        self.backend_ = "sklearn_hist_gbdt"
        self.model_ = HistGradientBoostingRegressor(
            max_iter=self.n_estimators,
            learning_rate=self.learning_rate,
            max_leaf_nodes=max(2, self.num_leaves),
            max_depth=self.max_depth,
            min_samples_leaf=eff_min_samples,
            l2_regularization=self.reg_lambda,
            random_state=self.random_state,
        )
        self.model_.fit(X, y)

    def _predict_raw(self, X_proc: np.ndarray) -> np.ndarray:
        if self.single_target_ is not None:
            return np.full(len(X_proc), self.single_target_, dtype=float)
        return np.asarray(self.model_.predict(X_proc), dtype=float).ravel()


# Backward-compatible class alias preserving existing imports and test references
LightGBMNadirRegressor = HistGradientBoostingNadirRegressor


class MLPNadirRegressor(BaseNadirRegressor):
    """Multi-layer perceptron regressor with fold-internal feature and target scaling."""

    def __init__(
        self,
        hidden_layer_sizes: Tuple[int, ...] = (64, 32),
        alpha: float = 1e-2,
        activation: str = "relu",
        solver: str = "lbfgs",
        max_iter: int = 2000,
        random_state: Optional[int] = 42,
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: bool = True,
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=scale_features)
        self.hidden_layer_sizes = tuple(int(h) for h in hidden_layer_sizes)
        self.alpha = float(alpha)
        self.activation = str(activation)
        self.solver = str(solver)
        self.max_iter = int(max_iter)
        self.random_state = random_state
        self.model_name = "mlp_regressor"
        self.single_target_: Optional[float] = None

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(X) == 1 or float(np.var(y)) < 1e-12:
            self.single_target_ = float(np.mean(y))
            self.model_ = self.single_target_
            return
        self.single_target_ = None
        mlp = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            alpha=self.alpha,
            activation=self.activation,
            solver=self.solver,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.model_ = TransformedTargetRegressor(
            regressor=mlp,
            transformer=StandardScaler(),
        )
        self.model_.fit(X, y)

    def _predict_raw(self, X_proc: np.ndarray) -> np.ndarray:
        if self.single_target_ is not None:
            return np.full(len(X_proc), self.single_target_, dtype=float)
        return np.asarray(self.model_.predict(X_proc), dtype=float).ravel()


class SVRNadirRegressor(BaseNadirRegressor):
    """Support vector regressor (RBF kernel by default) with fold-internal feature scaling."""

    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 10.0,
        epsilon: float = 0.005,
        gamma: Union[str, float] = "scale",
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: bool = True,
    ) -> None:
        super().__init__(clip_bounds=clip_bounds, scale_features=scale_features)
        self.kernel = str(kernel)
        self.C = float(C)
        self.epsilon = float(epsilon)
        self.gamma = gamma
        self.model_name = "svr_rbf"
        self.single_target_: Optional[float] = None

    def _fit_underlying_model(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(X) == 1:
            self.single_target_ = float(y[0])
            self.model_ = self.single_target_
            return
        self.single_target_ = None
        self.model_ = SVR(
            kernel=self.kernel,
            C=self.C,
            epsilon=self.epsilon,
            gamma=self.gamma,
        )
        self.model_.fit(X, y)

    def _predict_raw(self, X_proc: np.ndarray) -> np.ndarray:
        if self.single_target_ is not None:
            return np.full(len(X_proc), self.single_target_, dtype=float)
        return np.asarray(self.model_.predict(X_proc), dtype=float).ravel()


REGRESSOR_REGISTRY: Dict[str, Type[BaseNadirRegressor]] = {
    "mean": MeanNadirRegressor,
    "constant": MeanNadirRegressor,
    "mean_baseline": MeanNadirRegressor,
    "physics_sfr": PhysicsSFRNadirRegressor,
    "sfr": PhysicsSFRNadirRegressor,
    "physics": PhysicsSFRNadirRegressor,
    "analytical": AnalyticalSwingNadirRegressor,
    "analytical_swing": AnalyticalSwingNadirRegressor,
    "swing": AnalyticalSwingNadirRegressor,
    "linear": LinearNadirRegressor,
    "ridge": LinearNadirRegressor,
    "linear_nadir": LinearNadirRegressor,
    "decision_tree": DecisionTreeNadirRegressor,
    "cart": DecisionTreeNadirRegressor,
    "dt": DecisionTreeNadirRegressor,
    "random_forest": RandomForestNadirRegressor,
    "rf": RandomForestNadirRegressor,
    "gradient_boosting": GradientBoostingNadirRegressor,
    "gbdt": GradientBoostingNadirRegressor,
    "gbr": GradientBoostingNadirRegressor,
    "hist_gbdt": HistGradientBoostingNadirRegressor,
    "hgb": HistGradientBoostingNadirRegressor,
    "hist_gradient_boosting": HistGradientBoostingNadirRegressor,
    "histgradientboosting": HistGradientBoostingNadirRegressor,
    "lightgbm": HistGradientBoostingNadirRegressor,
    "lgbm": HistGradientBoostingNadirRegressor,
    "mlp": MLPNadirRegressor,
    "mlp_regressor": MLPNadirRegressor,
    "svr": SVRNadirRegressor,
    "svr_rbf": SVRNadirRegressor,
}


def get_nadir_regressor(name: str = "gradient_boosting", **kwargs: Any) -> BaseNadirRegressor:
    """Instantiate a nadir regressor by name."""
    key = name.strip().lower()
    if key not in REGRESSOR_REGISTRY:
        raise ValueError(
            f"Unknown regressor name: '{name}'. Available models: {sorted(list(REGRESSOR_REGISTRY.keys()))}"
        )
    return REGRESSOR_REGISTRY[key](**kwargs)


class NadirRegressor:
    """Wrapper around registered nadir regression models."""

    def __init__(
        self,
        model_type: str = "gradient_boosting",
        clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5),
        scale_features: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        init_kwargs = dict(kwargs)
        if clip_bounds is not None:
            init_kwargs["clip_bounds"] = clip_bounds
        if scale_features is not None:
            init_kwargs["scale_features"] = scale_features
        self.model_ = get_nadir_regressor(model_type, **init_kwargs)

    def fit(self, X: Any, y: Any) -> NadirRegressor:
        self.model_.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.model_.predict(X)

    def evaluate(self, X: Any, y: Any) -> Dict[str, float]:
        return self.model_.evaluate(X, y)
