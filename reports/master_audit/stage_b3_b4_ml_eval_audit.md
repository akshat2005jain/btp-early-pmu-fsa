# Stage B3 + B4 + B6 Read-Only Audit Report: Features, Models, Evaluation, Statistics, Claims & ML Software Quality

- **Audit Scope**: Stage B3 (Features, Models & Training), Stage B4 (Evaluation, Statistics & Cross-Document Claims), Stage B6 (ML/Eval Software Quality, Test Coverage & Measured Profiling)
- **Repository & Commit**: `btp-early-pmu-fsa`, branch `master-audit`, commit `4418b86f0e6b7587f3d5a4e156978f59ac7a08e2`
- **Audit Mode**: Strictly read-only (zero modifications to tracked source/config/test/doc files; avoided stale gitignored `data/raw/*.npz` and `data/raw_sim/*.npz` per Stage A finding `A1`)
- **Verification Environment**: macOS ARM64, `.venv/bin/python3` (`Python 3.9.6`, `NumPy 2.0.2`, `SciPy 1.13.1`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `joblib 1.5.3`)
- **Auditor**: `b34-ml-eval`

---

## Executive Summary & Overall Status

| Audit Area | Overall Status | Headline Assessment |
|---|---|---|
| **B3 — Features, Preprocessing & Leakage Controls** | **PARTIALLY VERIFIED** | Zero train/val/test/OOD feature or target leakage confirmed across all 750 rows and 23 `.joblib` artifacts; however, clean 1.0 s feature matrix has exact rank `13/14` (`freq_drop_end == freq_drop_max`, $\kappa = 3.40 \times 10^{18}$), causing tuned Ridge (`alpha=1e-4`, lower grid boundary) to learn exploding opposing collinear weights (`||w||_2 = 0.744`) that catastrophically amplify PMU noise (`61.3 mHz` at `5 mHz`, `262.0 mHz` at `20 mHz`). |
| **B3 — Model Training, Calibration, Conformal & Artifacts** | **PARTIALLY VERIFIED** | All 10 regressors, 9 classifiers, Platt/6-knot PAVA calibration math, and finite-sample split/LW/CQR conformal math independently recomputed and verified to 4 decimal places. **Confirmed `A4` & deepened**: `best_regressor.joblib` saves `mlp` (by 0.22 mHz on `N=70` val), `best_classifier.joblib` and `calibrated_*.joblib` silently override `--calibration platt` to save `isotonic` (`calibrated_gb_iso`), contradicting the paper's recommended `Calibrated Ridge (Platt)`. |
| **B4 — Independent Metric & Statistical Recomputation** | **PARTIALLY VERIFIED** | Core ID/OOD regression, classification, sign-flip permutation + Holm tests, Clopper-Pearson/Bayes validation thresholds, split conformal coverage/widths, grouped CV 95% t-CIs, detection-delay sweep, rating-basis sensitivity, and reserve-adequacy sweep all match tracked CSVs exactly. **HOWEVER, three major evaluation-protocol bugs were uncovered**: **(1) SHOWSTOPPER `F-B4-01`**: `grouped_cv.py` omits `TransformedTargetRegressor` on MLP, **fabricating the centerpiece "MLP LOGO collapse (`52.5 mHz`, `R²=0.5806`, `245.5 mHz` worst bus)"** — actual `MLPNadirRegressor` achieves `6.7 mHz` LOGO (`R²=0.9983`, beating all tree ensembles!) and `2.9 mHz` LORO (beating Ridge `3.3 mHz`); **(2) `F-B4-02`**: `noise_stress.py` omits `alpha=1e-4`, so `"clean_mismatched"` Ridge (`20.9 mHz`) does not test shipped `linear.joblib` (`262.0 mHz`); **(3) `F-B4-03`**: `sensitivity.py` mixes 218-train tuned models at `T_obs=1.0 s` with 148-train default models at `{0.5, 1.5, 2.0} s` (creating a fake V-dip at `1.0 s`) AND writes GBDT classification metrics into `window_sensitivity_ridge*.csv`. |
| **B4 — Latency Honesty & Cross-Document Claim Audit** | **NOT VERIFIED** | Confirmed `A2` (`cpu_brand = "unknown"`, 100% root-caused to empty `platform.processor()` on Windows + non-empty regex in `build_summary.py`) and `A3–A8`. Uncovered **18+ additional cross-document, template, table, and figure-caption defects** across `README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, `scripts/generate_project_guide.py`, `results/evaluation_report.md`, `CITATION.cff`, and `scripts/generate_figures.py` — including stale pre-PR-#4 text (`3.1–4.1 mHz`, `zero valve clipping`, `564 -> 272 -> 0`, `1–9` bin counts), wrong hyperparameter (`lr=0.05` vs `0.08`), false lower bound (`>= 98.5%` for 25 fps when F1 is `97.67%`/`98.31%`), mixed main-vs-reserve tables (`8.7/20.1`, `3.2/5.7`, `4.2/5.1`), reversed feature ranks, mislabeled `Ridge + Calibrated GBDT (Platt)` latency variant, and unprofiled LW-Conformal overhead (`4.16 ms` measured). |
| **B6 — Software Quality, Tests & Measured Profiling** | **PARTIALLY VERIFIED** | Clean package modularization and valid `source_tree_sha256` match (`59661b6fa...`), but found stale-`raw_sim` preference bug in `build_summary.py` (linked to `A1`, costing `3.64 s` = 43% of `build_summary` runtime), redundant 24× `joblib.load()` (`3.24 s`), duplicate `ExperimentPipeline` vs `scripts/run_all.py`, 10 silent `except Exception: pass` blocks, dead code, ~3.6 MB duplicated `.joblib` files, and 10 concrete test-coverage gaps (including why `test_doc_consistency.py`'s flat numeric-token set missed hardcoded stale numbers). |

### Finding Count Summary

| Category | High | Medium | Low | Total |
|---|---:|---:|---:|---:|
| **B3 — Features, Models & Training** (`F-B3-01`..`F-B3-06`) | 2 | 2 | 2 | **6** |
| **B4 — Evaluation, Statistics & Claims** (`F-B4-01`..`F-B4-14`) | 4 | 6 | 4 | **14** |
| **B6 — Software Quality, Tests & Profiling** (`F-B6-01`..`F-B6-07`) | 1 | 3 | 3 | **7** |
| **Total** | **7** | **11** | **9** | **27** |

---

## Part 1: Stage B3 — Features, Models & Training Audit

### 1.1 Verification Matrix (Stage B3 Checks)

| Check ID | Audit Item | Status | Evidence & Concise Reason |
|---|---|---|---|
| **B3-C1** | Canonical 14 feature definitions, units, causal slicing `[t0, t0+T_obs]`, zero NaN/Inf | **VERIFIED** | `src/pmu_fsa/features/extractor.py` + `data/processed/features.npz` (`(750, 14)`, 0 NaN/Inf). Units match `results/tables/canonical_features.csv` (`Hz/s`, `Hz`, `Hz*s`, `deg`, `Hz/s^2`). |
| **B3-C2** | Partition sizes, class balance & zero feature/target leakage across splits | **VERIFIED** | `features.npz` verified: `train=148` (71/77), `val=70` (34/36), `test=52` (21/31), `ood_test=480` (`ood_res=180`, `ood_load=180`, `ood_combined=120`; 203/277). All scalers fitted strictly on `train (148)` (during val tuning & split conformal) or `train+val (218)` (final refit); `test (52)` and `ood_test (480)` never touched in fit/cal/tune. |
| **B3-C3** | Feature numerical stability, rank & collinearity | **PARTIALLY VERIFIED** | Matrix rank is **`13/14`** on clean `T_obs=1.0 s` because `max |freq_drop_end - freq_drop_max| == 0.0` identically across all 750 rows; standardized condition number $\kappa = 3.395 \times 10^{18}$; 29 pairs have $|r| > 0.95$. Causes Ridge `alpha=1e-4` weight explosion (`F-B3-01`). |
| **B3-C4** | Regressor suite (10 models): objectives, matched `train->val` tuning, seeds, clipping | **PARTIALLY VERIFIED** | All 10 regressors (`mean`, `physics_sfr`, `analytical`, `linear`, `dt`, `rf`, `gbdt`, `lgbm`, `mlp`, `svr`) verified in `regressors.py` and `train_models.py`; however, 4 models hit tuning-grid boundaries (`F-B3-03`) and default params in `regressors.py` diverge slightly from `"default"` grid entries in `train_models.py` (`F-B3-05`). |
| **B3-C5** | Classifier suite (9 models) & calibration math (5-fold OOF Platt, pooled 6-knot PAVA Isotonic, Brier, ECE) | **VERIFIED** | Independently verified `CalibratedGBDTClassifier` & `CalibratedRidgeClassifier` (`calibrated_gb.py`), 5-fold stratified OOF scores (`N_cal=218`), Platt `LogisticRegression(C=1e3)` (`A=74.5693` Ridge, `A=71.9546` GBDT), 6-knot pooled PAVA isotonic (`fallback_used_=False`), Brier, and 10-bin ECE. Minor nuance: `C=1e3` L2 penalty on unstandardized Hz scores slightly under-steepens Ridge Platt (`F-B3-06`). |
| **B3-C6** | Conformal prediction math (Split, Locally-Weighted Split, CQR, finite-sample quantile) | **PARTIALLY VERIFIED** | Exact order statistic $k = \lceil (70+1)(1-0.05) \rceil = 68$, finite-sample guarantee $68/71 = 95.7746\%$, train-only `StandardScaler`/5-NN/$\gamma$ selection verified against `models/conformal_diagnostics.json` (`0.0000` max diff). Caveats: `gamma=2.0` hits upper grid boundary (`F-B3-03`), and `val (N=70)` is reused for hyperparameter tuning before conformal calibration (`F-B3-04`). |
| **B3-C7** | Saved `.joblib` artifact provenance & `best_regressor` / `best_classifier` selection (`A4`) | **NOT VERIFIED** | All 23 `.joblib` files inspected: `best_regressor.joblib` is `mlp` (not `linear`), `best_classifier.joblib` is `calibrated_gb_iso` (not `calibrated_ridge_platt`), and `calibrated_gb.joblib` / `calibrated_ridge.joblib` silently override `--calibration platt` to save `isotonic` (`F-B3-02`). |

---

### 1.2 Independent Collinearity & Model Weight Verification

Direct inspection of `data/processed/features.npz` (`X`: `(750, 14)`, `train`: `148`, `train+val`: `218`) and `models/linear.joblib`:
- **Exact Rank Deficiency**: Across all 750 clean `T_obs=1.0 s` scenarios, `max(|freq_drop_end - freq_drop_max|) == 0.000000 Hz` because frequency decreases monotonically over `[1.0, 2.0] s`. Thus `rank(X_train) = 13/14`.
- **Extreme Collinearity**: Standardized feature correlation eigenvalues begin at `[0.0, 0.0, 1.0e-6, 4.0e-6, 2.62e-3, ...]`, yielding standardized condition number $\kappa(X_{\text{std}}) = 3.395 \times 10^{18}$. Twenty-nine feature pairs have $|r| > 0.95$, notably:
  - `(rocof_init, rocof_peak_neg)`: $r = 0.999821$
  - `(freq_drop_end, freq_dev_integral)`: $r = 0.999584$
  - `(freq_drop_end, freq_drop_max)`: $r = 1.000000$
- **Effect on Shipped `models/linear.joblib` (`Ridge(alpha=1e-4)`) vs `Ridge(alpha=0.1)`**:
  - Shipped `linear.joblib` (`alpha=1e-4`, lower boundary of grid) learns massive opposing standardized weights: `rocof_init = -0.38885`, `rocof_peak_neg = +0.43296`, `freq_dev_integral = -0.33446`, total weight norm $\|w\|_2 = 0.74404$. Under `5 mHz` C37.118 noise, `rocof_peak_neg` picks up the extreme negative 5-pt noise excursion relative to 6-pt OLS `rocof_init`, injecting systematic negative bias (`-60.7 mHz`, MAE `61.3 mHz` at `5 mHz` noise; `-261.9 mHz` bias, `262.0 mHz` MAE, $R^2 = -0.6724$ at `20 mHz` noise).
  - By contrast, `Ridge(alpha=0.1)` shrinks $\|w\|_2$ by **6.1×** to `0.12201` with physically monotonic positive weights on frequency/ROCOF features, sacrificing only `0.4 mHz` on clean ID (`3.4` vs `3.0 mHz`) while cutting `5 mHz` noisy MAE by **12.5×** (`4.9` vs `61.3 mHz`) and `20 mHz` noisy MAE by **12.5×** (`20.9` vs `262.0 mHz`).

---

### 1.3 Detailed B3 Findings

#### `F-B3-01` — Severe Collinearity Weight Explosion in Shipped `linear.joblib` (`alpha=1e-4`) Causes Noise Blow-Up
- **Severity**: **High** | **Status**: **VERIFIED** (independently reproduced from `features.npz` + `linear.joblib`)
- **Location**: `scripts/train_models.py` (Ridge alpha grid `(1e-4..5.0)`), `src/pmu_fsa/features/extractor.py:420-480`, `models/linear.joblib`, `results/tables/measurement_noise_ridge.csv`
- **Root Cause**: Clean `T_obs=1.0 s` features have rank `13/14` (`freq_drop_end == freq_drop_max`) and $r = 0.9998$ between `rocof_init` and `rocof_peak_neg`. Tuning strictly on noiseless `val (N=70)` drives Ridge to the lower grid boundary `alpha=1e-4`, cancelling collinear features with large opposing weights (`-0.389` vs `+0.433`).
- **Impact**: The shipped `models/linear.joblib` (and `calibrated_ridge_{platt,iso}.joblib`) is fragile to realistic `5 mHz` IEEE C37.118 PMU noise (`61.3 mHz` MAE, `F1=0.9062`) unless retrained under matched noise or stronger regularization (`alpha >= 0.01–0.1`). Moreover, `measurement_noise_matched.csv` masks this by omitting `1e-4` from its alpha grid (`F-B4-02`).
- **Recommended Fix**: Either (a) drop the redundant feature or apply collinearity-aware regularization floor (e.g., `alpha >= 1e-2` or noise-regularized training for deployment), and (b) explicitly document that shipped `linear.joblib` (`alpha=1e-4`) is clean-tuned whereas deployment requires matched-noise or `alpha >= 0.1` regularization.

#### `F-B3-02` — Saved `best_regressor.joblib`, `best_classifier.joblib`, and `calibrated_*.joblib` Contradict Paper Recommendation & CLI Flag (`A4` Confirmed & Deepened)
- **Severity**: **High** | **Status**: **VERIFIED** (inspected all 23 `.joblib` files & `training_metrics.json`)
- **Location**: `scripts/train_models.py:1396-1407, 1544-1579`, `models/{best_regressor,best_classifier,calibrated_gb,calibrated_ridge}.joblib`, `models/training_metrics.json:2097-2098`
- **Evidence**:
  - `best_regressor.joblib` = `MLPNadirRegressor` (`val MAE = 0.00333 Hz` vs `linear` `0.00355 Hz`, a `0.22 mHz` single-split difference on `N=70`), despite the paper recommending `Ridge` and claiming MLP collapses on LOGO.
  - `best_classifier.joblib` = `CalibratedGBDTClassifier(isotonic)` (`val Brier = 0.0036` vs `calibrated_ridge_iso` `0.0047`, `calibrated_ridge_platt` `0.0048`), despite `calibrated_gb_iso` missing `1/31` ID and `10/277` OOD insecure events at $\tau=0.50$ and contradicting the paper's recommended `Calibrated Ridge (Platt)`.
  - When `--model-type all` is passed with default `--calibration platt`, lines `1396-1407` and `1544-1555` compare Platt vs Isotonic on `val` Brier and silently overwrite `calibrated_gb.joblib` and `calibrated_ridge.joblib` with `isotonic` (`training_metrics.json` records `"calibration_method": "platt"` alongside `"effective_calibration_method": "isotonic"`).
  - Downstream `evaluate_all.py:767,825` then prints `Validation-Selected mlp` in report headings above tables containing `linear` (Ridge), and `evaluate_all.py:871` loads `calibrated_gb.joblib` (`isotonic`) and benchmarks it under the label `"Ridge + Calibrated GBDT (Platt)"` (`F-B4-06`).
- **Root Cause**: Single-split `N=70` validation argmin selection overrides structural CV / safety-oriented model recommendation, and alias files (`calibrated_gb.joblib`, `best_*.joblib`) silently mutate away from CLI-specified calibration method.
- **Impact**: Any downstream user or script loading `models/best_regressor.joblib` or `models/best_classifier.joblib` gets `mlp` and `calibrated_gb_iso` — NOT the paper's recommended `Calibrated Ridge (Platt)`.
- **Recommended Fix**: Decouple diagnostic `val_best_*` metadata from the deployed/recommended artifacts, respect `--calibration` literally when saving `calibrated_*.joblib` (or drop ambiguous alias files), and align `best_regressor.joblib` / `best_classifier.joblib` with the documented selection criterion (grouped CV + OOD + safety).

#### `F-B3-03` — Five Tuned Hyperparameters Hit Grid Boundaries
- **Severity**: **Medium** | **Status**: **VERIFIED** (`results/tables/hyperparameter_tuning.csv`, `models/conformal_diagnostics.json`)
- **Location**: `scripts/train_models.py` tuning grids; `src/pmu_fsa/models/conformal.py` (`gamma` grid `(0.10, 0.25, 0.50, 1.00, 1.50, 2.00)`)
- **Evidence**:
  1. `linear` (Ridge): `alpha = 1e-4` (lower bound of `(1e-4..5.0)`).
  2. `logistic_clf`: `C = 100.0` (upper bound).
  3. `mlp`: `alpha = 0.01` (upper bound of `(1e-4, 1e-3, 1e-2)`).
  4. `svr`: `epsilon = 0.001` (lower bound).
  5. `LocallyWeightedSplitConformalPredictor`: `gamma = 2.0` (upper bound) for BOTH Ridge and GBDT, with OOF scale NLL still strictly decreasing at `gamma = 2.0`.
- **Impact**: Constrained search boundaries may leave optimum outside the grid (especially `gamma > 2.0` for locally-weighted conformal scaling and `alpha > 0.01` for MLP regularization).
- **Recommended Fix**: Widen upper bounds (`gamma` up to `5.0`, `mlp alpha` up to `1.0`, `logistic C` up to `1000.0`) or document explicit intentional regularization floors (e.g., Ridge `alpha`).

#### `F-B3-04` — Reuse of `val (N=70)` Across Tuning, Selection, Split Conformal & Pooled Calibration
- **Severity**: **Medium** | **Status**: **VERIFIED** (`scripts/train_models.py:1340-1580`)
- **Location**: `scripts/train_models.py`, `src/pmu_fsa/models/calibrated_gb.py`
- **Root Cause**: The same `val` partition (`N=70`) is used sequentially for: (1) hyperparameter selection (`train -> val`), (2) `best_*` model selection, (3) Split Conformal calibration (`N_cal=70`, holding `split_base_model_` fixed on `train=148`), and (4) pooled `train+val (N=218)` refit + 5-fold OOF Platt/Isotonic calibration + OOF safety threshold selection.
- **Impact**: Zero leakage from `test (52)` or `ood_test (480)` occurs, so held-out test metrics remain strictly valid. However, strictly speaking, finite-sample exchangeability of split conformal residuals on `val (70)` is mildly affected by post-selection conditioning (because hyperparameters were chosen on `val` before calibrating residuals on `val`). Empirical ID coverage remains valid (`96.2%` LW-Ridge, `100.0%` unweighted). Also note `Calibrated*Classifier.predict_proba()` uses `base_model` (218-sample refit) while `predict_nadir_intervals()` uses `split_base_model_` (148-sample fit), so point predictions and interval centers come from slightly different models.
- **Recommended Fix**: State the post-selection caveat transparently in Section IV/V-D, and document that interval centers use the `train`-only `split_base_model_` (`N=148`) whereas point estimates/probabilities use the refitted `train+val` (`N=218`) model.

#### `F-B3-05` — Minor Default-Hyperparameter Drift & Unused Parameter in `regressors.py`
- **Severity**: **Low** | **Status**: **VERIFIED**
- **Location**: `src/pmu_fsa/models/regressors.py:621` (`HistGradientBoostingNadirRegressor.__init__`), `regressors.py` defaults vs `scripts/train_models.py` default-grid metadata
- **Evidence**:
  - `HistGradientBoostingNadirRegressor` accepts `subsample: float = 0.85` in `__init__` and stores it, but `sklearn.ensemble.HistGradientBoostingRegressor` does not support `subsample`, so the argument is silently ignored.
  - Default parameters in `regressors.py` (`LinearNadirRegressor(alpha=1e-3)`, `DecisionTreeNadirRegressor(max_depth=6)`) differ from the `"Default_Params"` baseline reported in `train_models.py` / `hyperparameter_tuning.csv` (`linear alpha=1e-2`, `dt max_depth=5`).
- **Recommended Fix**: Remove/deprecate unused `subsample` parameter in `HistGradientBoostingNadirRegressor` and unify default-parameter dicts in one shared constant.

#### `F-B3-06` — Platt Scaling Applies L2 Penalty (`C=1e3`) to Unstandardized Hz Scores
- **Severity**: **Low** | **Status**: **VERIFIED** (`src/pmu_fsa/models/calibrated_gb.py:616`)
- **Location**: `src/pmu_fsa/models/calibrated_gb.py:616`
- **Evidence**: `LogisticRegression(C=1e3)` fits $\sigma(a \hat{f} + b)$ on raw $\hat{f} \approx 49.5\text{ Hz}$ where Ridge's transition width around `49.50 Hz` is `~3 mHz` (true sharp slope $a \gg 100$). The `0.0005 * a^2` L2 penalty caps learned `platt_a = 74.5693` (`-b/a = 49.4963 Hz`), causing mild under-confidence near `49.50 Hz` (Ridge Platt ID Brier `0.0069`, ECE `0.0291` vs PAVA Isotonic ID Brier `0.0000`, ECE `0.0000`).
- **Impact**: Explains why Ridge Isotonic achieves strictly better Brier/ECE than Ridge Platt on both ID and OOD (`0.0038` vs `0.0105` OOD Brier), while Ridge Platt remains smoother for continuous threshold sweeping ($\tau=0.66$).
- **Recommended Fix**: Center/standardize raw scores `(score - threshold_hz) / scale` before fitting Platt logistic regression (or document the `C=1e3` smoothing effect explicitly).

---

## Part 2: Stage B4 — Evaluation, Statistics & Cross-Document Claims Audit

### 2.1 Verification Matrix (Stage B4 Checks)

| Check ID | Audit Item | Status | Evidence & Concise Reason |
|---|---|---|---|
| **B4-C1** | ID (`N=52`) & OOD (`N=480`) regression metrics (10 models) & bootstrap CIs | **VERIFIED** | Independently recomputed from `features.npz` + `models/*.joblib`; 100% exact match to `nadir_regression.csv`, `ood_model_comparison.csv`, and `summary.json` (max diff `< 1e-4`). |
| **B4-C2** | ID & OOD classification metrics (9 models: F1, Brier, ECE, missed/FA) | **VERIFIED** | Independently recomputed from `features.npz` + `models/*.joblib`; 100% exact match to `security_classification.csv` and `calibration_comparison.csv`. |
| **B4-C3** | Paired sign-flip permutation + Holm–Bonferroni tests (ID Reg, OOD Reg, ID Clf) | **VERIFIED** | Recomputed via `statistical_tests.py` (`seed=42`, `5000` sign-flips, `2000` bootstrap); 100% match to all 3 CSVs. Methodological caveat noted: resampling treats individual Cartesian-grid scenarios as exchangeable units (`F-B4-13`). |
| **B4-C4** | Validation-only safety threshold $\tau$, Clopper-Pearson 95% upper bound (`2.62%`), Bayes thresholds | **VERIFIED** | Recomputed OOF (`N=218`, `113` insecure) and locked ID/OOD evaluations; 100% exact match to `threshold_selection_validation.csv`. Zero test/OOD leakage verified. |
| **B4-C5** | Conformal prediction coverage, widths & near-`49.50±0.10 Hz` coverage (5 predictors × 5 regimes) | **VERIFIED** | Recomputed from saved models & `conformal_diagnostics.json`; 100% exact match to `uncertainty_coverage.csv`. |
| **B4-C6** | Grouped CV (`LOGO`/`LOLO`/`LORO`): 95% t-CIs vs folds **and model parity** | **NOT VERIFIED** | All 95% t-CIs mathematically match `grouped_cv_folds.csv`. **HOWEVER, `grouped_cv.py` omits `TransformedTargetRegressor` on MLP (`F-B4-01`)**, fabricating the entire "MLP LOGO collapse (`52.5 mHz`, `R²=0.5806`)" claim, and drops tuned hyperparams for 5 other models while leaking single-split `train->val` hyperparams into outer CV for non-Ridge models. |
| **B4-C7** | Matched-noise vs clean-mismatched 5-trial MC PMU study | **PARTIALLY VERIFIED** | Table math is internally consistent and reproducible, **but `RIDGE_NOISE_ALPHA_GRID` omits `1e-4` (`F-B4-02`)**, so `"clean_mismatched"` Ridge (`alpha=0.1`, `20.9 mHz`) differs by **12.5×** from shipped `linear.joblib` (`alpha=1e-4`, `262.0 mHz`). |
| **B4-C8** | Observation-window sensitivity (`0.5, 1.0, 1.5, 2.0 s`) | **NOT VERIFIED** | Two bugs (`F-B4-03`): (1) `T_obs=1.0 s` uses 218-train tuned models (`calibrated_gb_iso`) while `{0.5, 1.5, 2.0} s` use 148-train defaults (`calibrated_gb_platt`), creating artificial V-dips at `1.0 s`; (2) `window_sensitivity_ridge*.csv` copies GBDT classification metrics (`f1`, `ece`, `brier`, `missed`) into the Ridge table. |
| **B4-C9** | Detection-delay sweep (`0–200 ms`), pre-event 1 s baseline & delay-augmented Ridge | **VERIFIED** | All values in Paper Section VII-B, Slide 16, README, and Guide match `detection_delay_sweep.csv` (`0` exclusions, min lead `0.8727 s` ID / `0.7400 s` OOD, `272.4 -> 164.1 -> 4.2 mHz`, `26/31` & `141/277` missed -> `1` & `5`). |
| **B4-C10** | Rating-basis sensitivity (`MVA` vs `sqrt(S^2 - Q0^2)` MW capability) | **VERIFIED** | `rating_basis_sensitivity.csv` matches Paper Section VIII-A item 8 exactly (`272 -> 351` sat, `0 -> 17` non-arrest at `1.10x`, `0` other loads, `6` total / `2` ID label flips, `2.3033 Hz` max deepening). |
| **B4-C11** | Reserve-adequacy 4-margin sweep (`10%`, `15%`, `20%`, nameplate-only) | **PARTIALLY VERIFIED** | Sweep physics & crossover (`2.51x` at `10%` vs `0.38x` at `20%`) verified. **However**, `run_reserve_study.py` slices `X[tr | va]` (interleaved order) vs `train_models.py` `concat([train, val])`, causing `20%` RF (`8.3/20.1` vs `8.7/20.7 mHz`) and MLP (`2.7/5.7` vs `3.2/5.8 mHz`) to diverge from main tables (`F-B4-04`), and docs cross-wire the two tables (`F-B4-07`). |
| **B4-C12** | Root cause of `A2` (`cpu_brand = "unknown"`) & latency benchmarking honesty | **NOT VERIFIED** | `A2` root-caused 100% (`F-B4-05`). Desktop Python disclaimer is honest, **but** `latency_model_comparison.csv` mislabels `Ridge + Calibrated GBDT (Isotonic)` as `"Ridge + Calibrated GBDT (Platt)"`, never benchmarks pure `Calibrated Ridge (Platt)`, omits LW-Conformal interval cost (`4.16 ms`), and `README`/`Paper` quote `0.90 ms` (GBDT+GBDT) next to Ridge (`F-B4-06`). |
| **B4-C13** | Exhaustive claim-by-claim audit across all 4 rendered docs, `evaluation_report.md`, `CONTRIBUTIONS.md`, `CITATION.cff`, and 17 figures | **NOT VERIFIED** | Confirmed `A2–A8` plus 18+ additional numeric, rounding, ranking, template, and figure-caption contradictions (`F-B4-07` through `F-B4-14`). |

---

### 2.2 Detailed B4 Findings

#### `F-B4-01` [SHOWSTOPPER] — `grouped_cv.py` Omits `TransformedTargetRegressor` on MLP, Fabricating the Headline "MLP LOGO Collapse" Claim
- **Severity**: **High (Critical Scientific Defect)** | **Status**: **VERIFIED** (independently proven via side-by-side execution on `data/processed/features.npz`)
- **Location**: `src/pmu_fsa/evaluation/grouped_cv.py:250-265` vs `src/pmu_fsa/models/regressors.py:725-765`; propagated into `results/tables/grouped_cv_{summary,folds}.csv`, `results/figures/fig16_grouped_cv_generalization.png`, `README.md` (L11, L58), `docs/IEEE_BTP_Research_Paper.md` (Abstract L11, Sec V-B L198, Table IV L206, Conclusion L336), `docs/BTP_Final_Presentation.html` (Slides 10, 12, 20), and `scripts/generate_project_guide.py` (Sec 1.2, 5.1, 5.3, Q1).
- **Root Cause**:
  1. In `regressors.py`, `MLPNadirRegressor` wraps `MLPRegressor(solver="lbfgs")` inside **`TransformedTargetRegressor(transformer=StandardScaler())`** (standardizing target $y \approx 49.5\text{ Hz}$ to $\mu=0, \sigma=1$) plus physical `clip_bounds=(45.0, 50.5)`.
  2. In `grouped_cv.py:250-265`, `_build_regressor("mlp")` bypasses `MLPNadirRegressor` and constructs a raw `Pipeline([StandardScaler(), MLPRegressor(solver="lbfgs", ...)])` directly on unscaled $y \approx 49.5\text{ Hz}$. Fitting L-BFGS with L2 decay `alpha=0.01` to uncentered targets near `50.0` causes severe ill-conditioning, premature stopping, and wild extrapolation on held-out `G39` — AND makes the result highly OS/BLAS-dependent (`52.5 mHz` on Windows x86 vs `30.7 mHz` on macOS ARM64).
  3. Additionally, `grouped_cv.py` drops tuned hyperparameters for `lgbm`/`lgbm_clf` (`num_leaves`, `min_child_samples`), `dt`/`rf`/`rf_clf` (`min_samples_leaf`), `logistic_clf` (`class_weight`), and `analytical` (`alpha`), AND passes `train->val`-selected hyperparameters (selected inside the 270 ID scenarios) into outer LOGO/LOLO/LORO folds for all non-Ridge models (mild hyperparameter leakage; only Ridge uses `nested_tune_ridge_alpha`).
- **Independent Quantitative Proof** (exact `features.npz` ID `N=270`, `seed=42`, same folds as `grouped_cv.py`):

| MLP Config | Scheme | Tracked CSV (Windows raw `Pipeline`) | Recomputed macOS raw `Pipeline` (`grouped_cv.py` bug) | **Actual `MLPNadirRegressor` (with `TransformedTargetRegressor`)** | Ridge (`linear`, nested alpha) | GBDT (`gbdt`) |
|---|---|---:|---:|---:|---:|---:|
| `(64, 64), α=0.01` | **LOGO** | `52.5 mHz` (worst `245.5` @ G39, $R^2=0.5806$) | `30.7 mHz` (worst `145.8` @ G39, $R^2=0.7720$) | **`6.7 mHz` (worst `20.4` @ G39, $R^2=0.9983$)** | `4.3 mHz` (`14.4`, $R^2=0.9993$) | `11.6 mHz` (`42.6`) |
| `(64, 64), α=0.01` | **LOLO** | `32.8 mHz` (worst `48.3` @ 0.70, $R^2=0.9250$) | `27.2 mHz` (worst `43.8` @ 1.0, $R^2=0.9683$) | **`9.2 mHz` (worst `13.5` @ 1.0, $R^2=0.9972$)** | `4.4 mHz` (`6.2`, $R^2=0.9994$) | `22.0 mHz` (`42.3`) |
| `(64, 64), α=0.01` | **LORO** | `9.0 mHz` (worst `12.2` @ 0.30, $R^2=0.9953$) | `10.4 mHz` (worst `12.2` @ 0.30, $R^2=0.9966$) | **`2.9 mHz` (worst `3.4` @ 0.10, $R^2=0.9997$)** | `3.3 mHz` (`4.2`, $R^2=0.9997$) | `8.8 mHz` (`11.9`) |
| `(64, 32), α=0.01` | **LOGO** | — | `46.8 mHz` (worst `257.0` @ G39, $R^2=0.8020$) | **`7.2 mHz` (worst `24.4` @ G39, $R^2=0.9980$)** | `4.3 mHz` | `11.6 mHz` |
| `(64, 32), α=0.01` | **LOLO** | — | `46.5 mHz` (worst `99.0` @ 1.0, $R^2=0.8334$) | **`13.9 mHz` (worst `26.6` @ 1.0, $R^2=0.9909$)** | `4.4 mHz` | `22.0 mHz` |
| `(64, 32), α=0.01` | **LORO** | — | `9.4 mHz` (worst `16.5` @ 0.30, $R^2=0.9958$) | **`2.9 mHz` (worst `3.8` @ 0.30, $R^2=0.9997$)** | `3.3 mHz` | `8.8 mHz` |

- **Impact**: **Invalidates one of the paper's headline claims.** The actual `MLPNadirRegressor` does **NOT** collapse under LOGO (`6.7 mHz`, $R^2=0.9983$, outperforming every tree ensemble `11.6–14.4 mHz` and SVR `19.6 mHz`!), outperforms every tree ensemble on LOLO (`9.2` vs `22.0–30.3 mHz`), and slightly edges Ridge on LORO (`2.9` vs `3.3 mHz`). Crucially, **Ridge STILL leads LOGO (`4.3` vs `6.7 mHz`, worst `14.4` vs `20.4 mHz`) and LOLO (`4.4` vs `9.2 mHz`, worst `6.2` vs `13.5 mHz`)** while being linear, deterministic across OS/BLAS, and 100× simpler — so the core physical thesis (smooth global models beat axis-aligned trees under ample reserve, and Ridge achieves the strongest/most robust generalization without MLP complexity) remains true, but the "MLP LOGO collapse (`52.5 mHz` / `245.5 mHz` / `R²=0.58`)" narrative MUST be corrected after fixing `grouped_cv.py`.
- **Recommended Fix**: Replace manual sklearn pipeline construction in `grouped_cv.py:_build_regressor()` with the exact model classes from `pmu_fsa.models.regressors` (`MLPNadirRegressor`, `HistGradientBoostingNadirRegressor`, etc.) passing all tuned parameters (or better, nested inner-CV tuning inside each outer fold), regenerate `grouped_cv_{summary,folds}.csv`, `fig16`, `summary.json`, and update all 4 rendered documents to reflect true `MLPNadirRegressor` LOGO/LOLO/LORO performance.

#### `F-B4-02` — Matched-Noise Study's `"clean_mismatched"` Ridge (`alpha=0.1`) Does Not Evaluate Shipped `linear.joblib` (`alpha=1e-4`)
- **Severity**: **High** | **Status**: **VERIFIED** (`src/pmu_fsa/evaluation/noise_stress.py:37`, `results/tables/measurement_noise_{matched,ridge}.csv`)
- **Location**: `src/pmu_fsa/evaluation/noise_stress.py:37` (`RIDGE_NOISE_ALPHA_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)`)
- **Root Cause**: `RIDGE_NOISE_ALPHA_GRID` omits `1e-4` (which `train_models.py` selects for `models/linear.joblib`). Consequently, `run_matched_vs_mismatched()` selects `alpha=0.1` for `"clean_mismatched"` Ridge (`3.4 -> 4.9 -> 9.3 -> 20.9 mHz` ID at `0/5/10/20 mHz` noise), whereas `measurement_noise_ridge.csv` evaluates the shipped `linear.joblib` (`alpha=1e-4`), which yields `3.0 -> 61.3 -> 120.9 -> 262.0 mHz` (`R²=-0.6724`).
- **Impact**: In `measurement_noise_matched.csv`, `0 mHz` Ridge ID MAE is `3.4 mHz` (not `3.0 mHz` from Table II), and the `"clean_mismatched"` curve (`4.9 mHz` at `5 mHz`, `20.9 mHz` at `20 mHz`) understates the actual clean-trained shipped model's noise sensitivity by **12.5×**! Although Paper Section VII-A (`L273`) parenthetically mentions `262.0 mHz` for `alpha=1e-4`, Table VIII and `fig11_pmu_noise_robustness.png` display `alpha=0.1` as `"Ridge — Clean-Trained Mismatch"` without stating that it uses a 1,000× larger `alpha` than the headline model.
- **Recommended Fix**: Either include `1e-4` in `RIDGE_NOISE_ALPHA_GRID` (or evaluate the shipped `linear.joblib` directly as `"clean_mismatched"`), OR upgrade the headline Ridge regularization floor to `alpha >= 1e-2–0.1` so Table II, Table VIII, `measurement_noise_ridge.csv`, and `fig11` evaluate the same model.

#### `F-B4-03` — Observation-Window Sensitivity Protocol Inconsistency & GBDT Classification Metrics Copied into `window_sensitivity_ridge*.csv`
- **Severity**: **High** | **Status**: **VERIFIED** (recomputed all 4 windows under both protocols in `task-81` + inspected CSVs)
- **Location**: `scripts/evaluate_all.py:609-645`, `src/pmu_fsa/evaluation/sensitivity.py`, `results/tables/window_sensitivity{_ood,_ridge,_ridge_ood}.csv`, `results/figures/fig09_window_sensitivity.png`
- **Root Cause & Exact Evidence**:
  1. **Training-protocol inconsistency across windows**: In `evaluate_all.py:609-645`, `T_obs=1.0 s` reuses pre-saved models fitted on **`train+val (N=218)`** with tuned hyperparameters (`gbdt` 200 trees, `linear alpha=1e-4`, `calibrated_gb_iso` Isotonic), whereas `T_obs in {0.5, 1.5, 2.0} s` fit fresh DEFAULT models strictly on **`train (N=148)`** (`gbdt` 100 trees, `linear alpha=1e-3`, `CalibratedGBDTClassifier(method="platt", fit_full_after_cal=False)`).
  2. **Quantified distortion**:

| `T_obs` | Reported GBDT OOD (mixed!) | Consistent GBDT OOD (`148`, 100t) | Consistent GBDT OOD (`218`, 200t) | Reported Ridge ID (mixed!) | Consistent Ridge ID (`218`, `1e-4`) | Reported GBDT ID ECE (mixed!) |
|---|---:|---:|---:|---:|---:|---:|
| `0.5 s` | `21.8 mHz` | `21.76 mHz` | `19.63 mHz` | `6.3 mHz` | `5.93 mHz` | `0.0458` (Platt, 148) |
| `1.0 s` | **`17.2 mHz` (fake V-dip!)** | `20.06 mHz` | `17.19 mHz` | `3.0 mHz` | `2.95 mHz` | **`0.0161` (Iso, 218 — fake dip!)** |
| `1.5 s` | `19.6 mHz` | `19.57 mHz` | **`15.39 mHz`** | `3.0 mHz` | `2.91 mHz` | `0.0445` (Platt, 148) |
| `2.0 s` | `18.7 mHz` | **`18.71 mHz`** | `15.56 mHz` | `2.6 mHz` | `2.22 mHz` | `0.0248` (Platt, 148) |

  3. **GBDT classification metrics written into `window_sensitivity_ridge*.csv`**: `WindowSensitivityEvaluator(regressor_type="linear")` still instantiates `CalibratedGBDTClassifier` (and reuses `calibrated_gb_iso` at `1.0 s`) for all classification columns (`f1`, `ece`, `brier_score`, `missed_insecure_count`). Thus `window_sensitivity_ridge.csv` reports Ridge `mae=0.0030` alongside **GBDT** `f1=0.9767, brier=0.0145, ece=0.0161, missed=1` (true `Calibrated Ridge` has `f1=1.0000, missed=0`)!
- **Impact**: `fig09_window_sensitivity.png` Panels (a) and (c) exhibit artificial V-shaped minima at `T_obs=1.0 s` (`17.2 mHz` OOD MAE and `0.016` ECE), exaggerating the accuracy/calibration superiority of `1.0 s` over `1.5 s`, and `summary.json["regression"]["windows"]["ridge_id"]` stores GBDT classification metrics under the `ridge_id` key.
- **Recommended Fix**: Evaluate every window `T_obs in {0.5, 1.0, 1.5, 2.0} s` with an identical training/tuning/calibration protocol (`train -> val` tuned, refit on `train+val N=218`), and pair `regressor_type="linear"` with `CalibratedRidgeClassifier`.

#### `F-B4-04` — Row-Order Non-Invariance Between `train_models.py` and `run_reserve_study.py` Causes `20%` Table Divergences (`RF 8.3/20.1` vs `8.7/20.7 mHz`; `MLP 2.7/5.7` vs `3.2/5.8 mHz`)
- **Severity**: **Medium** | **Status**: **VERIFIED** (exact 3-decimal reproduction in `task-81`)
- **Location**: `scripts/train_models.py` (`concat([X_train_df, X_val_df])`) vs `scripts/run_reserve_study.py` (`X_df.loc[tr_mask | va_mask]`)
- **Root Cause**: `train_models.py` stacks `[train; val]` contiguously before refitting stochastic learners (`RF`, `MLP`) with `random_state=42`, whereas `run_reserve_study.py` slices the boolean mask `tr_mask | va_mask` in interleaved `features.npz` row order. Because RF's bootstrap index draws depend on row ordering, identical data + hyperparameters + seed yield:
  - `concat([train, val])` (`train_models.py`): RF ID = **`8.741 mHz`**, OOD = **`20.716 mHz`**; MLP ID = `3.2 mHz`, OOD = `5.8 mHz`.
  - Interleaved `tr_mask | va_mask` (`run_reserve_study.py`): RF ID = **`8.344 mHz`**, OOD = **`20.142 mHz`**; MLP ID = `2.7 mHz`, OOD = `5.7 mHz`.
- **Impact**: Produces visible self-contradictions for the exact same `20%` design point between Table I/II and Table VII across README (`8.7/20.7` vs `8.3/20.1`), Paper, and Guide — and leads to cross-wired tables in Slide 10 and Guide Table 5.1 (`F-B4-07`).
- **Recommended Fix**: Use identical canonical row ordering (`concat([train, val])` or deterministic sort by `scenario_id`) in both `train_models.py` and `run_reserve_study.py`.

#### `F-B4-05` — Root Cause of `A2` (`environment.cpu_brand = "unknown"`) Proven Across Three Files
- **Severity**: **High** | **Status**: **VERIFIED** (confirmed in `results/summary.json`, `README.md:14`, `Paper:305`, `Slide 18:862`)
- **Location**: `src/pmu_fsa/evaluation/latency.py:48`, `results/evaluation_report.md:209`, `results/tables/latency_profile.md`, `scripts/build_summary.py:267`
- **Root Cause**:
  1. On Windows (`Windows-10-10.0.26200-SP0`), `platform.processor()` returned `""` (empty string) and `latency.py:48` wrote ``- **Hardware / OS**: `` (12 cores), `Windows-10-10.0.26200-SP0` `` (empty backticks) into `evaluation_report.md` and `latency_profile.md`.
  2. `build_summary.py:267` parses `evaluation_report.md` with regex ``\*\*Hardware / OS\*\*:\s*`([^`]+)` ``, which requires $\ge 1$ character inside backticks, fails to match `` `` ``, and falls through to `platform.processor() or "unknown"` -> literal `"unknown"`.
  3. `test_doc_consistency.py` never checks `environment.cpu_brand != "unknown"`.
- **Impact**: Literal `"on an unknown"` / `"on unknown"` / `"(100 Reps, unknown)"` is printed directly in `README.md:14`, `IEEE_BTP_Research_Paper.md:305`, and `BTP_Final_Presentation.html:862`.
- **Recommended Fix**: Implement cross-platform CPU identification in `latency.py` & `build_summary.py` (Windows `winreg` `HARDWARE\DESCRIPTION\System\CentralProcessor\0\ProcessorNameString`, macOS `sysctl -n machdep.cpu.brand_string`, Linux `/proc/cpuinfo` `model name`, with descriptive fallback `f"{platform.system()} {platform.machine()} ({os.cpu_count()}-core CPU)"`), never allowing `""` or `"unknown"`, and assert `cpu_brand not in ("", "unknown")` in `test_doc_consistency.py`.

#### `F-B4-06` — Latency Variant Mislabeling, Missing Pure Calibrated Ridge Benchmark, & Unprofiled Conformal Cost
- **Severity**: **Medium** | **Status**: **VERIFIED** (`scripts/evaluate_all.py:869-902`, `results/tables/latency_*.csv`, measured timings in B6)
- **Location**: `scripts/evaluate_all.py:869-902`, `src/pmu_fsa/evaluation/latency.py`, `results/tables/latency_{profile,stages,model_comparison}.csv`, `README.md:14`, `IEEE_BTP_Research_Paper.md:11,305`, `BTP_Final_Presentation.html:269,862,920`
- **Evidence**:
  1. **Mislabeled variant**: `latency_model_comparison.csv` row 1 is named `"Ridge + Calibrated GBDT (Platt)"` (`0.799 ms`), yet `evaluate_all.py:871` passed `classifier=primary_clf` which is `calibrated_gb_iso` (**Isotonic**, NOT Platt!).
  2. **Recommended pipeline never profiled**: Neither row benchmarks the paper's actual recommended single-model **`Calibrated Ridge (Platt)`** pipeline (which needs only one Ridge dot product + scalar sigmoid, zero 200-tree GBDT calls!). Instead, `"Ridge"` latency (`0.80 ms`) still pays for a 200-tree `Calibrated GBDT (Isotonic)` classifier (`0.24 ms`), and `README.md:14` / `Paper:11` quote `0.90 ms` (TWO 200-tree GBDTs: `gbdt` + `calibrated_gb_iso`) directly after describing `Calibrated Ridge`.
  3. **Locally-Weighted Split Conformal interval cost omitted**: `latency.py` times `slice + extract + reg.predict + clf.predict_proba`, omitting `lw_conformal_.predict_intervals()`. On macOS ARM64, adding `lw_conformal_` (kNN-5 + `StandardScaler` + `split_base_model_`) raises total Ridge+Platt+LW-PI inference alone to **`4.16 ms` median (`7.85 ms` P99)** (still `< 10 ms` sub-frame target, but ~4–6× higher than inference without intervals!).
  4. **Stage-table vs profile-table column ambiguity**: `latency_profile.csv` reports `t_feat_ms = 0.379 ms` (inclusive of slicing) and `t_total_ms = 0.903` (`4.51%` via 3-decimal rounding + banker's rounding), whereas `latency_stages.csv` reports `2. 14-Feature Extraction = 0.3269 ms` (exclusive of `0.0535 ms` slicing) and `6. Total = 0.9032 ms` (`4.52%`).
  5. **Honesty check**: `latency.py:460-464` disclaimer IS honest (explicitly distinguishes desktop Python `perf_counter_ns` from RTOS/HIL relay execution and removes the deprecated ODE speedup ratio).
- **Recommended Fix**: Benchmark the true single-model `Calibrated Ridge (Platt)` pipeline (both point+probability and with Locally-Weighted Split Conformal PI), fix the `"Platt"` vs `"Isotonic"` label in `evaluate_all.py:871`, and explicitly state which pipeline each latency number refers to in Abstract/README/Slides.

#### `F-B4-07` — Cross-Wired Main-vs-Reserve OOD Tables & Internal Self-Contradictions in Slides & Project Guide (`A6` Expanded)
- **Severity**: **Medium** | **Status**: **VERIFIED** (`docs/templates/{BTP_Final_Presentation.html,generate_project_guide.py}.tmpl`)
- **Location**:
  - `docs/BTP_Final_Presentation.html:576` (`BTP_Final_Presentation.html.tmpl:576`)
  - `scripts/generate_project_guide.py:462,465,468,471,477,505` (`generate_project_guide.py.tmpl`)
- **Evidence**: Both templates pair **main-pipeline** ID MAE (`regression.models.*.test_mae_mhz`) with **reserve-study `r20`** OOD MAE (`reserve_study.margins.r20.models.*.ood_all_mae_mhz`) instead of `ood_model_comparison.csv` / `statistical_tests_regression_ood.csv`:
  - **RF**: Printed as `8.7 / 20.1 mHz` in Slide 10 (`L576`) and Guide Table 5.1 (`L465, L477`), whereas main pipeline is `8.7 / 20.7 mHz` (`README.md:56`, `Paper:180`, `statistical_tests_regression_ood.csv`) and reserve study `r20` is `8.3 / 20.1 mHz` (printed 40 lines later in Guide Table 5.2 `L505`!).
  - **MLP**: Printed as `3.2 / 5.7 mHz` in Guide Table 5.1 (`L471`), whereas main pipeline is `3.2 / 5.8 mHz` (`README.md:58`, `Paper:184`, `statistical_tests_regression_ood.csv`) and reserve study `r20` is `2.7 / 5.7 mHz`.
  - **Poly Swing Surrogate**: Printed as `4.2 / 5.1 mHz` in Guide Table 5.1 (`L468`), whereas main pipeline `statistical_tests_regression_ood.csv` is `4.2 / 5.2 mHz` (`Paper:182`).
  - **Constant Mean**: Printed as `—` for OOD-All MAE in Guide Table 5.1 (`L462`), even though `statistical_tests_regression_ood.csv` computes `275.2 mHz`.
- **Recommended Fix**: Add canonical `ood.models.<key>.ood_all_mae_mhz` sourced from `statistical_tests_regression_ood.csv` in `build_summary.py`, and bind all main benchmark tables/prose to it (reserving `reserve_study.margins.r20` strictly for reserve-sweep tables).

#### `F-B4-08` — Stale Pre-PR-#4 Hardcoded Claims & Factual Contradictions Across Templates (`A8` Confirmed + 7 New Catches)
- **Severity**: **High** | **Status**: **VERIFIED** (inspected all 4 rendered docs & all 4 `.tmpl` files)
- **Complete Catalog of Stale/False Template Strings**:
  1. **Slide 12 Headline (`BTP_Final_Presentation.html:629` / `.tmpl:629`)**: Hardcoded `"While Ridge Holds 3.1–4.1 mHz"` — contradicts Slide 12's own table right below (`4.3 / 4.4 / 3.3 mHz` = `3.3–4.4 mHz`, stale pre-PR-#4 `ld120` numbers!).
  2. **Paper Section VI (`IEEE_BTP_Research_Paper.md:251` / `.tmpl:251`)**: Hardcoded `"nameplate only (no dispatch-relative cap) (zero valve clipping)"` — directly contradicts Table VII row 4 (`L260`), which has **`92` saturated scenarios** (not zero valve clipping — stale text from old "unconstrained" setting!).
  3. **Guide Figure 5 Caption (`generate_project_guide.py:512` / `.tmpl:512`)**: Hardcoded `"Saturated scenarios (564 -> 272 -> 0)"` — directly contradicts Guide Table 5.2 (`L506`), which shows **`92`** saturated scenarios for Nameplate-only, NOT `0`!
  4. **Slide 9 Hyperparameter (`BTP_Final_Presentation.html:540` / `.tmpl:540`)**: Hardcoded `"GBDT (200 trees, lr=0.05, depth=4)"` — WRONG! `hyperparameter_tuning.csv` (`evaluation_report.md:640`) tunes GBDT regressor to **`lr=0.08`**, `depth=4`, `200` trees (`lr=0.05` is `gbdt_clf`!).
  5. **Slide 17 F1 Lower Bound (`BTP_Final_Presentation.html:829` / `.tmpl:829`)**: `"Sparse 13/39 PMUs and 25 fps preserve >= 98.5% F1"` — FALSE! Slide 17's own table (`L825`) shows `25 fps` has ID F1 **`97.67%`** and OOD F1 **`98.31%`** — BOTH below `98.5%`! (Template mistakenly bound `{{sparse_pmu.ood_f1_pct:.1f}}%` as the floor for both rows.)
  6. **Slide 14 & Guide Fig. 8 Per-Bin Counts (`BTP_Final_Presentation.html:723`, `generate_project_guide.py:584`)**: Hardcoded `"intermediate transition bins contain only 1–9 boundary events"` alongside `n = 284` (Ridge Platt). In `reliability_bins.csv`, Ridge Platt interior bins are `[4, 3, 5, 5, 8, 0, 11, 5]` (range **`0–11`**, NOT `1–9`), and `fig08(b)` actually annotates **GBDT Platt**, whose max tail bin is **`282`** (NOT `284`) and interior bins are `[7, 3, 5, 0, 9, 6, 11, 1]` (non-empty range **`1–11`**)!
  7. **Paper Section VII-C Reversed Feature Rank (`IEEE_BTP_Research_Paper.md:297` / `.tmpl:297`)**: States `"followed by freq_drop_max (+28.8 mHz), freq_drop_end (+34.2 mHz)"` — swaps rank #2 (`freq_drop_end`, `+34.2 mHz`, `12.95%` impurity) and rank #3 (`freq_drop_max`, `+28.8 mHz`, `8.12%` impurity).
  8. **Guide Fig. 4 Caption (`generate_project_guide.py:482` / `.tmpl:482`)**: States `"smooth Ridge/MLP/Poly models (3.2–4.2 mHz)"` — uses `mlp` (`3.2`) as lower bound instead of `linear` (`3.0`), omitting Ridge's `3.0 mHz`!
  9. **README & Paper Reserve Table Wrong Bold (`README.md:65`, `IEEE_BTP_Research_Paper.md:257`)**: Bolds MLP `10%` OOD MAE **`183.3 mHz`**, which is WORSE than Ridge (`167.8`), GBDT (`147.0`), RF (`154.4`), HGB (`158.1`), and SVR (`146.9`)!
- **Recommended Fix**: Template every single dynamic number (`3.3–4.4`, `92`, `lr=0.08`, interior bin min/max, `min(f1)`), fix reversed feature order and wrong bolding, and delete stale `(zero valve clipping)` text.

#### `F-B4-09` — Misleading Figure-to-Caption & Model-Attribution Mismatches (`generate_figures.py` vs Docs)
- **Severity**: **Medium** | **Status**: **VERIFIED** (audited all 17 plot functions in `scripts/generate_figures.py`)
- **Evidence**:
  1. **`fig13_latency_and_learning_curve.png` vs Guide Fig. 14 (`generate_project_guide.py:669`)**: Caption says Panel (a) shows `0.80 ms (4.0%) for the Ridge pipeline and 0.9032 ms median (4.5%) for the GBDT pipeline`, but `plot_fig13` (`generate_figures.py:2195-2263`) ONLY plots `latency_stages.csv` (the `0.9032 ms` GBDT+GBDT pipeline)! Also Panel (b) (`learning_curve.csv`) plots 148-train default GBDT only, unstated.
  2. **`fig08_calibration_reliability.png` vs Guide Fig. 8 (`generate_project_guide.py:584`)**: Caption says Panel (a) shows `Learned 5-fold cross-fit Platt sigmoid (Ridge A = 74.57; GBDT A = 71.95)`, but `plot_fig08` (`generate_figures.py:1461-1503`) ONLY plots `calibrated_gb_platt` (`A = 71.95`) and `calibrated_gb_iso` (6 knots) — Ridge's sigmoid is NOT plotted in Panel (a)!
  3. **`fig07_classification_and_safety.png` vs Guide Fig. 7 (`generate_project_guide.py:579`)**: Panels (a) and (c) plot `calibrated_gb_platt` (1/31 missed, `tau_safe=0.70`), NOT the proposed `Calibrated Ridge (Platt)` (`0/31` missed, `tau_safe=0.66`). Paper Fig. 7 (`L231`) clarifies this; Guide Fig. 7 does not.
  4. **`fig10_ood_generalization.png` vs Slide 15 & Guide Fig. 9**: Panels (a)–(c) plot `ood_regime_breakdown.csv` (legacy `gbdt` + `calibrated_gb_iso`), NOT `Calibrated Ridge`, while Panel (d) shows conformal models including Ridge.
  5. **`fig05_nadir_parity_and_residuals.png` (`generate_figures.py:1021, 1131-1134`)**: Panels (a)-(b) plot `gbdt.joblib` (218-train) point predictions with `cal_platt.predict_nadir_intervals()` (which uses LW split conformal around `split_base_model_` 148-train), while Panel (c) plots `±OOF q95 (54.2 mHz)` (`cal_platt.conformal_q95_`) — mixing two different interval estimators within one figure.
  6. **Sparse PMU (`10.2 / 22.1 mHz`) & `25 fps` (`8.0 / 19.8 mHz`) Attribution (`README.md:78`, `Paper:298`, `Slide 17:824-825`, `Guide:640-641`)**: All four docs present these directly below Ridge results without noting they come from `feature_ablations.csv` evaluated with **148-train default GBDT**, NOT Ridge (so comparing `10.2 mHz` directly to `3.0 mHz` Ridge conflates sparse-PMU loss with GBDT vs Ridge!).
  7. **`fig12_feature_importance_and_ablation.png` (`generate_figures.py:2138-2147`)**: `ab_short_map` omits `no_rocof`, `no_freq_level`, `no_curvature`, rendering raw snake_case bar labels on the x-axis.
  8. **`fig17_detection_delay_sweep.png` (`generate_figures.py:2868-2891`)**: Panel (b) omits `calibrated_ridge_platt_aug` (delay-augmented Ridge), even though Panel (a) plots it.
- **Recommended Fix**: Either update `fig05/07/08/10/13` to plot the proposed `Calibrated Ridge (Platt)` as primary (or explicitly qualify GBDT-only panels in every caption/table, add `ab_short_map` labels, and run sparse-PMU/25-fps ablations for Ridge as well).

#### `F-B4-10` — Defect Cluster in `results/evaluation_report.md` & `scripts/evaluate_all.py`
- **Severity**: **Medium** | **Status**: **VERIFIED**
- **Location**: `results/evaluation_report.md:74,94,209,226,237`, `scripts/evaluate_all.py:271,767,825`
- **Evidence**:
  1. **Wrong model name in headings (`evaluation_report.md:74, 94`)**: Prints `Validation-Selected mlp` above OOD & Noise tables whose data are actually **Ridge (`linear`)**, because `evaluate_all.py:767,825` interpolates `val_best_reg_key` (`"mlp"`).
  2. **Double-rounding artifact (`evaluation_report.md:226, 237` & `statistical_tests_regression*.md`)**: `0.00295066 Hz` is rounded to 5 decimals (`0.00295`) and then formatted `.4f` with round-half-to-even -> displays **`0.0029`**, contradicting `nadir_regression.csv` (`0.0030`)!
  3. **Stale uncapped formula in `limitations_and_assumptions.{csv,md}` (`evaluate_all.py:271`)**: Still writes `P_max = (1 + m) P_m0`, omitting PR #4's nameplate cap `min((1+m)|P_m0|, S_rated)`.
  4. **Empty CPU backticks (`evaluation_report.md:209`)**: ``- **Hardware / OS**: `` (12 cores)...`` (`F-B4-05`).
- **Recommended Fix**: Fix heading interpolation to `"linear"`, format directly from raw floats to 4 decimals without double rounding, and update `evaluate_all.py:271` to the nameplate-capped formula.

#### `F-B4-11` — Grammar, Formatting & Lead-Time Consistency Polish Defects Across Docs (`A5`, `A7` + New)
- **Severity**: **Low** | **Status**: **VERIFIED**
- **Evidence**:
  1. **Plural after `1`**: `"1 documented non-causal exclusions"` (`README.md:42`), `"1 documented heavy-load exclusions"` (`Paper:82`), `"1 non-causal OOD exclusions"` (`Paper:296`), `"1 documented exclusions"` (`Slide 8:504`), `"1 OOD exclusions"` (`Guide:629`).
  2. **Double closing parenthesis**: `scripts/generate_project_guide.py:477` renders `practical effect negligible (<5 mHz; below typical PMU frequency noise floor))` due to nested parens around `{{...practical_significance}}`.
  3. **`1.29 s` vs `1.30 s` mean lead time**: `All 750` mean lead time is `1.2901 s` (`1.29 s` in Paper/README/Slide 6/Guide Sec 2), while `ID Test (52)` mean lead time is `1.2964 s` (`1.30 s` in Slide 15 `L750` and Guide Sec 5.6 `L624, L629`). Slide 15 omits specifying "ID" next to `1.30 s`, creating an apparent `1.29` vs `1.30 s` mismatch across slides.
  4. **Stale `CITATION.cff` (`CITATION.cff:6,8`)**: Records `date-released: "2026-12-05"` (pre-PR-#4) and personal repo URL `https://github.com/akshat2005jain/btp-early-pmu-fsa` (confirming `A7`; check if repo URL is intended to match remote).
  5. **Minor `CONTRIBUTIONS.md` / Slide 20 / Guide Sec 7 alignment**: All 4 team members' roles match across `CONTRIBUTIONS.md`, Slide 20, and Guide Section 7 (`VERIFIED`), except Slide 20 / Guide Sec 7 repeat `"exposing MLP collapse"` (`F-B4-01`) and `"0.80 ms (4.0%)"` (`F-B4-06`).
- **Recommended Fix**: Add singular/plural helper or reword to `"exclusion(s)"` / `"1 exclusion"`, fix double `))` in `generate_project_guide.py.tmpl:477`, label `1.30 s` explicitly as `ID mean` (or standardize to `All-750 = 1.29 s`), and refresh `CITATION.cff`.

#### `F-B4-12` — `summary.json` Provenance Records Pre-Commit Dirty Git State (`acd8939`)
- **Severity**: **Low** | **Status**: **PARTIALLY VERIFIED**
- **Location**: `results/summary.json:10-14`
- **Evidence**: `source_tree_sha256` (`59661b6fa9b45a90a22a28e7a5259b6074952f8ea1a6e0a70e8b38f3ed6f6f6c`) matches `4418b86` **bit-for-bit (`True`)**. However, because `build_summary.py` ran immediately before `git commit`, `summary.json` records `"git_commit_short": "acd8939"`, `"git_branch": "final-audit-fixes"`, and `"git_source_dirty": true`.
- **Impact**: Informational provenance quirk (inherent to storing a git SHA inside a tracked file committed in that same commit; `source_tree_sha256` provides the cryptographic guarantee).
- **Recommended Fix**: Document that `source_tree_sha256` is the authoritative tracked provenance hash (or compute git metadata only in untracked release manifests).

#### `F-B4-13` — Statistical Inference Resampling Unit Caveat on Deterministic Cartesian Grid
- **Severity**: **Low** | **Status**: **VERIFIED** (`src/pmu_fsa/evaluation/statistical_tests.py`)
- **Evidence**: Sign-flip permutation and paired bootstrap tests treat the `N=52` ID test and `N=480` OOD scenarios as independent paired observations, whereas the 750 scenarios come from a deterministic Cartesian factorial grid (`10 gens × 3 losses × 5 RES × 5 loads`) with `42/52` immediate-neighbor overlap in ID test. The paper candidly acknowledges the Cartesian-grid neighbor overlap in Section VIII-A item 3 and elevates grouped CV (`LOGO`/`LOLO`/`LORO`) to primary evidence.
- **Impact**: Scenario-level p-values on `N=480` OOD should be interpreted as conditional over the deterministic factorial grid rather than IID draws from an infinite grid population (e.g., `analytical` vs `linear` on OOD yields `p_holm = 0.0336` for a `0.5 mHz` practically negligible gap).
- **Recommended Fix**: Explicitly note in Section IV/V that paired sign-flip p-values test finite-grid scenario-level exchangeability and complement (rather than replace) grouped-CV fold t-CIs.

#### `F-B4-14` — `scripts/generate_figures.py` Module Docstring Stale (`15` vs `17` Figures)
- **Severity**: **Low** | **Status**: **VERIFIED** (`scripts/generate_figures.py:2,1148`)
- **Evidence**: Module docstring says `"Generate all 15 publication figures"` (actually generates 17), and comment at line `1148` says `"Figure 6: All 7 Regressors Comparison"` (actually plots 10 regressors).
- **Recommended Fix**: Update docstring/comments to `17` figures and `10` regressors.

---

## Part 3: Stage B6 — ML/Eval Software Quality, Test Coverage & Measured Profiling

### 3.1 Verification Matrix (Stage B6 Checks)

| Check ID | Audit Item | Status | Evidence & Concise Reason |
|---|---|---|---|
| **B6-C1** | Package responsibilities & config flow (`default_50hz.yaml` -> `ExperimentConfig` -> scripts) | **PARTIALLY VERIFIED** | Clean `src/pmu_fsa/{simulation,features,models,evaluation}` layout, but `src/pmu_fsa/pipeline/run_experiments.py` duplicates and diverges significantly from `scripts/run_all.py` (`F-B6-02`). |
| **B6-C2** | `provenance.py` & `quantize.py` correctness & edge cases | **VERIFIED** | `source_tree_sha256` is line-ending-independent and covers `src/`, `configs/`, `requirements.lock`, pipeline scripts; `quantize.py` passes `NaN`/`Inf` safely and rounds features/targets deterministically. |
| **B6-C3** | `build_summary.py` artifact sourcing & stale local raw-data safety (`A1` interaction) | **NOT VERIFIED** | `_scan_raw_sim_saturation()` prioritizes gitignored `data/raw_sim/*.npz` over `data/manifest.json` Check 15 without verifying consistency (`F-B6-01`). |
| **B6-C4** | Dead code, overwritten outputs, silent exception swallowing & artifact bloat | **NOT VERIFIED** | Found dead `_build_study_regressors`, overwritten `dataset_composition.csv` in `run_all.py`, unused `subsample`, 10 silent `except Exception: pass` blocks, and ~3.6 MB duplicated `.joblib` files (`F-B6-03`, `F-B6-04`, `F-B6-05`). |
| **B6-C5** | Test suite coverage audit (`tests/`: 274 static `def test_*`, 304 collected pytest items) | **PARTIALLY VERIFIED** | Strong unit & E2E infrastructure, but **10 concrete coverage gaps** allowed every High-severity bug in B3/B4 to pass `304/304` green (`F-B6-06`). |
| **B6-C6** | Measured runtime, memory (`tracemalloc` / `cProfile`) & disk profiling | **VERIFIED** | Directly measured below (no estimates); pinpoints exact hotspots in `build_summary.py` (`8.4–10.7 s`), `rf.predict()` (`43.5 ms`), `lw_conformal_` (`4.16 ms`), and `pytest` (`398.9 s` from Stage A). |

---

### 3.2 Measured Profiling Results (Actual Measurements, Zero Guessing)

#### A. Disk Footprint of Tracked ML/Eval Artifacts
| Artifact Group | File Count | Total Size | Largest 3 Files |
|---|---:|---:|---|
| `models/*.joblib` | 23 | **10,168.3 KB** (9.93 MB) | `rf.joblib` (3,920.0 KB), `calibrated_gb_platt.joblib` (1,210.9 KB), `calibrated_gb_iso.joblib` (1,210.5 KB) |
| `models/*.json` | 2 | **108.4 KB** | `training_metrics.json` (87.3 KB), `conformal_diagnostics.json` (21.0 KB) |
| `results/figures/*` | 34 (17 PNG + 17 PDF) | **7,750.6 KB** (7.57 MB) | `fig01` PNG (678.1 KB), `fig17` PNG (470.7 KB), `fig03` PNG (468.4 KB) |
| `data/processed/*` | 11 | **1,431.7 KB** (1.40 MB) | `features_t0.5s.csv` (190.7 KB), `features_t1.0s.csv` (190.3 KB), `features.csv` (190.3 KB) |
| `results/tables/*` | 107 | **408.3 KB** | `detection_delay_sweep.md` (36.8 KB), `grouped_cv_folds.md` (32.1 KB), `detection_delay_sweep.csv` (26.0 KB) |

*(Note: `calibrated_gb.joblib` [1,210.5 KB], `best_classifier.joblib` [1,210.5 KB], `calibrated_ridge.joblib` [~20 KB], and `best_regressor.joblib` [~60 KB] are byte-level duplicates of other `.joblib` files, wasting ~2.5 MB of tracked git binary bloat.)*

#### B. Measured Single-Scenario Inference Latency (macOS ARM64, `time.perf_counter_ns()`, 10 warmup + 200 timed reps)
| Model / Pipeline Call | Median (ms) | P95 (ms) | P99 (ms) | Notes |
|---|---:|---:|---:|---|
| `linear.predict(np)` / `(df)` | `0.6018` / `0.6449` | `1.3330` / `1.3490` | `2.3358` / `1.7084` | Pure Ridge regression |
| `cal_ridge_platt.predict_proba(np)` / `(df)` | `0.6251` / `0.6576` | `1.6500` / `1.4531` | `2.8202` / `2.2433` | Single-pass Ridge + Platt sigmoid |
| `Pure Calibrated Ridge (Platt)` (`predict_nadir` + `predict_proba`, `np` / `df`) | `1.2647` / `1.7357` | `2.5907` / `3.9907` | `3.8428` / `4.8494` | Double-computes `base_model.predict` if called separately (`F-B6-07`) |
| `gbdt.predict(np)` / `(df)` | `1.1628` / `1.2413` | `2.0835` / `2.3179` | `2.5763` / `2.6883` | 200-tree sklearn GBDT |
| `cal_gb_iso.predict_proba(df)` | `1.2235` | `2.6043` | `3.4547` | 200-tree GBDT + 6-knot isotonic |
| `mlp.predict(df)` | `1.2137` | `2.7559` | `3.2452` | `[64, 64]` MLP + TTR |
| `Ridge + cal_gb_iso` (mislabeled `Ridge + Platt` in CSV) | `1.9655` | `3.3813` | `4.1345` | Still runs 200-tree GBDT for clf! |
| `GBDT + cal_gb_iso` (shipped primary) | `2.5155` | `4.3695` | `5.2340` | Runs TWO 200-tree GBDTs |
| `cal_ridge_platt` **full (nadir + proba + LW Split Conformal PI)** | **`4.1595`** | **`6.6191`** | **`7.8535`** | `lw_conformal_` kNN-5 + scaler adds `~2.4 ms` (unprofiled in `latency.py`!) |
| `rf.predict(df)` (`n_estimators=200, n_jobs=-1`) | **`43.5325`** | **`51.6283`** | **`63.4357`** | **Exceeds 20 ms frame budget by 2.2×** due to `n_jobs=-1` thread-pool overhead on 1 row! |

#### C. Measured `build_summary()` & `render_docs()` Runtime & Peak Memory (`tracemalloc` + `cProfile`)
- `build_summary()`: **`8.42 s` (cProfile) / `10.69 s` (under `tracemalloc`)**, peak Python heap **`9.47 MB`**:
  - Hotspot #1: `_scan_raw_sim_saturation()` = **`3.642 s` (43.3%)** — opens & unzips 750 `.npz` files from gitignored `data/raw_sim/` even though `manifest.json` Check 15 already records `saturated_scenario_count = 272`!
  - Hotspot #2: `_compute_model_diagnostics()` = **`3.238 s` (38.5%)** — executes **24 `joblib.load()` calls** (`2.847 s` in `pickle.load`) to recompute P99/max AE & `platt_a`/`iso_knots` already computable during training!
  - Remaining CSV reads & JSON serialization: `~1.5 s`.
- `check_all_docs()` (`render_docs.py`): **`138.7 ms`**, peak Python heap **`1.69 MB`**, verifying `2,333` placeholders across 4 templates (`246` README + `971` Paper + `513` Slides + `603` Guide).
- Full `pytest` suite (measured in Stage A): **`398.93 s`** (`304 passed`), dominated by E2E tiers and ODE/ML re-fits.

---

### 3.3 Detailed B6 Findings

#### `F-B6-01` — `build_summary.py:_scan_raw_sim_saturation()` Silently Reads Stale Gitignored `data/raw_sim/` Over `manifest.json` (`A1` Coupling)
- **Severity**: **High** | **Status**: **VERIFIED** (`scripts/build_summary.py:379-409`, cProfiled at `3.642 s`)
- **Root Cause**: Line 385 checks `if raw_sim_dir.exists():` BEFORE checking `manifest.json` Check 15's `saturated_scenario_count` (line 404), and never validates that `raw_sim_dir` matches `manifest.json`'s scenario IDs or aggregate SHA-256.
- **Impact**: On any workstation with stale gitignored `data/raw_sim/*.npz` (as found in Stage A `A1`), running `build_summary.py` wastes `3.64 s` and **silently poisons `summary.json` with the stale `saturated_scenario_count`**.
- **Recommended Fix**: Read `saturated_scenario_count` from `manifest.json` Check 15 first (canonical tracked source of truth); only scan `raw_sim_dir` as a fallback when absent from manifest, and assert exact scenario-ID set equality with `features.npz` if scanned.

#### `F-B6-02` — Divergent Duplicate Pipeline (`src/pmu_fsa/pipeline/run_experiments.py` vs `scripts/run_all.py`)
- **Severity**: **Medium** | **Status**: **VERIFIED**
- **Location**: `src/pmu_fsa/pipeline/run_experiments.py` vs `scripts/run_all.py` + `scripts/{train_models,evaluate_all}.py`
- **Evidence**: `ExperimentPipeline` in `src/pmu_fsa/pipeline/run_experiments.py` maintains an older parallel orchestration path (different model set, no matched validation tuning, no reserve study, no grouped CV, no detection delay, no `build_summary`/`render_docs`). Meanwhile `scripts/run_all.py:82-126` writes `results/tables/dataset_composition.csv` using a `Parameter/Dimension` schema that `scripts/evaluate_all.py:384` immediately overwrites with a `Partition/N_Scenarios` schema (and `build_summary.py` only parses `evaluate_all.py`'s schema).
- **Recommended Fix**: Delete the redundant `dataset_composition.csv` write in `run_all.py:82-126`, and clearly mark `ExperimentPipeline` as a lightweight unit-test/smoke harness or delegate it to the canonical scripts.

#### `F-B6-03` — Ten Silent `except Exception: pass` Blocks Mask Runtime Failures
- **Severity**: **Medium** | **Status**: **VERIFIED** (AST/static scan across `src/` and `scripts/`)
- **Locations**: `src/pmu_fsa/evaluation/latency.py:59`, `src/pmu_fsa/simulation/scenario_generator.py:99`, `scripts/build_summary.py:259,283`, `scripts/evaluate_all.py:216,235,263,526`, `scripts/generate_figures.py:1853`, `scripts/train_models.py:893`.
- **Impact**: Silent exception swallowing hides failures such as CPU-brand detection failure (`latency.py:59`, `build_summary.py:259,283`, contributing directly to `A2`) or malformed auxiliary CSVs (`generate_figures.py:1853`).
- **Recommended Fix**: Catch specific expected exceptions (`OSError`, `KeyError`, `ValueError`) and log a `WARNING` instead of `pass`.

#### `F-B6-04` — Dead Code & Binary Artifact Duplication
- **Severity**: **Low** | **Status**: **VERIFIED**
- **Evidence**:
  - `scripts/run_reserve_study.py:585-617`: `_build_study_regressors()` is dead code (never called anywhere).
  - `src/pmu_fsa/models/classifiers.py`: `BinarySecurityClassifier` is unused in the main training pipeline.
  - `src/pmu_fsa/models/regressors.py:621`: `HistGradientBoostingNadirRegressor.subsample` is unused (`F-B3-05`).
  - `models/`: `calibrated_gb.joblib`, `best_classifier.joblib`, `calibrated_ridge.joblib`, and `best_regressor.joblib` duplicate existing `.joblib` files (~2.5 MB redundant git binary footprint).
- **Recommended Fix**: Remove dead helpers/parameters and avoid committing duplicate `.joblib` binaries (use JSON pointer metadata or symlinks/manifest entries if aliases are needed).

#### `F-B6-05` — Single-Sample `RandomForestNadirRegressor` Latency Regression (`43.5 ms`, `n_jobs=-1`)
- **Severity**: **Low** | **Status**: **VERIFIED** (measured in B6 profiling)
- **Location**: `src/pmu_fsa/models/regressors.py` (`RandomForestRegressor(n_jobs=-1)`)
- **Evidence**: Calling `rf.predict()` on a single PMU scenario takes **`43.53 ms` median (`63.44 ms` P99)** — **2.2× slower than a 20 ms 50-fps frame** — because `n_jobs=-1` dispatches joblib thread synchronization for 1 row.
- **Recommended Fix**: Use `n_jobs=1` during single-sample inference (or only parallelize during `fit()`).

#### `F-B6-06` — Ten Concrete Test-Coverage Gaps (Why 304/304 Tests Missed All High-Severity Bugs)
- **Severity**: **Medium** | **Status**: **VERIFIED** (audited `tests/test_{doc_consistency,methodology_fixes,models,benchmarks,provenance,quantize}.py`)
- **Specific Gaps**:
  1. **Flat global token set in `test_doc_consistency.py:63-141`**: `_collect_summary_numeric_tokens()` dumps every scalar from `summary.json` into a single global bag across 11 format strings. Stale hardcoded tokens (`3.1`, `4.1`, `0`, `0.05`, `1`, `9`, `98.5`) silently pass because those strings coincidentally appear in unrelated fields or `DOMAIN_AND_CONFIG_ALLOWLIST`!
  2. **No `cpu_brand != "unknown"` assertion** in `test_doc_consistency.py` (`A2` slipped through).
  3. **No model-class parity test for `grouped_cv.py`** checking that `_build_regressor(k)` matches `get_nadir_regressor(k)` (missed `F-B4-01` MLP missing `TransformedTargetRegressor` and 5 models' dropped tuned hyperparams!).
  4. **No test checking `RIDGE_NOISE_ALPHA_GRID` parity with `train_models.py`** (missed `F-B4-02`).
  5. **No test checking `window_sensitivity` protocol uniformity or `window_sensitivity_ridge` using `CalibratedRidgeClassifier`** (missed `F-B4-03`).
  6. **No test asserting `best_regressor.joblib` / `best_classifier.joblib` / `calibrated_*.joblib` align with CLI `--calibration` or recommended model** (missed `A4` / `F-B3-02`).
  7. **No test asserting `latency_model_comparison.csv` labels match the actual classifier instance** (missed `F-B4-06`).
  8. **No test checking row-order invariance / parity between `reserve_adequacy_models.csv (r20)` and `nadir_regression.csv` / `ood_model_comparison.csv`** (missed `F-B4-04` / `F-B4-07`).
  9. **No test verifying `build_summary.py` uses `manifest.json` Check 15 over stale `data/raw_sim/`** (missed `F-B6-01`).
  10. **No test scanning rendered docs for raw double-parens `))`, `"1 ... exclusions"`, or figure-caption-to-code model parity** (missed `F-B4-09`, `F-B4-11`).
- **Recommended Fix**: Add targeted regression tests for all 10 gaps (especially model-class parity in `grouped_cv.py`, `cpu_brand` non-unknown check, and template lint rules banning hardcoded empirical values).

#### `F-B6-07` — Redundant Computation in `Calibrated*Classifier` Inference & `build_summary.py` Model Loading
- **Severity**: **Low** | **Status**: **VERIFIED** (cProfile + microbenchmarks)
- **Evidence**:
  - `CalibratedGBDTClassifier` / `CalibratedRidgeClassifier` lack a combined `predict_all(X)` method returning `(nadir_hat, prob_secure, pi_lo, pi_hi)` in one forward pass, so calling `predict_nadir(X)` + `predict_proba(X)` runs `base_model.predict(X)` twice (`0.65 -> 1.74 ms` for Ridge Platt; `1.24 -> 2.52 ms` for GBDT).
  - `build_summary.py:_compute_model_diagnostics()` reloads 24 `.joblib` files (`3.24 s`) on every invocation instead of reading precomputed tail/calibration diagnostics from `training_metrics.json`.
- **Recommended Fix**: Add a single-pass `predict_screening(X)` API on calibrated wrappers and persist `p99_ae`, `max_ae`, `platt_a`, `isotonic_knots`, and pooled `N=532` calibration stats in `training_metrics.json`.

---

## Part 4: Exhaustive Claim-by-Claim Cross-Document Audit Summary

| Claim / Artifact Location | Claimed Value / Statement | Ground-Truth Source Value | Status | Finding ID |
|---|---|---|---|---|
| `README:11`, `Paper:11,198,206,336`, `Slides 10,12,20`, `Guide:331,477,534,749` | MLP collapses on LOGO (`52.5 mHz`, worst `245.5 mHz` @ G39, $R^2=0.5806$) & LOLO (`32.8 mHz`) | **BUG IN `grouped_cv.py`**: Actual `MLPNadirRegressor(TTR)` gets **`6.7 mHz` LOGO (`20.4` @ G39, $R^2=0.9983$)**, **`9.2 mHz` LOLO**, **`2.9 mHz` LORO** | **NOT VERIFIED** | `F-B4-01` |
| `README:14`, `Paper:305`, `Slide 18:862` | CPU hardware = `unknown` | Empty `platform.processor()` on Windows + regex miss in `build_summary.py` (`A2`) | **NOT VERIFIED** | `F-B4-05` |
| `Slide 12:629` | `"While Ridge Holds 3.1–4.1 mHz"` | Slide 12's own table & `grouped_cv_summary.csv`: **`3.3–4.4 mHz`** (`4.3` LOGO, `4.4` LOLO, `3.3` LORO) (`A8`) | **NOT VERIFIED** | `F-B4-08` |
| `Paper:251` | `"nameplate only (no dispatch-relative cap) (zero valve clipping)"` | Table VII (`Paper:260`) & `reserve_adequacy_sweep.csv`: **`92` saturated scenarios** | **NOT VERIFIED** | `F-B4-08` |
| `Guide:512` (Fig. 5 caption) | `"Saturated scenarios (564 -> 272 -> 0)"` | Guide Table 5.2 (`L506`): **`564 -> 404 -> 272 -> 92`** (NOT `0`) | **NOT VERIFIED** | `F-B4-08` |
| `Slide 9:540` | `"GBDT (200 trees, lr=0.05, depth=4)"` | `hyperparameter_tuning.csv`: **`lr=0.08`**, `depth=4`, `200` trees (`lr=0.05` is `gbdt_clf`) | **NOT VERIFIED** | `F-B4-08` |
| `Slide 17:829` | `"Sparse 13/39 PMUs and 25 fps preserve >= 98.5% F1"` | `feature_ablations.csv` & Slide 17 table (`L825`): `25 fps` ID F1 = **`97.67%`**, OOD F1 = **`98.31%`** (both `< 98.5%`) | **NOT VERIFIED** | `F-B4-08` |
| `Slide 14:723`, `Guide:584` | `"max tail bin n = 284 ... intermediate bins 1–9"` | `reliability_bins.csv`: Ridge Platt `[284, 4, 3, 5, 5, 8, 0, 11, 5, 207]` (`0–11`); `fig08(b)` annotates GBDT Platt (`max=282`, interior `0–11` / non-empty `1–11`) | **NOT VERIFIED** | `F-B4-08` |
| `Paper:297` | `"followed by freq_drop_max (+28.8 mHz), freq_drop_end (+34.2 mHz)"` | `feature_importance.csv`: #2 is `freq_drop_end` (`+34.2 mHz`, 12.95%), #3 is `freq_drop_max` (`+28.8 mHz`, 8.12%) | **NOT VERIFIED** | `F-B4-08` |
| `Guide:482` (Fig. 4 caption) | `"smooth Ridge/MLP/Poly models (3.2–4.2 mHz)"` | `nadir_regression.csv`: **`3.0–4.2 mHz`** (Ridge is `3.0 mHz`, not `3.2`) | **NOT VERIFIED** | `F-B4-08` |
| `README:65`, `Paper:257` | Bolds MLP 10% OOD MAE **`183.3 mHz`** | Worst ML OOD MAE at 10% reserve (worse than Ridge `167.8`, GBDT `147.0`, RF `154.4`, HGB `158.1`, SVR `146.9`) | **NOT VERIFIED** | `F-B4-08` |
| `Slide 10:576`, `Guide:465,468,471,477` | RF `8.7 / 20.1`, MLP `3.2 / 5.7`, Poly `4.2 / 5.1` | Mixes main ID (`8.7`, `3.2`, `4.2`) with `r20` reserve OOD (`20.1`, `5.7`, `5.1`); main OOD is **`20.7`, `5.8`, `5.2`**; `r20` ID is **`8.3`, `2.7`, `4.2`** (`A6`) | **NOT VERIFIED** | `F-B4-04`, `F-B4-07` |
| `Paper:273`, Table VIII, `Slide 17`, `fig11` | Clean-mismatched Ridge = `4.9 mHz` (`5 mHz`), `20.9 mHz` (`20 mHz`) | `noise_stress.py` used `alpha=0.1`; shipped `linear.joblib` (`alpha=1e-4`) yields **`61.3 mHz`** (`5 mHz`) / **`262.0 mHz`** (`20 mHz`) | **PARTIALLY VERIFIED** | `F-B4-02` |
| `Paper:296`, `fig09`, `Guide:624` | Window sweep GBDT OOD `21.8 -> 17.2 -> 19.6 -> 18.7`; `window_sensitivity_ridge*.csv` | Mixed `218` tuned (`1.0 s`) vs `148` default (`0.5/1.5/2.0 s`); consistent `218` GBDT OOD is `19.6 -> 17.2 -> 15.4 -> 15.6`; Ridge CSV copies GBDT clf metrics | **NOT VERIFIED** | `F-B4-03` |
| `README:14`, `Paper:11,305`, `Slides 1,18,20`, `Guide:286,310,669` | `0.80 ms` Ridge pipeline / `0.90 ms` online screening | `0.80 ms` is `Ridge + Calibrated GBDT (Isotonic)` (mislabeled Platt); `0.90 ms` is `GBDT + Calibrated GBDT (Isotonic)`; pure `Calibrated Ridge (Platt)` never profiled; `fig13` only plots `0.9032 ms` GBDT; LW-Conformal (`4.16 ms`) excluded | **PARTIALLY VERIFIED** | `F-B4-06`, `F-B4-09` |
| `README:78`, `Paper:298`, `Slide 17:824-825`, `Guide:640-641` | Sparse 13/39 PMU `10.2 / 22.1 mHz`, 25 fps `8.0 / 19.8 mHz` | Exact match to `feature_ablations.csv`, **but** evaluated with 148-train default GBDT (unattributed next to Ridge tables) | **PARTIALLY VERIFIED** | `F-B4-09` |
| `evaluation_report.md:74,94,226,237` | `Validation-Selected mlp` above Ridge tables; `0.0029` Ridge MAE | Wrong model key (`mlp` vs `linear`); double-rounding `0.00295066 -> 0.00295 -> 0.0029` vs `0.0030` | **NOT VERIFIED** | `F-B4-10` |
| `README:42`, `Paper:82,296`, `Slide 8:504`, `Guide:629,477` | `"1 ... exclusions"`, double `))`, `1.29 s` vs `1.30 s` unqualified | Grammar/formatting bugs; `1.2901 s` (All 750) vs `1.2964 s` (ID Test 52) (`A5`) | **PARTIALLY VERIFIED** | `F-B4-11` |
| `CITATION.cff:6,8` | `date-released: 2026-12-05`, personal repo URL | Pre-PR-#4 date (`A7`) | **PARTIALLY VERIFIED** | `F-B4-11` |
| Core ID/OOD Reg/Clf tables, Holm p-values, Validation $\tau=0.66$, Clopper-Pearson `2.62%`, Split/LW/CQR Conformal, Detection Delay `0–200 ms` + delay-aug Ridge, Rating-Basis `MVA` vs `sqrt(S^2-Q0^2)`, COI Gap `3.17 mHz` | All numbers across README, Paper, Slides, Guide | **100% independently recomputed & verified exact** against `features.npz`, `models/*.joblib`, and `results/tables/*.csv` | **VERIFIED** | `B4-C1..C5, C9, C10` |

---

## Prioritized Remediation Roadmap (For Fix Phase)

1. **P0 (Scientific Integrity — Must Fix Before Any Submission)**:
   - **`F-B4-01`**: Fix `grouped_cv.py` to use `MLPNadirRegressor` (with `TransformedTargetRegressor`) and all exact model classes from `regressors.py`, regenerate `grouped_cv_{summary,folds}.csv` & `fig16`, and revise the "MLP LOGO collapse" claim across all 4 docs to the truthful finding (Ridge still wins LOGO `4.3` vs `6.7 mHz` and LOLO `4.4` vs `9.2 mHz`, while smooth models Ridge/Poly/MLP all outperform trees).
   - **`F-B4-03`**: Make `window_sensitivity` use an identical `train+val` tuned protocol across all 4 windows and pair `window_sensitivity_ridge*.csv` with `CalibratedRidgeClassifier`.
   - **`F-B4-02` + `F-B3-01`**: Align Ridge alpha grid across `train_models.py` and `noise_stress.py` (recommend either `alpha >= 1e-2` floor or explicitly contrasting shipped `alpha=1e-4` vs noise-regularized Ridge in `fig11`/Table VIII).
2. **P1 (Artifact & Reporting Consistency)**:
   - **`F-B4-05` (`A2`)**: Fix Windows CPU detection in `latency.py` & `build_summary.py`; ban `"unknown"`.
   - **`F-B3-02` (`A4`)**: Fix `best_regressor.joblib`, `best_classifier.joblib`, `calibrated_*.joblib` selection/override logic and `evaluation_report.md:74,94` headings.
   - **`F-B4-06`**: Profile true single-model `Calibrated Ridge (Platt)` (with & without LW-Conformal PI) and fix the `"Platt"` vs `"Isotonic"` label in `latency_model_comparison.csv`.
   - **`F-B4-04` + `F-B4-07`**: Standardize `train+val` row ordering across `train_models.py` & `run_reserve_study.py`; fix Slide 10 / Guide Table 5.1 OOD template bindings.
   - **`F-B4-08` + `F-B4-09` + `F-B4-10` + `F-B4-11`**: Fix all 9 stale/contradictory template strings (`3.1–4.1`, `zero valve clipping`, `564->272->0`, `lr=0.05`, `>=98.5%`, `1–9` bins, reversed feature rank, `3.2–4.2`, bold `183.3`), figure captions, double-rounding `0.0029`, `limitations_and_assumptions` cap formula, singular/plural grammar, `))`, and `CITATION.cff`.
3. **P2 (Software Quality, Speed & Test Hardening)**:
   - **`F-B6-01`**: Prefer `manifest.json` Check 15 over gitignored `data/raw_sim/` in `build_summary.py` (43% speedup + eliminates `A1` poisoning).
   - **`F-B6-02`..`F-B6-07`**: Clean up duplicate pipeline/overwritten `dataset_composition.csv`, replace 10 silent `except Exception: pass` blocks, set `n_jobs=1` for single-row RF inference, persist tail/calibration stats in `training_metrics.json`, and add the 10 missing regression tests to `tests/`.
