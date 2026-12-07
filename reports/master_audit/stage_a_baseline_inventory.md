# Stage A — Git Sync, Baseline Verification & Full Project Inventory

- **Execution Date**: `2026-12-06` (UTC) / `2026-12-07` (IST)
- **Workspace**: `/Users/akshat/Desktop/btp-early-pmu-fsa`
- **Remote (`origin`)**: `https://github.com/btp-early-pmu-fsa/btp-early-pmu-fsa.git`
- **Baseline Commit (`main` / `origin/main`)**: `4418b86f0e6b7587f3d5a4e156978f59ac7a08e2` (Merge PR #4 `final-audit-fixes` `35dfe1138d0b2d63de529267f07ea20e5dfee40b`)
- **Working Branch**: `master-audit` (clean branch from `4418b86`, zero code/data edits in Stage A)
- **Prior Local State Preserved**: Was on `audit-fixes` (`6899844`) with 2 untracked viva files, both backed up and SHA-256 verified before removal and branch switch.

---

## 1. Pre-Sync Preservation & Baseline Snapshots

### 1.1 Uncommitted Local Files Backup
Copied with timestamps preserved to `/Users/akshat/.gemini/antigravity/brain/05396a5d-356d-493a-887a-bf8cb7ee98fa/scratch/viva_backup/` and verified byte-for-byte via `shasum -a 256` before removal from the workspace:

| File | Size (Bytes) | SHA-256 |
|---|---:|---|
| `BTP_End_to_End_Viva_Study_Guide.pdf` | `7,206,701` | `ce10565afb0cf7a47f607a916ff14fed20e801e926c52d954c554fb7a46bf9a4` |
| `generate_viva_study_guide.py` | `109,662` | `4cef87bb072c3e8dbb50865cfcc50d2fd3eb79721d8b4ac83079a258bb16d29b` |

### 1.2 Baseline Numeric Provenance Snapshot (`4418b86`)
Copied read-only to `/Users/akshat/.gemini/antigravity/brain/05396a5d-356d-493a-887a-bf8cb7ee98fa/scratch/baseline_4418b86/`:
- `summary.json` (`369,620 B`), `manifest.json` (`622,165 B`)
- `tables/` (16 CSVs): `nadir_regression.csv`, `security_classification.csv`, `grouped_cv_summary.csv`, `grouped_cv_folds.csv`, `reserve_adequacy_sweep.csv`, `reserve_adequacy_models.csv`, `rating_basis_sensitivity.csv`, `uncertainty_coverage.csv`, `latency_model_comparison.csv`, `detection_delay_sweep.csv`, `measurement_noise_matched.csv`, `measurement_noise_stress.csv`, `threshold_selection_validation.csv`, `coi_vs_pmu_gap.csv`, `hyperparameter_tuning.csv`, `reliability_bins.csv`.

---

## 2. Detailed Analysis of Changes Merged Since `6899844` (PR #3 & PR #4)

Between `6899844` and `4418b86`, two merge commits landed on `main`:
- `acd8939`: Merge PR #3 (`audit-fixes`, bringing `6899844` into `main`).
- `4418b86`: Merge PR #4 (`final-audit-fixes`, commit `35dfe113` by `adityajha2004`, 224 files changed, +17,736 / -15,205 lines).

### 2.1 Substantive Changes in PR #4 (`35dfe113`)
1. **Physics — Nameplate Rating Cap & Load-Scale Envelope Fix (`dynamic_engine.py`, `scenario_generator.py`, `default_50hz.yaml`, `ood_generalization.py`)**:
   - Replaced uncapped `Pmax = (1 + m)|Pm0|` (which had exceeded unit `S_mva` in 238/750 scenarios at `6899844`, and started Bus 33 above rating at `1.20x` load) with `Pmax = min((1 + m)|Pm0|, P_rating_pu)` where `P_rating_pu = S_rating_pu` (`rating_basis="mva"`) or `sqrt(S^2 - Q0^2)` (`rating_basis="capability"`). Emits a `UserWarning` and holds ceiling at `Pm0` if pre-fault dispatch exceeds rating.
   - Shifted the 5-level load grid from `[0.80, 0.90, 1.00, 1.10, 1.20]` to **`[0.70, 0.80, 0.90, 1.00, 1.10]`** because `1.20x` load is infeasible within unit ratings pre-fault (`Bus 33 > 750 MVA`, only `216 MW` total headroom). Consequently, `OOD-Load` changed from `{0.80, 1.20}` to **light-load `{0.70, 0.80}`** only (`ID` stays `{0.90, 1.00, 1.10}`).
   - Added **rating-basis sensitivity** (`scripts/run_reserve_study.py` -> `results/tables/rating_basis_sensitivity.{csv,md}`): compares shipped MVA nameplate (`272` saturated, `0` non-arresting, min nadir `48.1983 Hz`) vs power-factor-correct MW capability `sqrt(S^2 - Q0^2)` (`351` saturated, **`17` non-arresting** all at `1.10x` load, **`6` security label flips** with `2` in ID, max nadir deepening `2.3033 Hz` down to `45.8950 Hz`).
   - Renamed 4th reserve sweep mode from `"Unlimited"` to **`"Nameplate only"`** (no dispatch-relative cap, still capped at `S_mva` -> `92/750` saturated).
2. **Non-Circular Governor Validation & Mutation Testing (`dynamic_engine.py`, `dataset_validator.py`, `run_simulations.py`, `tests/test_validator_mutations.py`)**:
   - `max_pm_excess_pu` is now measured **before** clipping `Pm_traj_raw` (`0.007944 pu` vs `0.01 pu` tolerance), while Check 15 independently checks applied `Pm_traj` against `ieee39_data.py` nameplate ratings (`0.0 MW` max excess, `0` violations).
   - Marked `--fast` synthetic runs with `synthetic_fast_mode = True` so Check 15 does not pass on fabricated metadata.
   - Added 15-case mutation suite (`tests/test_validator_mutations.py`) verifying every validator check (1–14 + clean pass) actually fails on corrupted data.
3. **CERC IEGC 2023 & Holm (1979) Bibliography Corrections (`ieee39_data.py`, `docs/references_verified.*`, templates)**:
   - Removed the misattributed "Annexure-2" and "Reg. 29(12) Table 2" phrasing; grounded `49.50 Hz` accurately as CERC IEGC 2023 Reg. 29(12) Stage-1 UFLS (`49.40 Hz`, Note 2 PSP/ESS disconnect) + the `0.10 Hz` nadir margin from CERC's 2022 draft IEGC Explanatory Memorandum (noting final Reg. 30 delegates minimum inertia to NLDC).
   - Replaced dead Holm (1979) DOI (`10.2307/4615733` -> HTTP 404) with verified JSTOR stable URL `https://www.jstor.org/stable/4615733`.
4. **Delay-Augmented Training (`src/pmu_fsa/evaluation/detection_delay.py`)**:
   - Added `Calibrated Ridge (Platt, delay-augmented)` trained on train/val windows across all swept delays `0–200 ms` (zero test/OOD leakage), reducing `200 ms` clean ID/OOD MAE from `272.4 / 238.2 mHz` (nominal) and `164.1 / 135.6 mHz` (1 s baseline) down to **`4.2 / 5.2 mHz`** (`1` ID / `5` OOD missed) at a small zero-delay trade-off (`5.5` vs `3.0 mHz` ID).
5. **Cross-Platform Determinism, Quantization & Content Provenance (`quantize.py`, `provenance.py`, `extractor.py`, `.gitattributes`, `requirements.lock`)**:
   - Added `src/pmu_fsa/quantize.py` (`FEATURE_ABS_DECIMALS=9`, `FEATURE_SIG_DIGITS=6`, `TARGET_HZ_DECIMALS=9`, `TARGET_TIME_DECIMALS=4`) and tightened dense-nadir Brent minimization `xatol` from `1e-6` to `1e-10`.
   - Added `src/pmu_fsa/provenance.py` (`source_tree_sha256` over LF-normalized result-determining files + `git_source_dirty`, tested by `tests/test_provenance.py`).
   - Added `.gitattributes` (`* text=auto eol=lf`, binary rules) and fixed `requirements.lock` (`python-dateutil==3.0.0`).
   - Disclosed full Windows-vs-Linux comparison in `reports/final_verification.md` & `reports/independent_audit.md`: features/labels, Ridge, GBDT, HGB, DT, RF, SVR, classifiers, conformal intervals, noise, and detection delay match across OSes; **MLP** still drifts across platforms (including selected architecture `[64,64]` vs `[64,32]` and the OOD Ridge-vs-MLP Holm significance flag `False` on Windows vs `True` on Linux).
6. **Offline PDF Build & Renderer Safety (`scripts/build_pdfs.py`, `docs/vendor/`, `scripts/render_docs.py`, `Makefile`)**:
   - Added `scripts/build_pdfs.py` (`make pdfs`) using headless Chrome/Chromium with `--proxy-server=http://127.0.0.1:9` (strictly offline) and vendored `marked@12.0.2` + `mathjax@3.2.2` (`docs/vendor/README.md` with SHA-256 hashes).
   - Added `:sig` format specifier in `render_docs.py` and derived Holm significance prose/bold labels directly from boolean `significant_holm_005`.
   - Regenerated all 750 scenarios, models, 55 CSV / 52 MD tables, 17 PNG/PDF figures, `summary.json`, 4 rendered docs, and 3 PDFs on Windows 11 (Python `3.9.25`).

---

## 3. Baseline Environment & Verification Checks (Read-Only on `4418b86`)

### 3.1 Local Host Environment
| Property | Measured Value |
|---|---|
| **OS / Kernel** | `Darwin 25.6.0` (`macOS-26.6.1-x86_64-i386-64bit`) |
| **CPU / RAM** | `Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz` (6 physical / 12 logical cores), `16 GiB` RAM (`17,179,869,184 B`) |
| **Git HEAD / Branch** | `4418b86f0e6b7587f3d5a4e156978f59ac7a08e2` / `master-audit` |
| **Python (`.venv`)** | `3.9.6` (`Clang 21.0.0`) |
| **Core Packages** | `numpy 2.0.2`, `scipy 1.13.1`, `scikit-learn 1.6.1`, `pandas 2.2.3`, `matplotlib 3.9.4`, `joblib 1.5.3`, `pytest 8.4.2` |
| **Optional / Caveats** | `PyYAML`: not installed (built-in YAML parser handles `configs/default_50hz.yaml`); `lightgbm 4.6.0`: installed wheel fails import (`OSError: Library not loaded: @rpath/libomp.dylib`, silently falls back to `sklearn.ensemble.HistGradientBoosting*`); `reportlab`, `playwright`, `python-pptx`: not installed in `.venv` |
| **Seeds / Determinism** | `seed: 42` in `configs/default_50hz.yaml`; MD5 partition hashing; fixed quantization in `pmu_fsa/quantize.py`; shipped reference artifacts generated on `Windows-10-10.0.26200-SP0` (Python `3.9.25`, `source_tree_sha256 = 59661b6fa9b45a90a22a28e7a5259b6074952f8ea1a6e0a70e8b38f3ed6f6f6c`) |

### 3.2 Baseline Verification Results
| Check | Command | Exit | Exact Result |
|---|---|---:|---|
| **Doc-Sync Verification** | `PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py --check` | `0` | **PASS** — all 4 rendered docs match `results/summary.json` byte-for-byte (`README.md`: 246, `IEEE_BTP_Research_Paper.md`: 971, `BTP_Final_Presentation.html`: 513, `generate_project_guide.py`: 603; total `2,333` placeholders) |
| **Full Test Suite (Solo)** | `PYTHONPATH=src .venv/bin/python3 -m pytest tests/ -q` | `0` | **PASS** — **`304 passed, 0 failed, 0 skipped, 62 warnings in 398.93s (0:06:38)`** (155 unit/integration/consistency + 149 E2E; includes `test_provenance.py`, `test_quantize.py`, `test_validator_mutations.py`, `test_doc_consistency.py`) |
| **Submodules / Git LFS** | `git submodule status`; `git lfs ls-files` | `0` | **None** (0 submodules; Git LFS not used / not installed) |

### 3.3 Ignored Local Prerequisites & Stale Local Data Warning
`git status --ignored --short` shows `.venv/`, `.pytest_cache/`, `.DS_Store` files, and two large gitignored directories:
- `data/raw/` (`750` `.npz` files) and `data/raw_sim/` (`750` `.npz` files).
- **CRITICAL LOCAL FINDING**: These local gitignored directories still hold **pre-PR-#4 (`6899844`) trajectories** (`150` files with `ld120`, `0` files with `ld70`), NOT `4418b86`'s `ld70..ld110` scenarios! `pytest` still passed 304/304 because no test validates gitignored raw `.npz` directories against `data/manifest.json`. Any script reading `data/raw/` or `data/raw_sim/` directly on this machine (e.g., `extract_features.py`, `evaluate_all.py`, `generate_figures.py`) will read mismatched stale files until `run_simulations.py` (or clean removal/regeneration) updates them.

### 3.4 Institutional Metadata Scan (Text Files)
Searched all tracked non-binary files for `NSUT`, `Netaji`, `Subhas`, `roll no`, `course code`, `EEEEC22`, `Dwarka`, and supervisor/author info:
- **Found**: 4 student authors (`Aditya Jha`, `Akshat Jain`, `Arshdeep Singh`, `Raj Bathla`), Faculty Mentor (`Dr. Deepak Kumar Gupta`), and generic affiliation (`Department of Electrical Engineering`, `B.Tech final-year Electrical Engineering`).
- **Not Found (0 matches)**: University name (`NSUT` / `Netaji Subhas University of Technology`), student roll numbers, course code (`EEEEC22` or BTP-II code), or Mid-Term vs End-Term review designation.

---

## 4. Complete Classified Inventory of All 277 Tracked Files (`43.93 MB`)

| Category | Count | Size (MB) | Exact Tracked Files |
|---|---:|---:|---|
| **1. Canonical Source Code (`src/pmu_fsa/`)** | 32 | 0.63 | `__init__.py`, `provenance.py`, `quantize.py`; `simulation/{__init__,ieee39_data,renewables,dynamic_engine,pmu_recorder,scenario_generator,dataset_validator}.py`; `features/{__init__,window_slicer,extractor}.py`; `models/{__init__,regressors,classifiers,calibrated_gb,calibration_metrics,conformal}.py`; `evaluation/{__init__,coi_gap,detection_delay,grouped_cv,interpretability,latency,noise_stress,ood_generalization,sensitivity,statistical_tests,threshold_validation}.py`; `pipeline/{__init__,run_experiments}.py` |
| **2. Pipeline, Build & Utility Scripts (`scripts/`)** | 10 | 0.49 | `run_all.py`, `run_simulations.py`, `extract_features.py`, `train_models.py`, `evaluate_all.py`, `run_reserve_study.py`, `build_summary.py`, `generate_figures.py`, `render_docs.py`, `build_pdfs.py` |
| **3. Generated Script (Rendered from Template)** | 1 | 0.06 | `scripts/generate_project_guide.py` |
| **4. Config, Packaging & Build Files** | 8 | 0.00 | `configs/default_50hz.yaml`, `pyproject.toml`, `setup.py`, `Makefile`, `requirements.txt`, `requirements.lock`, `.gitattributes`, `.gitignore` |
| **5. Project Governance & Attribution** | 3 | 0.01 | `LICENSE`, `CITATION.cff`, `CONTRIBUTIONS.md` |
| **6. Unit/Integration/Consistency Tests (`tests/`)** | 12 | 0.21 | `__init__.py`, `test_simulation.py`, `test_pmu_recorder.py`, `test_feature_causality.py`, `test_adversarial_sim_features.py`, `test_models.py`, `test_benchmarks.py`, `test_methodology_fixes.py`, `test_doc_consistency.py`, `test_provenance.py`, `test_quantize.py`, `test_validator_mutations.py` |
| **7. End-to-End Tests (`tests/e2e/`)** | 12 | 0.14 | `__init__.py`, `conftest.py`, `run_e2e.py`, `test_tier1_r1_simulation.py`, `test_tier1_r2_features.py`, `test_tier1_r3_models.py`, `test_tier1_r4_benchmarks.py`, `test_tier2_boundaries.py`, `test_tier3_combinations.py`, `test_tier4_scenarios.py`, `test_tier5_adversarial_models_eval.py`, `test_tier5_adversarial_sim_features.py` |
| **8. Datasets & Manifest (`data/`)** | 12 | 1.99 | `data/manifest.json`, `data/processed/extraction_report.json`, `data/processed/features.{csv,npz}`, `data/processed/features_t{0.5,1.0,1.5,2.0}s.{csv,npz}` |
| **9. Saved Trained Models & Diagnostics (`models/`)** | 25 | 10.04 | 23 `.joblib` artifacts (`mean`, `physics_sfr`, `analytical`, `linear`, `dt`, `rf`, `gbdt`, `lgbm`, `mlp`, `svr`, `best_regressor` [= `mlp`], `logistic_clf`, `dt_clf`, `rf_clf`, `gbdt_clf`, `lgbm_clf`, `calibrated_gb`, `calibrated_gb_platt`, `calibrated_gb_iso`, `calibrated_ridge`, `calibrated_ridge_platt`, `calibrated_ridge_iso`, `best_classifier` [= `calibrated_gb_iso`]) + `training_metrics.json`, `conformal_diagnostics.json` |
| **10. Generated Result Tables (`results/tables/`)** | 107 | 0.37 | **55 `.csv` + 52 `.md`** (`52` paired tables: `calibration_comparison`, `canonical_features`, `coi_vs_pmu_gap`, `dataset_composition`, `detection_delay_sweep`, `feature_ablations`, `feature_importance`, `frequency_threshold_sensitivity`, `grouped_cv_folds`, `grouped_cv_summary`, `hyperparameter_tuning`, `latency_model_comparison`, `latency_profile`, `latency_stages`, `learning_curve`, `limitations_and_assumptions`, `measurement_noise`, `measurement_noise_matched`, `measurement_noise_ridge`, `measurement_noise_stress`, `model_configurations`, `multiseed_rank_stability`, `multiseed_stability`, `nadir_regression`, `ood_generalization`, `ood_generalization_ridge`, `ood_model_comparison`, `ood_regime_breakdown`, `partition_summary`, `rating_basis_sensitivity`, `reliability_bins`, `reserve_adequacy_models`, `reserve_adequacy_sweep`, `scenario_partitioning`, `security_classification`, `statistical_tests_classification`, `statistical_tests_regression`, `statistical_tests_regression_ood`, `statistical_tests_regression_ridge`, `subgroup_feature_shifts`, `subgroup_performance`, `system_configuration`, `threshold_selection_validation`, `threshold_sweep`, `threshold_sweep_safety`, `uncertainty_coverage`, `window_feature_importance`, `window_sensitivity`, `window_sensitivity_ood`, `window_sensitivity_ood_common`, `window_sensitivity_ridge`, `window_sensitivity_ridge_ood`; plus **3 CSV-only**: `feature_correlations_pearson.csv`, `feature_correlations_spearman.csv`, `latency_trials.csv`) |
| **11. Generated Figures (`results/figures/`)** | 34 | 7.57 | 17 dual PNG + PDF figures (`fig01` through `fig17`) |
| **12. Generated Summary & Audit Reports (`results/`)** | 3 | 0.49 | `results/summary.json`, `results/dataset_quality_report.md`, `results/evaluation_report.md` |
| **13. Documentation Templates (`docs/templates/`)** | 4 | 0.31 | `README.md.tmpl`, `IEEE_BTP_Research_Paper.md.tmpl`, `BTP_Final_Presentation.html.tmpl`, `generate_project_guide.py.tmpl` |
| **14. Verified Bibliography Registry (`docs/`)** | 2 | 0.04 | `docs/references_verified.json`, `docs/references_verified.md` (32 entries) |
| **15. Vendored Offline PDF Assets (`docs/vendor/`)** | 3 | 2.05 | `README.md`, `marked.min.js` (`v12.0.2`), `tex-svg.js` (`MathJax v3.2.2`) |
| **16. Rendered Deliverables & Compiled PDFs** | 6 | 19.40 | `README.md`, `docs/IEEE_BTP_Research_Paper.{md,pdf}`, `docs/BTP_Final_Presentation.{html,pdf}`, `BTP_Complete_Project_Guide.pdf` |
| **17. Historical & Verification Reports (`reports/`)** | 3 | 0.11 | `reports/stage0_verification.md` (historical @ `efd4907`), `reports/independent_audit.md` (historical @ `acd8939` + final sec. 7), `reports/final_verification.md` (PR #4 verification) |
| **TOTAL** | **277** | **43.93** | Every tracked file accounted for (`git ls-files | wc -l == 277`) |

---

## 5. Shipped Baseline Metrics Snapshot (`4418b86`, `results/summary.json`)

- **Dataset (`N = 750`)**: `10` buses × `3` loss fractions `{0.40, 0.70, 1.00}` × `5` RES `{10–50%}` × `5` loads `{0.70–1.10x}`; `270` ID (`148` train / `70` val / `52` test) + `480` OOD (`180` OOD-RES, `180` OOD-Load `{0.70,0.80}`, `120` OOD-Combined). `329` Secure (`43.9%`) / `421` Insecure (`56.1%`) at `49.50 Hz`. Nadirs in `[48.1983, 49.9201] Hz`, `t_nadir` in `[2.94, 4.07] s` (`100%` causal at `T_obs = 0.5, 1.0, 1.5 s`, `749/750` at `2.0 s`; mean lead `1.29 s` at `1.0 s`).
- **Primary Grouped CV (`N = 270`, MAE in mHz)**:
  - **Ridge**: LOGO `4.3` (worst `14.4`, `gen_38`), LOLO `4.4` (worst `6.2`), LORO `3.3` (worst `4.2`), LOGO `R² = 0.9993`.
  - **Poly Swing Surrogate**: LOGO `4.7` (worst `10.9`), LOLO `5.8`, LORO `3.7`.
  - **GBDT / RF / HGB**: LOGO `11.6` / `13.0` / `14.3`, LOLO `22.0` / `26.4` / `30.3`, LORO `8.8` / `10.0` / `12.1`.
  - **MLP**: LOGO **`52.5`** (worst **`245.5`**, `gen_39`, `R² = 0.5806`), LOLO `32.8`, LORO `9.0`.
  - **Physics SFR (Zero-Fit)**: `109.5` across all three schemes.
- **Held-Out ID (`N = 52`) & OOD-All (`N = 480`) Regression (MAE in mHz)**:
  - **Ridge**: Val `3.6`, ID `3.0` (`R² = 0.9998`), OOD-All `5.6` (`6.4` RES / `3.9` Load / `7.1` Comb).
  - **Poly Swing Surrogate**: Val `3.7`, ID `4.2` (`p_Holm = 0.0318` worse than Ridge), OOD-All **`5.2`** (`p_Holm = 0.0336` better than Ridge, `0.5 mHz` gap).
  - **MLP**: Val **`3.3`** (lowest Val MAE -> saved as `best_regressor.joblib`), ID `3.2` (`p_Holm = 0.6239` n.s.), OOD-All `5.8` (`p_Holm = 0.4933` n.s. on Windows; `0.0036*` on Linux).
  - **GBDT / RF / HGB / SVR / Physics SFR**: ID `7.9` / `8.7` / `9.0` / `4.0` / `124.5`; OOD-All `17.2` / `20.7` / `24.5` / `48.2` / `116.7`.
- **Classification & Validation-Locked Safety Thresholding (`tau`)**:
  - At `tau = 0.50`: `Calibrated Ridge (Platt)` Val/ID Brier `0.0048 / 0.0069`, ID `F1 = 1.0000` (`0/31` missed), OOD Brier `0.0105` (`7/277` missed); `Calibrated Ridge (Isotonic)` Val/ID Brier `0.0047 / 0.0000`, OOD Brier `0.0038` (`1/277` missed); `Calibrated GBDT (Isotonic)` Val/ID Brier `0.0036 / 0.0145` (`1/31` ID, `10/277` OOD missed -> lowest Val Brier -> saved as `best_classifier.joblib`).
  - At OOF-locked `Val_Zero_Missed_Safe` (`N_OOF = 218`, Clopper-Pearson 95% FNR `<= 2.62%`): `Calibrated Ridge (Platt)` selects `tau = 0.66` -> `0/52` ID missed (`0` FA), `1/480` OOD missed (`2` FA); Bayes 5:1 (`tau = 0.8333`) achieves `0/52` ID & `0/480` OOD missed (`11` OOD FA).
- **Split Conformal UQ (`N_cal = 70`, guarantee `95.77%`)**:
  - **Locally-Weighted Split Ridge**: ID width `0.0208 Hz` (`96.2%` cov., `100.0%` near `49.50 ± 0.10 Hz`); OOD-All `0.0246 Hz` (`+18.3%`, `91.5%` cov., `94.9%` near threshold).
  - **Unweighted Split Ridge**: `0.0248 Hz` (`100.0%` ID / `88.1%` OOD).
  - **LW Split GBDT / GBDT CQR**: `0.0670 / 0.0793 Hz` and `0.3441 / 0.3597 Hz`.
- **Reserve-Adequacy Sweep (`N = 750` each) & Rating-Basis Sensitivity**:
  - `10%` (Starved): `564` sat., `95` non-arresting, min `45.3096 Hz`; Ridge `108.6 / 167.8` vs GBDT `43.2 / 147.0`, RF `38.9 / 154.4`, HGB `37.9 / 158.1`, MLP `33.9 / 183.3`, SVR `39.9 / 146.9` (ID ratio Ridge/GBDT = `2.51`).
  - `15%`: `404` sat., `8` non-arresting; Ridge `3.3 / 17.8` vs GBDT `8.0 / 28.5`.
  - `20%` (Primary): `272` sat., `0` non-arresting; Ridge `3.0 / 5.6` vs GBDT `7.9 / 17.2`.
  - `Nameplate only`: `92` sat., `0` non-arresting; Ridge `3.0 / 5.0` vs GBDT `7.7 / 16.6`.
  - `MW capability sqrt(S^2-Q0^2)` @ `20%`: `351` sat., **`17` non-arresting** (all at `1.10x`), `6` label flips (`2` ID), min `45.8950 Hz`.
- **Operational Stress & Latency**:
  - **Matched-Noise Ridge (`5 trials`)**: `3.5 ± 0.2 / 5.2 ± 0.1 mHz` at `5 mHz` C37.118 noise; `4.6 ± 0.3 / 5.0 ± 0.0 mHz` at `20 mHz` (vs `20.9 / 19.8 mHz` clean-mismatched).
  - **Detection Delay (`200 ms`, clean)**: Delay-0 Ridge `272.4 / 238.2 mHz` (nominal, `26/31` ID & `141/277` OOD missed) -> `164.1 / 135.6 mHz` (1 s baseline) -> **Delay-Augmented Ridge `4.2 / 5.2 mHz`** (`1/31` ID & `5/277` OOD missed).
  - **COI vs PMU Gap**: `3.17 mHz` mean RMSE (`2.53` ID / `3.53` OOD); 50-fps vs dense nadir `0.0056 mHz`.
  - **Desktop Online Latency (Windows `perf_counter_ns`, 100 reps)**: GBDT+CalGBDT `0.9030 ms` median (`4.51%` of `20 ms` frame, P99 `1.7928 ms` = `8.96%`); Ridge+CalGBDT `0.7990 ms` (`4.00%`, P99 `1.2209 ms` = `6.10%`).

---

## 6. Actual Scope Map & Tensions / Discrepancies Detected in `4418b86`

### 6.1 Actual Scope vs Title & Framing
- **Title**: *"Early PMU-Based Prediction of Frequency Nadir and Security Status in Renewable-Integrated Multi-Area Power Systems Under Limited Observation"*.
- **Actual Code Scope**:
  - *Multi-Area Power System*: 50.0 Hz IEEE 39-bus, 10-machine, 3-area network (`H_39 = 42.0 s`, classical 2nd-order swing + 1st-order `T_g = 4.20 s` lag governor, nameplate-capped `20%` spinning reserve, Kron-reduced constant-Z post-fault loads).
  - *Renewable-Integrated*: Approach B uniform inertia/damping/droop derating (`(1-alpha)`) on 9 non-slack buses with fixed synchronous MW dispatch and power flow.
  - *Limited Observation*: Primarily **limited temporal observation** (`T_obs = 1.0 s` pre-nadir window, `0.5–2.0 s` sweep) using **full `39/39` bus PMUs** in all primary tables, plus a **sparse spatial observability** ablation (`13/39` PMU buses = `33.3%`, and `25 fps`) evaluated on GBDT (not Ridge).
  - *Contingency Scope*: Under-frequency active-power generation loss only (`0.70–1.10x` load; heavy-load OOD `1.20x` excluded as pre-fault infeasible within nameplate).

### 6.2 Concrete Discrepancies & Tensions Cataloged for Stage B/C
| ID | Severity | Location | Exact Issue Verified on `4418b86` |
|---|---|---|---|
| **A1** | **High** | `data/raw/`, `data/raw_sim/` (local gitignored) | Local ignored folders hold 750 stale pre-PR-#4 `.npz` files (`150` `ld120`, `0` `ld70`), conflicting with `4418b86` (`ld70..ld110`). Must regenerate or clear before running any script reading raw files. |
| **A2** | **High** | `README.md:14`, `IEEE_BTP_Research_Paper.md:305`, `BTP_Final_Presentation.html:862`, `results/summary.json:12` | `environment.cpu_brand` is literally `"unknown"` on Windows, causing rendered prose to print `on unknown.`, `on an unknown`, and `(100 Reps, unknown)`. |
| **A3** | **High** | `CONTRIBUTIONS.md:10-11` vs `BTP_Final_Presentation.html:926-927` & `scripts/generate_project_guide.py:728-733` | **Direct contradiction in team roles**: `CONTRIBUTIONS.md` maps Akshat Jain to ML/Calibration/Reproducibility and Arshdeep Singh to PMU/Features; the Presentation & Project Guide swap them. |
| **A4** | **High** | `models/best_regressor.joblib`, `models/best_classifier.joblib`, `models/training_metrics.json` | Validation-selected `best_regressor.joblib` is `mlp` (`92,417 B`, collapses `52.5/245.5 mHz` on LOGO and varies across OSes) and `best_classifier.joblib` is `calibrated_gb_iso` (`1,239,536 B`, misses `1/31` ID & `10/277` OOD), contradicting the paper/README recommendation (`Calibrated Ridge (Platt)`). |
| **A5** | **Medium** | `docs/BTP_Final_Presentation.html:629,576,670,829,932` (and `.tmpl`) | Slide 12 title hardcodes stale **`3.1–4.1 mHz`** (table below says `3.3–4.4 mHz`); Slide 10 cites RF OOD `20.1 mHz` (reserve study) instead of `20.7 mHz` (main OOD table); Slide 13 title says `"Zero Missed Emergencies on ID & OOD"` while card below says `1/480` OOD missed at `tau=0.66`; Slide 17 claims `25 fps` keeps `>= 98.5% F1` (table shows `0.9767 / 0.9831`); Slide 20 reproduction command omits `PYTHONPATH=src`. |
| **A6** | **Medium** | `docs/IEEE_BTP_Research_Paper.md:251,257,297,298,11,336` & `README.md:14,65` (and `.tmpl`) | Paper L251 retains stale `(zero valve clipping)` for `nameplate only` directly above Table VII showing `92` saturated; Paper L257 & README L65 bold MLP's `183.3 mHz` OOD MAE at `10%` reserve despite being *worse* than Ridge (`167.8`), GBDT (`147.0`), RF (`154.4`), HGB (`158.1`), and SVR (`146.9`); Paper L297 lists `freq_drop_max (+28.8)` before `freq_drop_end (+34.2)`; L82 & L296 write `1 ... exclusions`; L298 quotes sparse-PMU/25-fps GBDT MAE without naming GBDT; Abstract/Conclusion/README quote `0.90 ms` (GBDT pipeline) beside Calibrated Ridge claims (and `latency_model_comparison.md` profiles `Ridge + Calibrated GBDT`, not pure `Calibrated Ridge`). |
| **A7** | **Medium** | `configs/default_50hz.yaml:3-6`, `results/dataset_quality_report.md:71`, `src/pmu_fsa/simulation/scenario_generator.py:202` | `configs/default_50hz.yaml` still cites removed `CERC IEGC 2023 Annexure-2`, `Reg. 29(12) Table 2`, and uncapped `P_max=(1+m)P_m0`; `dataset_quality_report.md:71` also omits the nameplate cap; `scenario_generator.py:202` docstring updates `ld120 -> ld110` while keeping `996.0 MW` instead of `913.0 MW`. |
| **A8** | **Low** | `CITATION.cff:6,8`, `requirements.lock:3` | `CITATION.cff` still points `repository-code` to old personal URL `https://github.com/akshat2005jain/btp-early-pmu-fsa` (`date-released: "2026-12-05"`); `requirements.lock` comment header says `Python 3.9.6 (macOS x86_64)` while shipped `summary.json` is Windows `3.9.25`. |
| **A9** | **Info** | `reports/final_verification.md` §4 & §6 | Residual cross-platform drift: MLP tuning/LOGO/reserve rankings and the OOD Ridge-vs-MLP Holm significance flag differ between Windows (`False`, shipped) and Linux (`True`), plus `dataset.aggregate_sha256` is platform-specific. |
| **A10** | **Info** | Repo-wide text scan | Zero NSUT roll numbers, course codes, or review titles exist in the repository — must be supplied by the user before finalizing the NSUT PowerPoint cover/footer. |
