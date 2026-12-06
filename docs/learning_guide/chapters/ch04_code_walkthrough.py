"""Chapter 4 — Complete Code Walkthrough & Repository Architecture."""
from __future__ import annotations

from typing import Any, Dict


def render_ch04(ctx: Dict[str, Any]) -> str:
    tf = ctx["tracked_files"]
    api = ctx["api_totals"]
    art = ctx["summary"]["artifacts"]
    sha = ctx["live_source_tree_sha256"]
    ds = ctx["summary"]["dataset"]

    return f"""# Chapter 4 — Complete Code Walkthrough & Repository Architecture

This chapter turns the entire `pmu_fsa` repository from an intimidating folder of `{tf["total_tracked"]}` tracked files into a crystal-clear, modular engineering map. For space and readability, this chapter explains the architecture, pipeline flow, entry points, provenance rules, and core files substantively; the **exhaustive tracked-file inventory** is generated live in **Appendix B**, and the **exhaustive AST-extracted API reference** of all **{api["modules"]} modules, {api["classes"]} classes, {api["methods"]} methods, and {api["functions"]} functions** lives in **Appendix C**.

---

## 4.1 Annotated Repository Tree & Subsystem Responsibilities

```text
btp-early-pmu-fsa/
├── configs/
│   └── default_50hz.yaml              # Canonical 50.0 Hz IEEE 39-bus benchmark configuration
├── src/pmu_fsa/                       # Installable Python library (29 modules, 4 subpackages + 2 core utils)
│   ├── simulation/                    # IEEE 39-bus data, NR AC power flow, Kron RK45 ODE, RES, PMU, validator
│   ├── features/                      # Strictly causal pre-nadir window slicer & 14-feature PMU extractor
│   ├── models/                        # 10 regressors, 9 classifiers, Platt/PAVA calibrators, Split Conformal/CQR
│   ├── evaluation/                    # Grouped CV, OOD, matched-noise, delay, COI gap, Holm stats, latency, SHAP/perm
│   ├── pipeline/                      # ExperimentConfig YAML loader & programmatic ExperimentPipeline runner
│   ├── provenance.py                  # Content-based source_tree_sha256 across 42 result-source files
│   └── quantize.py                    # Cross-OS float rounding (features: 9 dec/6 sig; nadir: 9 dec; t_nadir: 4 dec)
├── scripts/                           # 11 CLI orchestration, training, evaluation, figure, summary & PDF scripts
├── tests/                             # {art["test_count"]} automated tests ({art["unit_test_count"]} unit/integration + {art["e2e_test_count"]} 5-tier E2E)
├── data/
│   ├── manifest.json                  # SHA-256 checksums for all 1,510 raw/processed files + 15/15 validator checks
│   ├── processed/                     # Committed 14-feature matrices (features.csv/.npz + w0.5/1.0/1.5/2.0 windows)
│   ├── raw/                           # (Gitignored) 750 observable PMU-only .npz waveforms
│   └── raw_sim/                       # (Gitignored) 750 internal rotor-state ODE .npz waveforms
├── models/                            # 23 serialized .joblib models + training_metrics.json & model_metadata.json
├── results/
│   ├── summary.json                   # SINGLE SOURCE OF TRUTH (SSOT) consumed by render_docs.py & tests
│   ├── tables/                        # {art["table_csv_count"]} CSV + {art["table_md_count"]} Markdown empirical tables
│   ├── figures/                       # {art["figure_count"]} dual high-DPI PNG + vector PDF publication figures
│   ├── dataset_quality_report.md      # Human-readable 15/15 Check audit report
│   └── evaluation_report.md           # Automated master benchmark report
├── docs/
│   ├── templates/                     # 4 Jinja-like {{key}} SSOT templates (README, Paper, Slides, Project Guide)
│   ├── vendor/                        # Offline vendored marked.min.js + MathJax tex-svg.js (zero internet needed!)
│   ├── references_verified.json/.md   # 34-entry CrossRef/DOI/primary-PDF verified bibliography registry
│   ├── IEEE_BTP_Research_Paper.md/.pdf# Rendered 9-section IEEE manuscript (14 pages)
│   ├── BTP_Final_Presentation.html/.pdf# Rendered 20-slide HTML/PDF deck
│   └── learning_guide/                # THIS complete beginner-to-advanced textbook, generator, SVGs & PDF!
├── reports/                           # Historical & master-audit verification records (read-only audit trail)
├── Makefile, pyproject.toml, requirements.txt, requirements.lock, CITATION.cff, CONTRIBUTIONS.md, LICENSE
```

### Five Clean Subsystems Inside `src/pmu_fsa/`

| Subpackage / Module | Primary Responsibility | Strict Architectural Boundary |
|---|---|---|
| `pmu_fsa.simulation` | Builds IEEE 39-bus `Y_bus`, solves NR AC power flow, applies Approach B RES derating, integrates 30-state Kron `RK45` ODEs with post-lag non-windup limits, emulates 50-fps C37.118-style PMU streams, orchestrates all 750 scenarios, and verifies 15 automated quality checks | Writes internal rotor states *only* to `data/raw_sim/` and observable bus PMU arrays *only* to `data/raw/` |
| `pmu_fsa.features` | Slices strict pre-nadir causal windows `[t0, t0 + T_obs]` (`< t_nadir - 1e-6 s`) and computes the 14 canonical features (with wrap-safe angle math and causal 5-pt backward OLS ROCOF) | Programmatically blocked from reading `raw_sim/` or `metadata` truth fields; calls `quantize_feature()` on every output |
| `pmu_fsa.models` | Implements all 10 nadir regressors, 5 direct classifiers, 4 two-stage Platt/PAVA calibrated classifiers, Brier/ECE/reliability metrics, Unweighted & Locally-Weighted Split Conformal predictors, and Romano CQR | Enforces physical clip `[45.0, 50.5] Hz`, `A > 0` Platt monotonicity, `StandardScaler` target scaling on MLP/SVR, and disjoint `val` conformal calibration |
| `pmu_fsa.evaluation` | Runs nested `GroupKFold` grouped CV (`LOGO`/`LOLO`/`LORO`), OOD regime audits, matched vs. clean-mismatched noise trials, `0–200 ms` detection-delay & pre-event baseline sweeps, COI-vs.-PMU gap, feature importance/ablations, Holm permutation tests, OOF-locked threshold selection, and 6-stage desktop latency profiling | Never leaks `test` or `ood_test` into hyperparameter search, calibration, conformal scaling, or threshold locking |
| `pmu_fsa.pipeline`, `provenance`, `quantize` | Parses `configs/default_50hz.yaml` into `ExperimentConfig`, fingerprints all `{tf["result_source_count"]}` result-source files into `source_tree_sha256`, and quantizes generated floats for cross-OS reproducibility | Guarantees Windows, Linux, and macOS reproduce identical CSV hashes (`lineterminator="\\n"`) and tree splits |

---

## 4.2 All 11 CLI Entry Points & End-to-End Pipeline Flow

Every experiment in this repository is executed through `scripts/`. Running the master orchestrator `scripts/run_all.py` chains Stages 1 through 7 in exact dependency order:

| Stage | CLI Script (`scripts/`) | Reads | Writes / Outputs | Typical Role |
|---:|---|---|---|---|
| **Master** | `run_all.py` | `configs/default_50hz.yaml` | Invokes all stages below in sequence | One-command full end-to-end reproduction (supports `--skip-simulation`, `--skip-reserve-study`, `--with-figures`) |
| **1** | `run_simulations.py` | `configs/default_50hz.yaml` | `data/raw/*.npz`, `data/raw_sim/*.npz`, `data/manifest.json`, `results/dataset_quality_report.md` | Simulates all 750 IEEE 39-bus contingencies in parallel (`--validate` runs all 15 checks) |
| **2** | `extract_features.py` | `data/raw/*.npz`, `data/manifest.json` | `data/processed/features*.{{csv,npz}}` (4 windows: `0.5, 1.0, 1.5, 2.0 s`) | Extracts strictly causal 14-feature tables with LF line endings and verifies Check 14 causality |
| **3** | `train_models.py` | `data/processed/features.csv` | `models/*.joblib` (23 files), `models/training_metrics.json`, `results/tables/nadir_regression.csv`, `security_classification.csv`, `hyperparameter_tuning.csv` | Runs matched `train -> val` tuning, refits on `train + val`, trains 5-fold OOF Platt & PAVA calibrators + conformal predictors |
| **4** | `run_reserve_study.py` | `configs/default_50hz.yaml`, `data/processed/` | `results/tables/reserve_adequacy_sweep.csv`, `reserve_adequacy_models.csv`, `rating_basis_sensitivity.csv` | Runs the 4-margin (`10%, 15%, 20%, Nameplate only`) crossover sweep (`3,000+` sims) + MVA-vs.-capability sensitivity |
| **5** | `evaluate_all.py` | `data/raw/`, `data/raw_sim/`, `data/processed/`, `models/` | Remaining ~45 CSV/MD tables in `results/tables/`, `results/evaluation_report.md` | Runs all 12 scientific benchmarks (Grouped CV, OOD, Noise, Delay, COI gap, Conformal, Thresholds, Stats, Ablations, Latency) |
| **6** | `generate_figures.py` | `results/tables/*.csv`, `results/summary.json`, `data/raw*` | `results/figures/fig01..fig17.{{png,pdf}}` | Renders all 17 dual PNG (300 DPI) + vector PDF publication figures |
| **7a** | `build_summary.py` | `results/tables/*.csv`, `data/manifest.json`, `models/training_metrics.json`, `tests/` | `results/summary.json` | Aggregates every empirical metric, CI, p-value, latency, and provenance hash into the Single Source of Truth |
| **7b** | `render_docs.py` | `results/summary.json`, `docs/templates/*.tmpl` | `README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, `scripts/generate_project_guide.py` | Substitutes all `2,418` `{{{{...}}}}` placeholders deterministically (`--check` fails CI if any doc drifts!) |
| **7c** | `build_pdfs.py` | Rendered Paper, Slides, and `generate_project_guide.py` | `docs/IEEE_BTP_Research_Paper.pdf`, `docs/BTP_Final_Presentation.pdf`, `BTP_Complete_Project_Guide.pdf` | Offline headless Chrome/Chromium PDF builder using `docs/vendor/{{marked.min.js,tex-svg.js}}` |
| **7d** | `generate_project_guide.py` | `results/figures/*.png` (rendered from `.tmpl`) | `BTP_Complete_Project_Guide.pdf` (compact 17-page executive project guide) | Complemented and expanded into a full zero-prerequisites textbook by `docs/learning_guide/` |

---

## 4.3 Configuration, Provenance (`source_tree_sha256`), Cross-OS Quantization & SSOT

A common failure in student ML projects is **silent drift**: someone edits a script, forgets to re-run one figure, and hand-types outdated numbers into the paper. `pmu_fsa` defeats silent drift with **four interlocking engineering mechanisms**:

1. **Validated YAML Configuration (`configs/default_50hz.yaml` $\\to$ `ExperimentConfig` at `pipeline/run_experiments.py:103-191`):** Every key in `default_50hz.yaml` (including `train_ratio`, `val_ratio`, `test_ratio`, `model_type`, `calibration`, `manifest_file`, `dataset_report_file`) maps cleanly onto typed dataclass fields, and any misspelled or unknown YAML key emits an explicit `UserWarning` instead of being silently dropped.
2. **Content-Based Provenance (`src/pmu_fsa/provenance.py:22-81`):** `source_tree_sha256()` hashes the relative POSIX path and LF-normalized content of all **`{tf["result_source_count"]}` result-source files** (`src/pmu_fsa/**/*.py`, `configs/*.yaml`, `requirements.lock`, and the 8 computation scripts in `scripts/`). Currently:
   ```text
   source_tree_sha256 = {sha}
   ```
   Both `data/manifest.json` and `results/summary.json` record this hash, and `tests/test_provenance.py` recomputes it live! Because `docs/` (including `docs/learning_guide/`) and `tests/` are *excluded* from `RESULT_SOURCE_GLOBS`, editing documentation or tests never falsely invalidates verified simulation hashes.
3. **Cross-OS Determinism (`src/pmu_fsa/quantize.py:1-34` + `lineterminator="\\n"`):** Different CPUs and BLAS/libm libraries differ in the 12th–15th decimal digit (`~1e-12`). Left unrounded, those tiny bits flip CART split thresholds across Windows/macOS/Linux! `quantize_feature()` rounds every feature once at creation to `9` decimals and `6` significant digits (`1e-6` relative — 1,000× finer than PMU noise), `quantize_target()` rounds nadir to `1e-9 Hz` and `t_nadir` to `0.1 ms`, and all 26 `.to_csv()` calls pass `lineterminator="\\n"` so SHA-256 checksums in `data/manifest.json` match bit-for-bit on every OS!
4. **Single Source of Truth (`results/summary.json` $\\to$ `scripts/render_docs.py`):** Four main project documents are never hand-edited directly—they are rendered from `docs/templates/*.tmpl` using `results/summary.json`, and `make check-docs` + `tests/test_doc_consistency.py` verify byte-for-byte sync and check that every empirical number and Holm significance claim matches `summary.json`!

---

## 4.4 Honest Separation of Canonical Source vs. Generated, Binary & Historical Artifacts

New contributors often ask: *"Which files should I edit, and which files are auto-generated outputs?"* Never guess—use this strict four-way classification:

| Artifact Class | Exact Repository Paths | Should You Hand-Edit? | How It Is Updated / Checked |
|---|---|---|---|
| **1. Canonical Source & Config** | `src/pmu_fsa/**/*.py`, `configs/default_50hz.yaml`, `scripts/*.py` (except `generate_project_guide.py`), `tests/**/*.py`, `docs/templates/*.tmpl`, `docs/references_verified.json`, `docs/learning_guide/*` | **YES** (carefully, with tests!) | Guarded by `pytest`, `source_tree_sha256`, and `render_docs.py --check` |
| **2. Generated Text / Data / Rendered Docs** | `data/manifest.json`, `data/processed/*.{{csv,npz}}`, `results/summary.json`, `results/tables/*`, `results/*.md`, `README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, `scripts/generate_project_guide.py` | **NO** — generated deterministically! | Re-generated by `run_all.py`, `build_summary.py`, and `render_docs.py` |
| **3. Generated Binary Artifacts** | `models/*.joblib` (23 pickles), `results/figures/fig*.{{png,pdf}}` (34 files), `docs/*.pdf`, `BTP_Complete_Project_Guide.pdf`, `docs/learning_guide/BTP_Complete_Learning_Guide.pdf`, gitignored `data/raw/*.npz` & `data/raw_sim/*.npz` | **NO** — binary outputs! | Re-generated by `train_models.py`, `generate_figures.py`, `build_pdfs.py`, and `build_learning_guide.py` |
| **4. Historical / Audit Trail & Vendored Assets** | `reports/*.md`, `reports/master_audit/*.md`, `docs/vendor/{{marked.min.js,tex-svg.js}}` | **DO NOT MODIFY** | Immutable engineering provenance & offline third-party JS libraries |

---

## 4.5 Substantive Walkthrough of Core Source, Config, and Test Files

Rather than dumping dry lists here (see **Appendix B** and **Appendix C** for complete catalogs), let us trace *how the key files actually work internally*:

1. **`src/pmu_fsa/simulation/dynamic_engine.py` (`1,325` lines):** The physics heart of the project. `build_ybus()` stamps all 46 branches (including off-nominal transformer taps `a` on the `from` side and $\\pi$-model line charging susceptances `b/2`). `solve_power_flow()` executes vectorized Newton–Raphson with mismatch check `< 1e-11`. `DynamicSimulator.simulate()` runs pre-fault `[0, t0]`, switches to `_build_post_disturbance_kron()` (6-iter constant-$P$ active conductance loop with `max(|V|^2, 0.65)` floor), integrates post-fault `[t0, 10.0]` via `RK45` (`dense_output=True`), refines `(f_nadir, t_nadir)` with bounded Brent minimization, and returns cleanly separated simulator arrays + audit metadata.
2. **`src/pmu_fsa/simulation/dataset_validator.py` (`1,103` lines):** Implements all **15 automated quality checks**: file completeness, non-empty waveforms, uniform `dt`, zero NaN/Inf and strict channel separation (Check 4 asserting zero rotor keys in `data/raw/`), exact COI label agreement, zero duplicate IDs, MD5 partition-rule consistency and SHA-256 partition hashes (`scenario_ids_sha256`) with zero overlap, canonical 14-column schema, Check 14 strict pre-nadir causality across all 4 windows, and **Check 15** independent verification that applied `P_m` never exceeds `P_max(t)` or unit `S_mva` (or `sqrt(S^2 - Q0^2)` when `rating_basis=="capability"`), plus `saturated_scenario_count` and nadir arrest verification.
3. **`src/pmu_fsa/features/window_slicer.py` (`351` lines) & `extractor.py` (`1,047` lines):** `extract_causal_window()` slices indices where `t0 - 1e-6 <= timestamps <= t0 + T_obs + 1e-6`, raising or flagging non-causal windows when `strict_nadir=True` and `t_end >= t_nadir - 1e-6`. `FeatureExtractor` computes all 14 features purely from `pmu_sys_frequency`, `bus_frequencies`, and `voltage_angles`, wrapping every angle difference onto `[-180, 180)` deg before taking maxima so $179^\\circ \\to -179^\\circ$ never looks like a $358^\\circ$ spike!
4. **`src/pmu_fsa/models/calibrated_gb.py` (`928` lines) & `conformal.py` (`734` lines):** `CalibratedGBDTClassifier` (and its subclass `CalibratedRidgeClassifier`) encapsulates the entire regress-then-calibrate + uncertainty lifecycle: `base_regressor_` (refit on `train + val`), 5-fold stratified OOF `calibrator_` (Platt `LogisticRegression(C=1e3)` or pooled `_pava_isotonic()`), plus proper-train `split_base_model_` paired with disjoint-`val` `split_conformal_`, `lw_conformal_`, and `cqr_conformal_`.
5. **`src/pmu_fsa/evaluation/grouped_cv.py` (`776` lines) & `noise_stress.py` (`976` lines):** `GroupedCVEvaluator` orchestrates leak-free outer `GroupKFold` splits with strict nested inner-group hyperparameter selection for Ridge, Poly, CART, RF, GBDT, HGB, target-scaled MLP, and SVR. `MeasurementNoiseBenchmark` injects disjoint scenario-grouped Gaussian PMU noise across 5 trials (`0–20 mHz`), contrasting matched-noise Ridge (`RIDGE_NOISE_ALPHA_GRID` starting at `1e-4`) against clean-mismatched Ridge and verifying 5-pt vs. 26-pt OLS ROCOF variance suppression.
6. **`tests/test_provenance.py`, `tests/test_doc_consistency.py`, `tests/test_validator_mutations.py`, and `tests/test_objective1_fixes.py`:** Together with the remaining 18 test files, these act as an automated scientific referee—mutating individual scenarios to prove every validator check *can* fail, checking every single empirical number in the rendered docs traces to `summary.json`, and blocking regressions in grouped CV target scaling, Platt CLI honoring, and Check 15 enforcement!

> **[Quick Self-Check]** Suppose you edit a typo inside `docs/learning_guide/BTP_Complete_Learning_Guide.md` or add a new unit test in `tests/test_simulation.py`. Will `source_tree_sha256` change? What if you change `RIDGE_NOISE_ALPHA_GRID` in `src/pmu_fsa/evaluation/noise_stress.py`? *(Answer: Editing `docs/` or `tests/` leaves `source_tree_sha256` unchanged because neither is in `RESULT_SOURCE_GLOBS`; editing `src/pmu_fsa/evaluation/noise_stress.py` immediately changes `source_tree_sha256`, signaling that downstream results must be regenerated!)*
"""
