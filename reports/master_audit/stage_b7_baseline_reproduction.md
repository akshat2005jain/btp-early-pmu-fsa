# Stage B7 — Clean Baseline Reproduction of Unmodified `4418b86`

- **Audit Stage**: Stage B7 (Pre-Fix Independent Baseline Reproduction)
- **Target Commit**: `4418b86f0e6b7587f3d5a4e156978f59ac7a08e2` (`main`, PR #4 head)
- **Isolation Method**: `git archive 4418b86` extracted to `/tmp/btp_repro_4418b86`, initialized as a clean standalone git repo, with all pre-existing `data/`, `models/`, and `results/` directories **deleted** prior to execution (zero pre-existing binary/CSV/NPZ artifacts consumed). `/tmp/btp_repro_4418b86` was removed after all metrics, diffs, and logs were captured.
- **Main Workspace Touch Check**: Zero edits to any source, config, test, data, model, or results file in `/Users/akshat/Desktop/btp-early-pmu-fsa` (report written solely to `reports/master_audit/stage_b7_baseline_reproduction.md`).
- **Baseline Snapshot Integrity**: Verified all 18 files in `scratch/baseline_4418b86/` (`summary.json`, `manifest.json`, and 16 CSVs) match tracked `4418b86` byte-for-byte (`mismatches = 0`).
- **Full Pipeline Log**: `/Users/akshat/.gemini/antigravity/brain/05396a5d-356d-493a-887a-bf8cb7ee98fa/scratch/b7_repro_4418b86.log`
- **Machine-Readable Comparison Dump**: `/Users/akshat/.gemini/antigravity/brain/b4b0e9d7-a085-4fee-844a-b17335f2a2f3/scratch/b7_comparison.json`

---

## 1. Execution Environment & Command Record

| Property | Shipped `4418b86` Baseline | Clean macOS Reproduction (`B7`) |
| --- | --- | --- |
| **OS / Platform** | `Windows-10-10.0.26200-SP0` | `macOS-26.6.1-x86_64-i386-64bit` |
| **CPU Brand (`summary.json`)** | `unknown` (Windows empty `platform.processor()`) | `Intel Core i7-9750H CPU @ 2.60GHz` (12 logical cores) |
| **Python** | `3.9.25` | `3.9.6` (`.venv`, Clang 21.0.0) |
| **NumPy / SciPy / scikit-learn / pandas / matplotlib / joblib** | `2.0.2` / `1.13.1` / `1.6.1` / `2.2.3` / `3.9.4` / `1.5.3` | `2.0.2` / `1.13.1` / `1.6.1` / `2.2.3` / `3.9.4` / `1.5.3` (**identical**) |
| **`pmu_fsa` import path** | Repo `src/pmu_fsa` | `/private/tmp/btp_repro_4418b86/src/pmu_fsa/__init__.py` |
| **`source_tree_sha256`** | `59661b6fa9b45a90a22a28e7a5259b6074952f8ea1a6e0a70e8b38f3ed6f6f6c` | `59661b6fa9b45a90a22a28e7a5259b6074952f8ea1a6e0a70e8b38f3ed6f6f6c` (**exact match**) |
| **Browser (offline PDF build)** | Windows Chromium (PR #4) | `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome` (`158.0.8127.108`) |

### Commands Executed & Exit Codes

1. **Full End-to-End Pipeline** (`2026-12-06T19:05:16Z` → `2026-12-06T19:33:53Z`):
   ```bash
   PYTHONPATH=src /Users/akshat/Desktop/btp-early-pmu-fsa/.venv/bin/python3 \
     scripts/run_all.py --config configs/default_50hz.yaml --with-figures
   ```
   - **Exit Code**: `0`
   - **Total Wall-Clock Duration**: **`1,712 s` (`28m 32s`)** (note: ran concurrently with sibling Stage B audit workers on the 6-core laptop)
   - **Warnings Emitted**: `16` total, all `sklearn.exceptions.ConvergenceWarning: lbfgs failed to converge (status=1)` from `MLPRegressor` (matching `reports/final_verification.md` §2).

2. **Documentation Synchronization Gate**:
   ```bash
   PYTHONPATH=src /Users/akshat/Desktop/btp-early-pmu-fsa/.venv/bin/python3 scripts/render_docs.py --check
   ```
   - **Exit Code**: `0` — `PASS: all 4 rendered docs match summary.json byte-for-byte [README.md (246), docs/IEEE_BTP_Research_Paper.md (971), docs/BTP_Final_Presentation.html (513), scripts/generate_project_guide.py (603)]` (`2,333` placeholders total).

3. **Targeted Integrity / Provenance / Mutation Tests in `/tmp/btp_repro_4418b86`**:
   ```bash
   PYTHONPATH=src /Users/akshat/Desktop/btp-early-pmu-fsa/.venv/bin/python3 -m pytest \
     tests/test_provenance.py tests/test_doc_consistency.py tests/test_quantize.py \
     tests/test_validator_mutations.py -q -p no:cacheprovider
   ```
   - **Exit Code**: `0` — **`30 passed, 13 warnings in 13.06s`**.

4. **Offline PDF Generation on macOS**:
   ```bash
   PYTHONPATH=src /Users/akshat/Desktop/btp-early-pmu-fsa/.venv/bin/python3 scripts/build_pdfs.py
   ```
   - **Exit Code**: `0` in **`33 s`** (strictly offline via `--proxy-server=http://127.0.0.1:9`, vendored `marked.min.js` + `tex-svg.js`).
   - **Outputs**: `docs/IEEE_BTP_Research_Paper.pdf` (`7,137,784 B`), `docs/BTP_Final_Presentation.pdf` (`7,799,675 B`), `BTP_Complete_Project_Guide.pdf` (`6,815,610 B`). **Critical layout regression detected in the paper PDF — see Finding `F-B7-03` below.**

### Per-Stage Wall-Clock Breakdown (`run_all.py`)

| Stage | Script / Action | Start (IST) | Wall-Clock (s) | Key Output |
| --- | --- | --- | ---: | --- |
| Startup | Python/config bootstrap | `00:35:16` | `11.4` | Verified `pmu_fsa` in `/private/tmp/btp_repro_4418b86` |
| Stage 1 | `scripts/run_simulations.py --clean --validate` (750 scenarios, 8 workers) | `00:35:27.4` | `215.1` (`3m 35s`) | 750 raw PMU + 750 raw ODE `.npz`; `15/15` checks PASS (`19.5 s` validation) |
| Stage 2 | `scripts/extract_features.py --all-windows --strict-nadir --save-csv` + re-validation | `00:39:02.5` | `39.4` | 5 windows (`0.5, 1.0, 1.5, 2.0 s` + default `1.0 s`), `N=750` (`749` at `2.0 s`) |
| Stage 3 | `scripts/train_models.py --model-type all --calibration platt` + summary tables | `00:39:41.9` | `154.0` (`2m 34s`) | 23 `.joblib` + 2 JSONs (`train=148, val=70, test=52`) |
| Stage 4 | `scripts/evaluate_all.py` (all benchmarks, CIs, grouped CV, noise, delay, conformal) | `00:42:15.8` | `847.4` (`14m 07s`) | 50+ tables + `evaluation_report.md` (Grouped CV `298.9 s`, Noise `188.5 s`, Delay `77.5 s`) |
| Stage 4B | `scripts/run_reserve_study.py` (4 margins + MVA vs. MW capability) | `00:56:23.2` | `351.6` (`5m 52s`) | `reserve_adequacy_{sweep,models}.csv`, `rating_basis_sensitivity.csv` (`98.4 s`) |
| Stage 5 | `scripts/generate_figures.py` | `01:02:14.9` | `86.0` (`1m 26s`) | 17 PNG + 17 PDF (`34` non-empty files) |
| Stage 6 | `build_summary()` + `render_all_docs()` | `01:03:40.8` | `12.7` | `summary.json` (`12.68 s`) + 4 rendered docs (`0.05 s`, `2,333` placeholders) |
| **Total** | **End-to-end clean reproduction** | `00:35:16` | **`1,712`** (`28m 32s`) | **Exit code `0`** |

---

## 2. Rigorous Before/After Comparison vs. Shipped `4418b86` Baseline

### 2.1 Dataset Manifest (`data/manifest.json`) & Processed Feature Matrices

| Check / Metric | Shipped `4418b86` (Windows Py 3.9.25) | Clean Repro (macOS Py 3.9.6) | Verdict |
| --- | --- | --- | --- |
| `all_passed` / checks passed | `True` (`15/15`) | `True` (`15/15`) | **EXACT MATCH** |
| Checks `1` through `14` (full JSON dicts) | All 14 checks PASS | All 14 checks **deep-equal** | **BIT-EXACT** |
| Total scenarios / ID / OOD | `750` (`270` ID: `148/70/52`; `480` OOD: `180/180/120`) | `750` (`270` ID: `148/70/52`; `480` OOD: `180/180/120`) | **BIT-EXACT** |
| Class counts (`secure_1` / `insecure_0`) | `329` / `421` | `329` / `421` | **BIT-EXACT** |
| Nadir distribution (`min` / `median` / `mean` / `max` Hz) | `48.1983` / `49.4442` / `49.3956` / `49.9201` | `48.1983` / `49.4442` / `49.3956` / `49.9201` | **BIT-EXACT** |
| `t_nadir` (`min` / `median` / `max` s) | `2.94` / `3.2864` / `4.0666` | `2.94` / `3.2864` / `4.0666` | **BIT-EXACT** |
| Check 14 causal counts (`1.0 s` / `2.0 s`) | `750/750` (`100.0%`) / `749/750` (`scen_gen39_loss1000_ren40_ld110_000`) | `750/750` (`100.0%`) / `749/750` (`scen_gen39_loss1000_ren40_ld110_000`) | **BIT-EXACT** |
| Check 15 `saturated_scenario_count` / `non_arresting_count` | `272` / `0` | `272` / `0` | **BIT-EXACT** |
| Check 15 `max_pm_over_nameplate_mw` / `nameplate_violations` | `0.0 MW` / `0` | `0.0 MW` / `0` | **BIT-EXACT** |
| Check 15 `max_pm_excess_pu` (pre-clip vs `0.01 pu` tol) | `0.007944213125` | `0.007944213105` (Δ = `-2.0e-11 pu`; Linux = `0.007944213093`) | **JUSTIFIED ULP** (`2e-11 pu`) |
| `data/processed/features*.csv` (all 5 files) | LF in git (`04390b39...`) | **Byte-identical** to git LF (`max_diff = 0.0`, 0 diff cols) | **BIT-EXACT** (manifest hash bug `F-B7-01`) |
| `data/processed/features*.npz` (all 5 files) | `97,691 B`, ZIP `create_system=0` | `97,691 B`, **all `.npy` payloads & ZIP CRCs bit-identical**, `create_system=3` | **ARRAY BIT-EXACT** (ZIP OS byte differs) |
| `dataset_aggregate_sha256` (1,500 raw `.npz` + 10 processed) | `dad710b5...` | `f52a2de7...` (Linux = `a4c6fd5c...`) | **JUSTIFIED** (raw ODE ULP + ZIP header) |
| `source_tree_sha256` | `59661b6fa...` | `59661b6fa...` | **BIT-EXACT** |

### 2.2 Canonical Summary (`results/summary.json` — All 23 Sections, 9,920 Leaf Keys)

Across **all 9,920 leaf keys** of `results/summary.json`:
- **`9,667 / 9,920` (`97.45%`) are 100% EXACTLY IDENTICAL.**
- **`0` unexpected discrepancies** outside the 4 classified categories below!

| Top-Level Section | Total Keys | Exact Equal | Diff Keys | Diff Classification |
| --- | ---: | ---: | ---: | --- |
| `ablation` | 172 | **172** | 0 | Bit-exact |
| `artifacts` | 6 | **6** | 0 | Bit-exact (`test_count=304`) |
| `classification` | 338 | **338** | 0 | Bit-exact (all 9 classifiers, ID & OOD) |
| `coi_gap` | 98 | **98** | 0 | Bit-exact |
| `detection_delay` | 2,520 | **2,520** | 0 | Bit-exact (incl. delay-augmented Ridge) |
| `interpretability` | 118 | **118** | 0 | Bit-exact |
| `intervals` | 450 | **450** | 0 | Bit-exact (Split, LW-Conformal, CQR) |
| `noise` | 1,299 | **1,299** | 0 | Bit-exact (matched & mismatched) |
| `ood` | 200 | **200** | 0 | Bit-exact (Ridge & GBDT across all regimes) |
| `reliability_bins` | 57 | **57** | 0 | Bit-exact |
| `sampling_rate` | 20 | **20** | 0 | Bit-exact |
| `schema_version` | 1 | **1** | 0 | Bit-exact |
| `sparse_pmu` | 19 | **19** | 0 | Bit-exact |
| `threshold_sweep` | 209 | **209** | 0 | Bit-exact |
| `threshold_validation` | 758 | **758** | 0 | Bit-exact (`tau=0.66`, Clopper–Pearson) |
| `dataset` | 199 | 197 | 2 | 1 ULP (`max_pm_excess_pu`: `2e-11 pu`) + 1 hash (`aggregate_sha256`) |
| `environment` | 30 | 22 | 8 | Expected OS/CPU/Python/git/timestamp (`cpu_brand`: `unknown` → `Intel Core i7-9750H CPU @ 2.60GHz`) |
| `latency` | 70 | 5 | 65 | Expected desktop wall-clock timing |
| `hyperparameter_tuning` | 104 | 101 | 3 | MLP only (`val` MAE `3.334` → `2.743 mHz`; selected params identical `[64, 64], alpha=0.01`) |
| `regression` | 869 | 842 | 27 | 10 `infer_ms` timing + 17 MLP-only metrics (`test_mae_mhz`: `3.2` → `2.7`; all other 9 models exact) |
| `grouped_cv` | 780 | 737 | 43 | MLP-only LOGO/LOLO/LORO (all other 15 models/classifiers exact) |
| `reserve_study` | 742 | 686 | 56 | 52 MLP-only metrics + 4 `best_id_model` flips (all other 8 models + all physics counts + rating-basis exact) |
| `statistics` | 861 | 812 | 49 | 45 MLP pairwise rows + 4 Holm rank-cascade fields (`analytical` OOD `p_holm`: `0.0336` → `0.0168`) |
| **Total** | **9,920** | **9,667** | **253** | **`9` env/meta + `1` physics ULP + `75` timing + `168` MLP/downstream + `0` unexpected** |

Additionally:
- `models/conformal_diagnostics.json`: **100% identical** (`True`).
- `models/training_metrics.json`: `2,397` leaf keys — only `59` MLP/timing diffs + `4` expected env/hash metadata fields (`features_sha256`, `git_commit`, `platform`, `python`); **0 non-MLP numeric diffs**.
- `results/figures/`: All `34` files (`17` PNG + `17` PDF) regenerated cleanly, zero missing, zero empty.

### 2.3 All 55 CSV Tables in `results/tables/` (Deep-Dive on 11 Required Tables)

Across all **55 shipped CSV tables**:
- **`38 / 55` CSV tables are 100% BYTE-FOR-BYTE IDENTICAL** (zero diff even before newline normalization).
- **`17 / 55` CSV tables differ**, cleanly partitioned into:
  - **4 pure wall-clock latency tables**: `latency_model_comparison.csv`, `latency_profile.csv`, `latency_stages.csv`, `latency_trials.csv`.
  - **1 OS/timing prose table**: `limitations_and_assumptions.csv` (Row 6 only: `Desktop Windows ... 0.90 ms (4.5%)` → `Desktop Darwin ... 3.90 ms (19.5%)`).
  - **2 sub-`1e-13` ULP floating-point tables**: `learning_curve.csv` (`brier_mean` max `7.20e-15`, `ece_mean` max `1.61e-14`) and `multiseed_stability.csv` (Row 3 `calibrated_gb_platt` `ece_mean` max `9.30e-15`, `ece_std` max `7.10e-15` — matches Linux `final_verification.md` §4).
  - **10 MLP-and-downstream tables**: `nadir_regression.csv` (also `Inference (ms/scen)` for all 10 models), `hyperparameter_tuning.csv`, `model_configurations.csv`, `grouped_cv_folds.csv`, `grouped_cv_summary.csv`, `reserve_adequacy_models.csv`, `reserve_adequacy_sweep.csv`, `statistical_tests_regression.csv`, `statistical_tests_regression_ridge.csv`, `statistical_tests_regression_ood.csv`.

#### Detailed Status of the 11 Explicitly Audited Key CSV Tables

| # | CSV Table | Status | Exact Findings vs. Shipped `4418b86` |
| --- | --- | --- | --- |
| 1 | `nadir_regression.csv` | `MLP + timing only` | **9/10 regressors** (`Mean`, `Physics SFR`, `Poly Swing`, `Ridge`, `DT`, `RF`, `GBDT`, `HGB`, `SVR`) match **to 0.0000** across Val MAE, Test MAE, RMSE, Bias, Median AE, P95 AE, $R^2$, Bootstrap CI. Only `MLP Regressor` differs (`Val MAE 3.3→2.7 mHz`, `Test MAE 3.2→2.7 mHz`, `RMSE 4.3→3.6 mHz`, `R² 0.9997→0.9998`), plus `Inference (ms/scen)` across all 10 rows (3.3–7.3x slower under concurrent macOS load). |
| 2 | `security_classification.csv` | **BYTE-IDENTICAL** | All 9 classifiers identical to last bit (ID & OOD). |
| 3 | `grouped_cv_summary.csv` | `MLP only` | **45/48 rows identical** (all non-MLP regressors & all 7 classifiers across LOGO/LOLO/LORO). Only the 3 MLP rows diverge sharply (see §2.4). |
| 4 | `reserve_adequacy_sweep.csv` | `MLP + Best_ID only` | **36/39 columns identical** across all 4 margins (`Lowest_Nadir_Hz`, `Saturated_Scenarios`, `Non_Arresting_Count`, `Max_Pm_Excess_pu`, `Secure_Count`, `Ridge_Alpha`, and every non-MLP model MAE). Only `MLP_ID_MAE_Hz`, `MLP_OOD_MAE_Hz`, and `Best_ID_Model` change (all 4 margins flip `Best_ID_Model`!). |
| 5 | `rating_basis_sensitivity.csv` | **BYTE-IDENTICAL** | Exact match (`MVA`: `272` sat., `0` non-arrest, min `48.1983 Hz`; `Capability`: `351` sat., `17` non-arrest, `6` label flips, `2` ID, min `45.8950 Hz`). |
| 6 | `uncertainty_coverage.csv` | **BYTE-IDENTICAL** | Exact match across Split Ridge, LW-Conformal Ridge, Split GBDT, CQR GBDT (ID & OOD). |
| 7 | `measurement_noise_matched.csv` | **BYTE-IDENTICAL** | Exact match across all noise tiers, matched vs. clean-mismatched, Ridge & GBDT. |
| 8 | `detection_delay_sweep.csv` | **BYTE-IDENTICAL** | Exact match across `0–200 ms`, clean & noisy, standard & delay-augmented Ridge. |
| 9 | `threshold_selection_validation.csv` | **BYTE-IDENTICAL** | Exact match (`tau=0.66` Ridge Platt, Clopper–Pearson upper bounds, Bayes cost ratios). |
| 10 | `coi_vs_pmu_gap.csv` | **BYTE-IDENTICAL** | Exact match across dense vs. 50-fps COI nadir delta and PMU observation gap. |
| 11 | `latency_model_comparison.csv` | `Desktop timing only` | Shipped Windows: Ridge `0.799 ms` (`4.0%`), GBDT `0.903 ms` (`4.5%`). Clean macOS (under concurrent load): Ridge `4.044 ms` (`20.22%`, reg `0.9065 ms`), GBDT `3.897 ms` (`19.48%`, reg `1.2665 ms`). Both `< 10 ms` compliant. |

### 2.4 Three-Way Cross-Platform MLP Sensitivity Table (Windows vs. Linux vs. macOS)

Combining shipped Windows (`4418b86`), PR #4 Linux (`reports/final_verification.md` §4), and our clean macOS x86_64 reproduction proves that **100% of substantive cross-OS metric drift originates from non-convex L-BFGS `MLPRegressor`** (amplified in `grouped_cv.py` by fitting raw `MLPRegressor` on unscaled `y ~ 49.5 Hz`, confirming `#104` `F-B4-01`):

| Metric | Shipped Windows (Py 3.9.25) | PR #4 Linux (`final_verification.md`) | Clean macOS x86_64 (Py 3.9.6) |
| --- | --- | --- | --- |
| `hyperparameter_tuning.mlp` selected | `[64, 64], alpha=0.01` (`val=3.334 mHz`) | `[64, 32], alpha=0.01` (`val=3.134 mHz`) | `[64, 64], alpha=0.01` (`val=2.743 mHz`) |
| ID Test MLP MAE / RMSE / $R^2$ | `3.2` / `4.3 mHz` / `0.9997` | `3.6` / `4.8 mHz` / `0.9996` | **`2.7`** / **`3.6 mHz`** / **`0.9998`** |
| OOD Test MLP MAE (`statistical_tests_regression_ood`) | `5.78 mHz` | `6.28 mHz` | **`7.01 mHz`** |
| OOD Ridge vs. MLP Holm $p$ / `:sig` flag | `0.4933` (`False`, n.s.) | **`0.0036*`** (`True`, significant) | **`0.0018*`** (`True`, significant) |
| OOD Ridge vs. Poly Swing Holm $p$ (rank cascade) | `0.0336*` | `0.0168*` | `0.0168*` |
| ID GBDT vs. MLP practical significance | `negligible (<5 mHz)` (`Δ=4.74`) | `negligible (<5 mHz)` (`Δ=4.33`) | **`moderate (5–20 mHz)`** (`Δ=5.22`) |
| Grouped CV **LOGO** MLP pooled / worst ($R^2$) | `52.5` / `245.5 mHz` @ **`gen_39`** (`0.5806`) | `39.0` / `194.8 mHz` @ `gen_39` (`0.7374`) | **`27.9`** / **`85.4 mHz`** @ **`gen_38`** (`0.9401`) |
| Grouped CV **LOLO** MLP pooled / worst ($R^2$) | `32.8` / `48.3 mHz` @ `loss_0.70` (`0.9250`) | `36.6` / `58.8 mHz` @ `loss_1.00` (`0.9039`) | **`108.3`** / **`277.7 mHz`** @ **`loss_1.00`** (**`-0.5164`**) |
| Grouped CV **LORO** MLP pooled / worst ($R^2$) | `9.0` / `12.2 mHz` @ `res_30pct` (`0.9953`) | `11.7` / `18.6 mHz` @ — (`0.9948`) | `10.7` / `14.7 mHz` @ **`res_10pct`** (`0.9934`) |
| Reserve `10%` MLP ID / OOD (`Best_ID_Model`) | `33.9` / `183.3 mHz` (`mlp`) | `34.4` / `153.7 mHz` (`mlp`) | **`81.5`** / `190.8 mHz` (**`lgbm`**) |
| Reserve `15%` MLP ID / OOD (`Best_ID_Model`) | `3.1` / `17.6 mHz` (`mlp`) | `3.7` / `17.7 mHz` (`linear`) | `3.5` / `18.3 mHz` (**`linear`**) |
| Reserve `20%` MLP ID / OOD (`Best_ID_Model`) | `2.7` / `5.7 mHz` (`mlp`) | `2.8` / `6.2 mHz` (`mlp`) | `3.2` / `6.5 mHz` (**`linear`**) |
| Reserve `Nameplate only` MLP ID / OOD (`Best_ID_Model`) | `3.3` / `5.3 mHz` (`linear`) | `2.6` / `5.4 mHz` (`mlp`) | `2.9` / `5.4 mHz` (**`mlp`**) |
| **All other 8 regressors + all 9 classifiers** | Reference | **Exact match** | **Exact match (0.0000 diff)** |

---

## 3. Unexpected Discrepancies & Findings (`F-B7-*`)

### `F-B7-01` (Medium) — Committed `data/manifest.json` Processed-CSV SHA-256 Mismatches Fresh Unix/macOS Git Checkouts
- **Evidence**: Comparing `data/manifest.json` `checksums_sha256.processed` against tracked files in `4418b86`:
  - All 5 `features*.csv` fail SHA-256 on disk (e.g., `features.csv`: manifest `91fbb583f005...` vs. git checkout `04390b39f677...`).
  - Hashing the macOS-reproduced `features.csv` with `\n` → `\r\n` yields `91fbb583f005...` — an **exact match** to Windows `manifest.json`.
  - Meanwhile, all 5 `features*.npz` have bit-identical `.npy` arrays and identical ZIP CRCs across Windows and macOS (`create_system=0` vs. `3` causes only the raw `.npz` archive SHA-256 to differ on regeneration).
- **Root Cause**: On Windows, `pandas.DataFrame.to_csv()` wrote CRLF (`\r\n`) before `dataset_validator.py` hashed raw file bytes into `data/manifest.json`; git subsequently normalized committed CSVs to LF via `.gitattributes` (`*.csv text eol=lf`).
- **Recommendation**: Pass `lineterminator="\n"` in `extract_features.py` when writing CSVs (and/or normalize CRLF→LF when hashing text CSVs in `dataset_validator.py`) so committed processed CSVs always match `data/manifest.json` on all OSes.

### `F-B7-02` (High) — Hardcoded `G39!` / `held-out Gen 39` in Presentation & Guide Templates Breaks Under Cross-OS MLP Drift
- **Evidence**: On macOS, MLP's worst LOGO fold shifts from `gen_39` (`245.5 mHz`) to **`gen_38` (`85.4 mHz`)**. While `README.md` (`L11`, `L58`) and `IEEE_BTP_Research_Paper.md` (`L172`) properly bind `worst_fold_id`, two rendered templates hardcode `Gen 39`:
  - `docs/templates/BTP_Final_Presentation.html.tmpl` (rendered `L654`): prints `27.9 mHz (85.4, G39!)` — factually false on macOS (`85.4 mHz` is `gen_38`).
  - `docs/templates/generate_project_guide.py.tmpl` (rendered `L534`, `L542`, `L749`): prints `27.9 mHz (85.4, G39!)` and `85.4 mHz on held-out Gen 39`.
- **Root Cause**: Missing `{{grouped_cv.logo.regression.mlp.worst_fold_id}}` placeholder in those two templates, compounded by `grouped_cv.py` fitting raw `MLPRegressor` without `TransformedTargetRegressor` (`#104` `F-B4-01`), which also causes LOLO to collapse to $R^2 = -0.5164$ (`277.7 mHz` worst fold) on macOS.
- **Recommendation**: Bind `worst_fold_id` dynamically in both templates and apply `#104` `F-B4-01` (`MLPNadirRegressor` with `TransformedTargetRegressor` in `grouped_cv.py`).

### `F-B7-03` (High) — `scripts/build_pdfs.py` Shrinks `docs/IEEE_BTP_Research_Paper.pdf` to 7 Pages (`6.7 pt` Font) on macOS Chrome 158
- **Evidence**: Verified via macOS `PDFKit` on the offline-rebuilt PDFs (`Google Chrome 158.0.8127.108`, exit `0`, `33 s`, zero raw `$`/`\text` MathJax leaks, `unknown=0`):
  - `docs/IEEE_BTP_Research_Paper.pdf`: **7 pages** (`594×841 pt` A4, `53,789` chars, `7.14 MB`) with dominant body font **`6.7 pt`** and title `13.3 pt` — vs. shipped Windows PDF **11 pages** (`53,812` chars, `6.98 MB`) with body font **`9.0 pt`** and title `17.9 pt` (~30% unintended global shrink-to-fit!).
  - `docs/BTP_Final_Presentation.pdf`: **20 pages** (`7.80 MB`, matches shipped `20` pages; `304=6`, `unknown=0`, `i7-9750H=1`).
  - `BTP_Complete_Project_Guide.pdf`: **17 pages** (`6.82 MB`, vs. shipped `16` pages; Q10 `669` chars overflows onto p. 17 due to macOS system-font metrics).
- **Root Cause**: `PAPER_HTML` CSS in `scripts/build_pdfs.py` (`L80–92`) sets `#doc { column-count: 2 }` without constraining horizontal overflow on wide tables, long monospace tokens, or MathJax SVGs; Chrome 158's `--print-to-pdf` shrink-to-fit globally scales down the entire document to fit the widest element.
- **Recommendation**: Fix `PAPER_HTML` CSS in `scripts/build_pdfs.py` (e.g., `table { table-layout: fixed; word-wrap: break-word; }`, `column-span: all` or smaller padding for wide multi-column tables, `max-width: 100%; overflow: hidden` on `mjx-container`, and verify rendered PDF page count ≈ 10–12 pages and body font ≥ `8.5–9.6 pt` via PDFKit/font inspection after Objective 1 regeneration!).

### `F-B7-04` (Low) — Concurrent Desktop Load Latency Inversion & `cpu_brand` Cross-OS Confirmation
- **Evidence**:
  - Confirmed `A2`/`F-B4-05`: on macOS, `_detect_cpu_brand()` resolves `Intel Core i7-9750H CPU @ 2.60GHz` (`unknown=0` across all 4 docs and 3 PDFs), proving shipped `unknown` was strictly a Windows `platform.processor() == ""` defect.
  - Because Stage B7 ran while sibling audit workers executed heavy Python workloads on the same 6-core laptop, median total online latency rose from `0.90 ms` (`4.5%`) to `3.90 ms` (`19.5%`) for GBDT and from `0.80 ms` (`4.0%`) to `4.04 ms` (`20.2%`) for Ridge, momentarily inverting total median order (`4.04` vs `3.90 ms`) despite Ridge's faster regressor stage (`0.9065` vs `1.2665 ms`).
- **Recommendation**: Always execute final pipeline regeneration and Stage C latency verification on an **uncontended** machine (no parallel audit/simulation workers).

---

## 4. Explicit Comparison Tolerances for Stage C (Objective 4 Cleanup Verification)

In **Stage C (Objective 4 cleanup)**, all runs occur on the **same OS, hardware, Python, and pinned library stack** (`macOS x86_64`, Python `3.9.6`, `.venv`) before vs. after behavior-preserving cleanup edits (refactoring, dead-code removal, comment/naming hygiene). Because Stage B7 proved that `quantize.py` makes every non-MLP algorithm bit-exact even *across* Windows/Linux/macOS, Stage C can enforce **strict same-machine tolerances**:

| Artifact / Metric Group | Same-Machine Stage C Tolerance | Cross-OS Reference Tolerance (Win ↔ macOS/Linux) | Justification |
| --- | --- | --- | --- |
| `data/manifest.json` Checks `1–14`, counts, nadir/time distributions | **Exact (`0`)** | **Exact (`0`)** | Deterministic grid + quantized features/labels; 100% bit-exact across all 3 OSes. |
| Check 15 `max_pm_excess_pu` (unquantized raw ODE diagnostic) | **Exact (`0`)** (`<= 1e-12 pu`) | `<= 1e-9 pu` (observed `2.0e-11 pu`) | Same OS/libm ODE trajectory is deterministic; cross-OS differs in last bits of DOP853. |
| `data/processed/features*.csv` & `features*.npz` arrays | **Exact (`0.0`, byte-identical CSV & array-identical NPZ)** | **Exact (`0.0`, LF-normalized CSV & `.npy` payloads)** | `quantize_feature` / `quantize_target` eliminates ODE ULP noise across all 3 OSes. |
| Non-MLP Regressors (`Mean`, `Physics SFR`, `Poly Swing`, `Ridge`, `DT`, `RF`, `GBDT`, `HGB`, `SVR`) — all splits, grouped CV, reserve sweep, noise, delay, ablations | **Exact (`0.0` at table precision; `<= 1e-12` raw)** | **Exact (`0.0` at 4-decimal table precision)** | Verified `0.0000` diff across all 9 non-MLP regressors on Windows, Linux, and macOS. |
| All 9 Classifiers, Calibration (`Platt`/`Isotonic`), Threshold Validation, Conformal Intervals (`Split`, `LW`, `CQR`), Rating-Basis Sensitivity, COI Gap | **Exact (`0.0` at table precision; `<= 1e-12` raw)** | **Exact (`0.0` at 4-decimal precision; `<= 1e-13` on unrounded `learning_curve`/`multiseed_stability` Brier/ECE)** | Observed `<= 1.61e-14` cross-OS diff on unrounded calibration means; `0` on all 38 exact CSVs. |
| `MLPRegressor` (once `F-B4-01` TTR fix is in place in Stage B7/Obj 1) | **Exact (`0.0`)** on same OS/BLAS with fixed seed `42` (or `<= 0.1 mHz` if BLAS thread nondeterminism appears) | **Non-exact — report explicitly** (unscaled L-BFGS drifted up to `75.5 mHz` LOLO / `47.6 mHz` 10% reserve cross-OS) | Same OS + fixed seed + single-threaded BLAS is deterministic; cross-OS BLAS ULP perturbs non-convex L-BFGS. |
| Wall-clock Latency (`latency_*.csv`, `infer_ms`, `limitations` timing) | **Uncontended median within `±25%` & `< 10 ms` compliant** (`latency_compliant_under_10ms == True`, `P99 < 20 ms`) | **Hardware-dependent** (never gate on cross-machine absolute ms; gate on `< 20 ms` frame budget) | Desktop user-space `perf_counter_ns` reflects CPU architecture, frequency scaling, and OS scheduler jitter. |
| Synchronized Docs (`render_docs.py --check`) & PDFs | **Byte-exact (`exit 0`, 0 drift)** + PDF `0` raw `$`/`\text`, body font `>= 8.5 pt`, `unknown == 0` | Same structural gates (`--check` exit `0`, PDF font/token checks) | Guarantees single-source-of-truth parity and catches Chrome shrink-to-fit (`F-B7-03`). |

---

## 5. Verdict

- **Clean Baseline Reproduction of `4418b86`**: **PASS (Exit `0`, `1,712 s`, `9,667/9,920` summary keys & `38/55` CSV tables byte-identical, `0` unexpected numerical discrepancies in `summary.json`)**.
- **Actionable Findings Surfaced (`2 High`, `1 Medium`, `1 Low`)**:
  - **`F-B7-01` (Medium)**: `data/manifest.json` Windows CRLF vs. git LF checksum mismatch on all 5 `data/processed/features*.csv`.
  - **`F-B7-02` (High)**: Hardcoded `G39!` / `held-out Gen 39` in Slides (`L654`) & Guide (`L534/542/749`) breaks on macOS (`gen_38` `85.4 mHz`), alongside severe cross-OS MLP LOLO collapse (`R²=-0.5164`), OOD Holm flip (`0.4933 -> 0.0018*`), and 4/4 reserve `Best_ID_Model` flips.
  - **`F-B7-03` (High)**: `scripts/build_pdfs.py` triggers macOS Chrome 158 shrink-to-fit on `docs/IEEE_BTP_Research_Paper.pdf`, collapsing it from **11 pages (`9.0 pt`) to 7 pages (`6.7 pt`)**.
  - **`F-B7-04` (Low)**: Concurrent desktop load inflated latency ~4.3x and inverted Ridge vs. GBDT total median (`4.04` vs `3.90 ms`), while confirming macOS resolves `cpu_brand = Intel Core i7-9750H CPU @ 2.60GHz` (`unknown=0`).
- **Workspace & Cleanup Status**: `/tmp/btp_repro_4418b86` deleted; full log retained in `scratch/b7_repro_4418b86.log`; CPU is now **completely free** for `@obj1-fixer` to run uncontended Objective 1 full regeneration and `pytest`.
