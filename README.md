# Early PMU-Based Prediction of Frequency Nadir and Security Status (`pmu_fsa`)

Reproducible 50.0 Hz IEEE 39-bus multi-area dynamic simulation, synthetic IEEE C37.118-inspired PMU emulation, strictly causal pre-nadir feature extraction, calibrated security assessment, locally-weighted split conformal uncertainty quantification, and reserve-adequacy model-selection benchmark at a `49.50 Hz` security threshold (CERC IEGC 2023 Annexure-2 Clause 6(b), `0.10 Hz` above the Reg. 29(12) Table 2 Stage-1 UFLS setting of `49.40 Hz`).

**Authors:** Aditya Jha, Akshat Jain, Arshdeep Singh, Raj Bathla &nbsp;|&nbsp; **Faculty Mentor:** Dr. Deepak Kumar Gupta (Department of Electrical Engineering)

---

## Key Empirical Findings (`T_obs = 1.0 s`, `N = 750`)

- **Negative Result Under Ample, Nameplate-Capped Reserves (`20%` margin, MVA treated as MW at unity PF):** On the Newton-Raphson-initialized IEEE 39-bus benchmark (`270` ID / `480` OOD scenarios; `750/750` [`100%`] strictly pre-nadir causal; `1.29 s` mean lead time), physics-informed **Ridge** leads every nested grouped cross-validation and OOD generalization axis (`4.3` / `4.4` / `3.3 mHz` LOGO/LOLO/LORO; `5.6 mHz` OOD-All vs. GBDT `17.2 mHz`), while a properly target-scaled **MLP** (`TransformedTargetRegressor`) generalizes competitively (`6.8` / `11.9` / `3.3 mHz`, beating tree ensembles) yet trails Ridge in worst-fold transfer (`gen_38` = `15.7 mHz`) and exhibits cross-OS L-BFGS sensitivity whereas Ridge is convex and deterministic.
- **Physical Explanation via Reserve-Adequacy Crossover:** Tightening spinning reserve from `20%` to `10%` (below the `16.1%` largest-unit share at nominal load) induces widespread governor valve saturation (`564/750` saturated, `95` non-arresting) and reverses model rankings (`GBDT` `43.2 mHz`, `RF` `36.4 mHz`, `MLP` `83.0 mHz` vs. `Ridge` `108.6 mHz` ID MAE).
- **Calibrated Safety & Distribution-Free Conformal UQ:** `Calibrated Ridge (Platt)` with a validation-only locked threshold (`tau = 0.66`, `N_OOF = 218`, Clopper-Pearson 95% FNR `<= 2.62%`) achieves **`0/52` ID and `1/480` OOD missed emergencies**. Locally-Weighted Split Conformal Ridge (`N_cal = 70`, finite-sample ID guarantee `95.77%`) yields `0.0208 Hz` ID width (`96.2%` cov.) and adapts `+18.3%` to `0.0246 Hz` OOD (`91.5%` cov.).
- **Operational Resilience & Single-Frame Desktop Latency:** Matched-noise training eliminates Ridge's noise-mismatch penalty (`3.5 mHz` ID / `5.2 mHz` OOD under `sigma_f = 5 mHz` Gaussian stress equal to the C37.118 max FE bound; `4.6` / `5.0 mHz` at `20 mHz`). Pre-event `1 s` baseline referencing reduces Ridge's `200 ms` detection-delay MAE (`272.4 -> 164.1 mHz`), and training Ridge on delay-augmented windows cuts it to `4.2 mHz`. Online desktop execution requires **`2.00 ms` median (`10.0%` of a `20 ms` 50-fps frame)** for pure `Calibrated Ridge (Platt)`, **`4.24 ms` (`21.2%`)** with LW-Split Conformal PIs, and **`3.52 ms` (`17.6%`, P99 `5.21 ms` = `26.1%`)** for `GBDT + Calibrated GBDT (Platt)` on `Intel Core i7-9750H CPU @ 2.60GHz`.

---

## Installation & One-Command Reproduction

Requires Python `3.9+` (verified on Python `3.9.6`, NumPy `2.0.2`, SciPy `1.13.1`, scikit-learn `1.6.1`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.lock   # or requirements.txt
python3 -m pip install -e . --no-deps
```

### Full End-to-End Pipeline Reproduction

```bash
# Regenerates all 750 scenarios, 15 validation checks, models, 55 CSV tables, 17 PNG/PDF figures, summary.json & docs
PYTHONPATH=src python3 scripts/run_all.py --config configs/default_50hz.yaml --with-figures
```

```bash
# Verify single-source-of-truth doc synchronization and run all 314 isolated tests
make check-docs
make test
```

- **Verified Dataset Integrity (`data/manifest.json`):** `15/15` checks PASS (`272` saturated, applied `Pm` vs. nameplate `0.0 MW` max excess with `0` violations, pre-clip governor overshoot `0.0079 pu` (tolerance `0.01`), `0` non-arresting, `1` documented non-causal exclusion at `T_obs = 2.0 s`), SHA-256 `641ab715328e4361301be7236c19c08f885aa4efaa0b61c1c77ca009e70255fc`.
- **Automated Verification Suite:** `314` passing `pytest` tests (`165` unit/integration + `149` end-to-end), `55` CSV / `52` Markdown tables, `17` dual PNG/PDF figures.

---

## Verified Summary Results (`results/summary.json`)

### 1. Primary Grouped CV (`N = 270`), Held-Out ID (`N = 52`) & OOD-All (`N = 480`) Regression

| Regressor | LOGO MAE (mHz) | LOGO Worst (mHz) | LOLO MAE (mHz) | LORO MAE (mHz) | ID Test MAE (mHz) | OOD-All MAE (mHz) | OOD $p_{\text{Holm}}$ vs. Ridge |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ridge Linear** | **4.3** | **14.4** (`gen_38`) | **4.4** | **3.3** | **3.0** | **5.6** | — |
| Poly Swing Surrogate | 5.0 | 10.8 (`gen_38`) | 5.6 | 3.7 | 4.2 | 5.2 | **0.0168** |
| Gradient Boosting (GBDT) | 11.6 | 42.8 (`gen_30`) | 22.4 | 8.5 | 7.9 | 17.2 | **0.0018** |
| Random Forest | 13.0 | 45.5 (`gen_30`) | 26.9 | 10.0 | 8.7 | 20.7 | **0.0018** |
| HistGradientBoosting (sklearn) | 14.4 | 48.1 (`gen_30`) | 30.2 | 12.2 | 9.0 | 24.5 | **0.0018** |
| MLP Regressor | 6.8 | 15.7 (`gen_38`) | 11.9 | 3.3 | 2.7 | 7.0 | **0.0018** |
| Physics SFR (Zero-Fit) | 109.5 | 257.4 (`gen_39`) | 109.5 | 109.5 | 124.5 | 116.7 | **0.0018** |

### 2. Reserve-Adequacy Sweep (`N = 750` per Margin, MAE in mHz)

| Reserve Margin | Saturated / Non-Arrest | Lowest Nadir (Hz) | Ridge ID / OOD | GBDT ID / OOD | RF ID / OOD | MLP ID / OOD | Ridge / GBDT ID Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`10%` (Starved)** | 564 / 95 | 45.3096 | 108.6 / 167.8 | **43.2** / **147.0** | **36.4** / 158.7 | 83.0 / 188.5 | **2.51** |
| `15%` (Borderline) | 404 / 8 | 47.4263 | **3.3** / **17.8** | 8.0 / 28.5 | 8.6 / 31.8 | 3.7 / 17.4 | 0.41 |
| **`20%` (Primary)** | 272 / 0 | 48.1983 | **3.0** / **5.6** | 7.9 / 17.2 | 8.7 / 20.7 | 3.5 / 6.5 | 0.38 |
| `Nameplate only` | 92 / 0 | 48.1983 | **3.0** / **5.0** | 7.7 / 16.6 | 8.7 / 19.9 | 2.8 / 5.4 | 0.39 |

### 3. Calibration, Split Conformal UQ & Operational Stress Summary

| Benchmark Dimension | Primary Metric | Result (`ID` / `OOD-All`) |
|---|---|---|
| **Calibrated Ridge (Platt / Isotonic)** (`tau = 0.50`) | Test Brier / $F_1$ | Platt `0.0069` (`1.0000`) / `0.0105` (`0.9831`); Iso `0.0000` / `0.0038` |
| **Calibrated GBDT (Platt)** vs. Direct `Uncalibrated GBDT` | Val / Test Brier | Cal. GBDT `0.0058` / `0.0156` vs. Direct `0.0138` / `0.0191` |
| **Locally-Weighted Split Conformal** (`N_cal = 70`) | 95% Width (Cov.) | Ridge **`0.0208 Hz` (`96.2%`)** / **`0.0246 Hz` (`91.5%`)** vs. GBDT CQR `0.3441` / `0.3597 Hz` |
| **COI vs. PMU Gap** (`N = 750`) & Dense Nadir | Mean RMSE / Delta | PMU-vs-COI `3.17 mHz` (`2.53` / `3.53`); 50-fps vs. dense `0.0056 mHz` |
| **Sparse PMU (`13/39`, `33.3%`) & `25 fps` (`train`-only GBDT)** | MAE ($F_1$) | Sparse `10.2 mHz` (`1.0000`) / `22.1 mHz` (`0.9854`); `25 fps` `8.0` / `19.8 mHz` |
| **Desktop Online Latency** (`100` reps, `20 ms` frame) | Median / P99 | Cal. Ridge (Platt) **`2.00 ms` (`10.0%`)** / `3.33 ms`; + LW-Conformal `4.24 ms` (`21.2%`); GBDT + Cal. GBDT (Platt) `3.52 ms` (`17.6%`) / `5.21 ms` |

---

## Declared Modeling Scope, Limitations & Future Work

Two plant-level modeling abstractions are declared explicitly upfront (Section II-B of the paper) rather than treated as undisclosed caveats:

1. **Classical 2nd-Order Synchronous Machine with 1st-Order Lag Governor (`T_g = 4.20 s`, no reheat; `3` ODE states per unit):** Combined with turbine headroom `Pmax = min((1 + 0.20)|Pm0|, S_rated)` (MVA used as MW cap at unity PF; capability sensitivity in Paper §VIII-A) enforced via a post-lag non-windup integrator limit (`dP_m/dt = 0` when pushing past `[0, P_max]`, applied `P_m,eff = clip(P_m, 0, P_max)`) and a 6-iteration `t0+` active-load conductance recalibration (`|V|^2 >= 0.65`, floor `sqrt(0.65) ≈ 0.8062 pu`) followed by fixed Kron-reduced `Y_red_post` for `t > t0`, single-lag governor dynamics produce post-trip nadirs in `[1.94, 3.07] s`—earlier than steam systems dominated by reheat lags.
2. **Renewable Penetration via Uniform Inertia/Damping/Droop Scaling ("Approach B"):** Across the 9 non-slack units, synchronous inertia `H_i`, damping `D_i`, and inverse droop `R_sys,i^-1` scale uniformly by `1 - alpha` while active dispatch, AC network flows, and disturbance magnitudes remain fixed. Consequently, the aggregate SFR natural frequency and damping ratio remain approximately invariant (`< 0.3%`, due to the undisplaced slack unit at Bus 31) to RES share until turbine valve saturation activates.

### Key Operational Boundaries
- **Simulation-only PMU benchmark:** Synthetic IEEE C37.118-style 50-fps bus signals emulate additive noise (`0–20 mHz`), sparse deployment (`13/39` buses), reduced reporting (`25 fps`), and event-trigger delays (`0–200 ms`), without field utility PMU hardware or communications drops.
- **Single contingency family & oracle trigger reference:** All `750` scenarios represent sudden under-frequency synchronous generation trips; detection-delay sensitivity (`272.4 -> 164.1 mHz` with a `1 s` pre-event baseline) and the bus-count PMU vs. inertia-weighted COI gap (`3.17 mHz` RMSE) are explicitly quantified.
- **Strict leakage hygiene & primary generalization protocol:** Because `42/52` (`80.8%`) held-out ID test scenarios sit adjacent to training grid neighbors, **grouped cross-validation (10-fold LOGO, 3-fold LOLO, 3-fold LORO on all `270` ID scenarios)** and the `480` OOD scenarios serve as primary generalization evidence; every hyperparameter, calibration map, conformal quantile (`N_cal = 70`), and safety threshold `tau` is locked strictly on `train`/`val` (`148`/`70`).

### Future Work (Next Study)
1. **Reheat turbine dynamics (`TGOV1` or `IEEEG1`)** to capture high-pressure/low-pressure steam phase lag and delayed multi-second frequency nadirs.
2. **Randomised scenario sampling and explicit inverter-based resource (IBR) modelling with redispatched power flow** to couple renewable penetration with spatially heterogeneous dispatch, power-flow redistribution, and converter control limits.

---

## Causal Feature Set & Regulatory Alignment

- **CERC IEGC 2023 Mapping:** Normal band `49.900–50.050 Hz` (Reg. 30(1)–(2)), Stage-1 UFLS relay pickup at `49.40 Hz` (Reg. 29(12) Table 2; Stages 2–4 at `49.20, 49.00, 48.80 Hz`, with Note 2 mandating automatic PSP pumping and ESS charging disconnection prior to Stage-1 UFR), and a **`49.50 Hz`** security threshold directly aligned with **Annexure-2, Clause 6(b)** (incorporated by Reg. 30(10)(f): *"nadir frequency shall be above or 49.5 Hz (considering first stage of under frequency loading shedding setting as 49.4 Hz)"*).
- **14 Pre-Nadir PMU Features (`T_obs = 1.0 s`, `50 fps`):** Computed strictly over `[t_0, t_0 + T_obs]` with zero post-window leakage: initial `0.10 s` OLS slope (`rocof_init`), peak-negative and window-end causal `5-pt` backward OLS ROCOF (`rocof_peak_neg`, `rocof_end`), and full-window OLS ROCOF (`rocof_mean`); window-end and peak wide-area frequency drops (`freq_drop_end`, `freq_drop_max`); cumulative frequency-deviation integral (`freq_dev_integral`); deepest bus frequency drop (`bus_drop_worst`); peak inter-area frequency spread (`area_freq_spread_max`); mean cross-bus frequency standard deviation (`bus_freq_std_mean`); peak relative bus phase-angle divergence and tie-line angle excursion (`angle_divergence_max`, `tie_line_angle_excursion`); and early/window-mean ROCOF deceleration curvature (`freq_curvature_init`, `freq_curvature_mean`).
- **Verification & Data Hygiene:** Every metric, CI, Holm–Bonferroni `p`-value, latency, width, and coverage across `README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, and `scripts/generate_project_guide.py` is rendered deterministically from `results/summary.json` via `scripts/render_docs.py` and guarded by `tests/test_doc_consistency.py`.
- **Standalone Benchmarks:** Re-run individual stages without rebuilding waveforms:
  - `PYTHONPATH=src python3 scripts/run_reserve_study.py --config configs/default_50hz.yaml` (4-margin reserve-adequacy crossover sweep)
  - `PYTHONPATH=src python3 scripts/build_summary.py` (re-aggregate `results/summary.json` from all tables & reports)
  - `PYTHONPATH=src python3 scripts/generate_figures.py` (regenerate all `17` dual PNG/PDF figures in `results/figures/`)
  - `PYTHONPATH=src python3 scripts/render_docs.py` / `scripts/render_docs.py --check` (render and verify all 4 synchronized documents)
  - `PYTHONPATH=src python3 scripts/build_pdfs.py` (rebuild the three PDFs with headless Chrome/Chromium; set `CHROME_BIN` if it is not found automatically; works offline, using the MathJax and marked.js copies in `docs/vendor/`)

---

## Key Visual Artifacts (`results/figures/`)

- [`fig16_grouped_cv_generalization.png`](results/figures/fig16_grouped_cv_generalization.png) — Primary LOGO/LOLO/LORO grouped generalization (strict nested inner-fold tuning)
- [`fig15_reserve_adequacy_sweep.png`](results/figures/fig15_reserve_adequacy_sweep.png) — Physical reserve-adequacy sweep (`10%`, `15%`, `20%`, nameplate only)
- [`fig08_calibration_reliability.png`](results/figures/fig08_calibration_reliability.png) — Reliability curves with bin counts & validation-locked thresholds
- [`fig17_detection_delay_sweep.png`](results/figures/fig17_detection_delay_sweep.png) — Event-trigger delay (`0–200 ms`) & `1 s` pre-event baseline comparison

---

## Repository Structure

```text
configs/                 # default_50hz.yaml benchmark configuration
src/pmu_fsa/
  simulation/            # IEEE 39-bus NR power flow, Kron RK45 engine, Approach B RES, PMU recorder
  features/              # Strict pre-nadir causal window slicer & 14-feature extractor (5-pt OLS ROCOF)
  models/                # 10 regressors, 9 classifiers, Platt/PAVA calibration, Split Conformal & CQR
  evaluation/            # Grouped CV, OOD, matched-noise, detection-delay, COI gap, Holm stats, latency
scripts/                 # run_all.py, run_reserve_study.py, build_summary.py, render_docs.py, generate_figures.py
results/                 # summary.json (SSOT), 55 CSV / 52 MD tables, 17 PNG+PDF figures
docs/                    # Templates, 9-section IEEE paper, presentation deck, 34 verified references
tests/                   # 314 isolated unit, methodology, doc-consistency & E2E tests
```

---

## Documentation, Attribution & License

- **Research Paper (9 IEEE Sections):** [`docs/IEEE_BTP_Research_Paper.md`](docs/IEEE_BTP_Research_Paper.md) | [`docs/IEEE_BTP_Research_Paper.pdf`](docs/IEEE_BTP_Research_Paper.pdf)
- **Presentation & Complete Project Guide:** [`docs/BTP_Final_Presentation.html`](docs/BTP_Final_Presentation.html) | [`docs/BTP_Final_Presentation.pdf`](docs/BTP_Final_Presentation.pdf) | [`BTP_Complete_Project_Guide.pdf`](BTP_Complete_Project_Guide.pdf)
- **Verified Bibliography Registry (34 Verified Entries: 28 DOI + 6 ISBN/URL/Regulatory):** [`docs/references_verified.md`](docs/references_verified.md) | [`docs/references_verified.json`](docs/references_verified.json)
- **Authorship, Citation & License:** [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) | [`CITATION.cff`](CITATION.cff) | [`LICENSE`](LICENSE) (MIT License)
