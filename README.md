# Early PMU-Based Prediction of Frequency Nadir and Security Status (`pmu_fsa`)

Reproducible 50.0 Hz IEEE 39-bus multi-area dynamic simulation, synthetic IEEE C37.118 PMU emulation, strictly causal pre-nadir feature extraction, calibrated security assessment, locally-weighted split conformal uncertainty quantification, and reserve-adequacy model-selection benchmark at a `49.50 Hz` security threshold (`0.10 Hz` above the CERC IEGC 2023 Reg. 29(12) Stage-1 UFLS setting of `49.40 Hz`).

**Authors:** Aditya Jha, Akshat Jain, Arshdeep Singh, Raj Bathla &nbsp;|&nbsp; **Faculty Mentor:** Dr. Deepak Kumar Gupta (Department of Electrical Engineering)

---

## Key Empirical Findings (`T_obs = 1.0 s`, `N = 750`)

- **Negative Result Under Ample, Nameplate-Capped Reserves (`20%` margin):** On the Newton-Raphson-initialized IEEE 39-bus benchmark (`270` ID / `480` OOD scenarios; `750/750` [`100%`] strictly pre-nadir causal; `1.29 s` mean lead time), physics-informed **Ridge** beats tree ensembles (`GBDT`, `HistGradientBoosting`, `RF`) across every grouped cross-validation and OOD generalization axis (`4.3` / `4.4` / `3.3 mHz` LOGO/LOLO/LORO; `5.6 mHz` OOD-All vs. GBDT `17.2 mHz`), while **MLP collapses under leave-one-generator-out transfer** (`52.5 mHz`, worst bus `gen_39` = `245.5 mHz`).
- **Physical Explanation via Reserve-Adequacy Crossover:** Tightening spinning reserve from `20%` to `10%` (below the `16.1%` largest-unit share at nominal load) induces widespread governor valve saturation (`564/750` saturated, `95` non-arresting) and reverses model rankings (`GBDT` `43.2 mHz`, `RF` `38.9 mHz`, `MLP` `33.9 mHz` vs. `Ridge` `108.6 mHz` ID MAE).
- **Calibrated Safety & Distribution-Free Conformal UQ:** `Calibrated Ridge (Platt)` with a validation-only locked threshold (`tau = 0.66`, `N_OOF = 218`, Clopper-Pearson 95% FNR `<= 2.62%`) achieves **`0/52` ID and `1/480` OOD missed emergencies**. Locally-Weighted Split Conformal Ridge (`N_cal = 70`, finite-sample ID guarantee `95.77%`) yields `0.0208 Hz` ID width (`96.2%` cov.) and adapts `+18.3%` to `0.0246 Hz` OOD (`91.5%` cov.).
- **Operational Resilience & Single-Frame Desktop Latency:** Matched-noise training eliminates Ridge's noise-mismatch penalty (`3.5 mHz` ID / `5.2 mHz` OOD at `5 mHz` C37.118 noise; `4.6` / `5.0 mHz` at `20 mHz`). Pre-event `1 s` baseline referencing reduces Ridge's `200 ms` detection-delay MAE (`272.4 -> 164.1 mHz`), and training Ridge on delay-augmented windows cuts it to `4.2 mHz`. Online screening runs in **`0.90 ms` median (`4.5%` of a `20 ms` 50-fps frame; P99 `1.79 ms` = `9.0%`)** on `unknown`.

---

## Installation & One-Command Reproduction

Requires Python `3.9+` (verified on Python `3.9.25`, NumPy `2.0.2`, SciPy `1.13.1`, scikit-learn `1.6.1`).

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
# Verify single-source-of-truth doc synchronization and run all 304 isolated tests
make check-docs
make test
```

- **Verified Dataset Integrity (`data/manifest.json`):** `15/15` checks PASS (`272` saturated, applied `Pm` vs. nameplate `0.0 MW` max excess with `0` violations, pre-clip governor overshoot `0.0079 pu` (tolerance `0.01`), `0` non-arresting, `1` documented non-causal exclusions at `T_obs = 2.0 s`), SHA-256 `dad710b5233e19831871bbb6812b6629589fbd200ace867e221a2f72421f7a1c`.
- **Automated Verification Suite:** `304` passing `pytest` tests (`155` unit/integration + `149` end-to-end), `55` CSV / `52` Markdown tables, `17` dual PNG/PDF figures.

---

## Verified Summary Results (`results/summary.json`)

### 1. Primary Grouped CV (`N = 270`), Held-Out ID (`N = 52`) & OOD-All (`N = 480`) Regression

| Regressor | LOGO MAE (mHz) | LOGO Worst (mHz) | LOLO MAE (mHz) | LORO MAE (mHz) | ID Test MAE (mHz) | OOD-All MAE (mHz) | OOD $p_{\text{Holm}}$ vs. Ridge |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Ridge Linear** | **4.3** | **14.4** (`gen_38`) | **4.4** | **3.3** | **3.0** | **5.6** | — |
| Poly Swing Surrogate | 4.7 | 10.9 (`gen_38`) | 5.8 | 3.7 | 4.2 | 5.2 | **0.0336** |
| Gradient Boosting (GBDT) | 11.6 | 42.6 (`gen_30`) | 22.0 | 8.8 | 7.9 | 17.2 | **0.0018** |
| Random Forest | 13.0 | 45.5 (`gen_30`) | 26.4 | 10.0 | 8.7 | 20.7 | **0.0018** |
| HistGradientBoosting (sklearn) | 14.3 | 47.9 (`gen_30`) | 30.3 | 12.1 | 9.0 | 24.5 | **0.0018** |
| MLP Regressor | 52.5 | 245.5 (`gen_39`) | 32.8 | 9.0 | 3.2 | 5.8 | 0.4933 (n.s.) |
| Physics SFR (Zero-Fit) | 109.5 | 257.4 (`gen_39`) | 109.5 | 109.5 | 124.5 | 116.7 | **0.0018** |

### 2. Reserve-Adequacy Sweep (`N = 750` per Margin, MAE in mHz)

| Reserve Margin | Saturated / Non-Arrest | Lowest Nadir (Hz) | Ridge ID / OOD | GBDT ID / OOD | RF ID / OOD | MLP ID / OOD | Ridge / GBDT ID Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`10%` (Starved)** | 564 / 95 | 45.3096 | 108.6 / 167.8 | **43.2** / 147.0 | **38.9** / 154.4 | **33.9** / **183.3** | **2.51** |
| `15%` (Borderline) | 404 / 8 | 47.4263 | **3.3** / **17.8** | 8.0 / 28.5 | 8.5 / 31.7 | 3.1 / 17.6 | 0.41 |
| **`20%` (Primary)** | 272 / 0 | 48.1983 | **3.0** / **5.6** | 7.9 / 17.2 | 8.3 / 20.1 | 2.7 / 5.7 | 0.38 |
| `Nameplate only` | 92 / 0 | 48.1983 | **3.0** / **5.0** | 7.7 / 16.6 | 8.4 / 19.5 | 3.3 / 5.3 | 0.39 |

### 3. Calibration, Split Conformal UQ & Operational Stress Summary

| Benchmark Dimension | Primary Metric | Result (`ID` / `OOD-All`) |
|---|---|---|
| **Calibrated Ridge (Platt / Isotonic)** (`tau = 0.50`) | Test Brier / $F_1$ | Platt `0.0069` (`1.0000`) / `0.0105` (`0.9831`); Iso `0.0000` / `0.0038` |
| **Calibrated GBDT (Platt)** vs. Direct `Uncalibrated GBDT` | Val / Test Brier | Cal. GBDT `0.0058` / `0.0156` vs. Direct `0.0138` / `0.0191` |
| **Locally-Weighted Split Conformal** (`N_cal = 70`) | 95% Width (Cov.) | Ridge **`0.0208 Hz` (`96.2%`)** / **`0.0246 Hz` (`91.5%`)** vs. GBDT CQR `0.3441` / `0.3597 Hz` |
| **COI vs. PMU Gap** (`N = 750`) & Dense Nadir | Mean RMSE / Delta | PMU-vs-COI `3.17 mHz` (`2.53` / `3.53`); 50-fps vs. dense `0.0056 mHz` |
| **Sparse PMU (`13/39`, `33.3%`) & `25 fps`** | MAE ($F_1$) | Sparse `10.2 mHz` (`1.0000`) / `22.1 mHz` (`0.9854`); `25 fps` `8.0` / `19.8 mHz` |
| **Desktop Online Latency** (`100` reps, `20 ms` frame) | Median / P99 | **`0.90 ms` (`4.5%`)** / `1.79 ms` (`9.0%`); Ridge pipeline `0.80 ms` (`4.0%`) |

---

## Declared Modeling Scope, Limitations & Future Work

Two plant-level modeling abstractions are declared explicitly upfront (Section II-B of the paper) rather than treated as undisclosed caveats:

1. **Classical 2nd-Order Synchronous Machine with 1st-Order Lag Governor (`T_g = 4.20 s`, no reheat; `3` ODE states per unit):** Combined with turbine headroom `Pmax = min((1 + 0.20)|Pm0|, S_rated)` (never above nameplate) and anti-windup clamping, single-lag governor dynamics produce post-trip nadirs in `[1.94, 3.07] s`—earlier than steam systems dominated by reheat lags.
2. **Renewable Penetration via Uniform Inertia/Damping/Droop Scaling ("Approach B"):** Synchronous inertia `H_i`, damping `D_i`, and primary droop capacity scale uniformly by `eta_s = 1 - r` while active dispatch, AC network flows, and disturbance magnitudes remain fixed. Consequently, the aggregate SFR natural frequency and damping ratio stay invariant to RES share until turbine valve saturation activates.

### Key Operational Boundaries
- **Simulation-only PMU benchmark:** Synthetic IEEE C37.118-style 50-fps bus signals emulate additive noise (`0–20 mHz`), sparse deployment (`13/39` buses), reduced reporting (`25 fps`), and event-trigger delays (`0–200 ms`), without field utility PMU hardware or communications drops.
- **Single contingency family & oracle trigger reference:** All `750` scenarios represent sudden under-frequency synchronous generation trips; detection-delay sensitivity (`272.4 -> 164.1 mHz` with a `1 s` pre-event baseline) and the bus-count PMU vs. inertia-weighted COI gap (`3.17 mHz` RMSE) are explicitly quantified.
- **Strict leakage hygiene & primary generalization protocol:** Because `42/52` (`80.8%`) held-out ID test scenarios sit adjacent to training grid neighbors, **grouped cross-validation (10-fold LOGO, 3-fold LOLO, 3-fold LORO on all `270` ID scenarios)** and the `480` OOD scenarios serve as primary generalization evidence; every hyperparameter, calibration map, conformal quantile (`N_cal = 70`), and safety threshold `tau` is locked strictly on `train`/`val` (`148`/`70`).

### Future Work (Next Study)
1. **Reheat turbine dynamics (`TGOV1` or `IEEEG1`)** to capture high-pressure/low-pressure steam phase lag and delayed multi-second frequency nadirs.
2. **Randomised scenario sampling and explicit inverter-based resource (IBR) modelling with redispatched power flow** to couple renewable penetration with spatially heterogeneous dispatch, power-flow redistribution, and converter control limits.

---

## Causal Feature Set & Regulatory Alignment

- **CERC IEGC 2023 Mapping:** Normal band `49.900–50.050 Hz` (Reg. 30), Stage-1 UFLS relay pickup at `49.40 Hz` (Reg. 29(12), with Note 2 mandating automatic PSP pumping and ESS charging disconnection prior to Stage-1 UFR), and a `49.50 Hz` security threshold (Stage-1 plus the `0.10 Hz` nadir margin proposed in CERC's 2022 draft Explanatory Memorandum; the final code leaves the reference-contingency inertia requirement to NLDC under Reg. 30).
- **14 Pre-Nadir PMU Features (`T_obs = 1.0 s`, `50 fps`):** Computed strictly over `[t_0, t_0 + T_obs]` with zero post-window leakage: initial, peak-negative, window-end, and window-mean `5-pt` causal OLS ROCOF (`rocof_init`, `rocof_peak_neg`, `rocof_end`, `rocof_mean`); window-end and peak wide-area frequency drops (`freq_drop_end`, `freq_drop_max`); cumulative frequency-deviation integral (`freq_dev_integral`); deepest bus frequency drop (`bus_drop_worst`); peak inter-area frequency spread (`area_freq_spread_max`); mean cross-bus frequency standard deviation (`bus_freq_std_mean`); peak relative bus phase-angle divergence and tie-line angle excursion (`angle_divergence_max`, `tie_line_angle_excursion`); and early/window-mean ROCOF deceleration curvature (`freq_curvature_init`, `freq_curvature_mean`).
- **Verification & Data Hygiene:** Every metric, CI, Holm–Bonferroni `p`-value, latency, width, and coverage across `README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, and `scripts/generate_project_guide.py` is rendered deterministically from `results/summary.json` via `scripts/render_docs.py` and guarded by `tests/test_doc_consistency.py`.
- **Standalone Benchmarks:** Re-run individual stages without rebuilding waveforms:
  - `PYTHONPATH=src python3 scripts/run_reserve_study.py --config configs/default_50hz.yaml` (4-margin reserve-adequacy crossover sweep)
  - `PYTHONPATH=src python3 scripts/build_summary.py` (re-aggregate `results/summary.json` from all tables & reports)
  - `PYTHONPATH=src python3 scripts/generate_figures.py` (regenerate all `17` dual PNG/PDF figures in `results/figures/`)
  - `PYTHONPATH=src python3 scripts/render_docs.py` / `scripts/render_docs.py --check` (render and verify all 4 synchronized documents)
  - `PYTHONPATH=src python3 scripts/build_pdfs.py` (rebuild the three PDFs with headless Chrome/Chromium; set `CHROME_BIN` if it is not found automatically; works offline, using the MathJax and marked.js copies in `docs/vendor/`)

---

## Key Visual Artifacts (`results/figures/`)

- [`fig16_grouped_cv_generalization.png`](results/figures/fig16_grouped_cv_generalization.png) — Primary LOGO/LOLO/LORO grouped generalization & MLP collapse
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
docs/                    # Templates, 9-section IEEE paper, presentation deck, 32 verified references
tests/                   # 304 isolated unit, methodology, doc-consistency & E2E tests
```

---

## Documentation, Attribution & License

- **Research Paper (9 IEEE Sections):** [`docs/IEEE_BTP_Research_Paper.md`](docs/IEEE_BTP_Research_Paper.md) | [`docs/IEEE_BTP_Research_Paper.pdf`](docs/IEEE_BTP_Research_Paper.pdf)
- **Presentation & Complete Project Guide:** [`docs/BTP_Final_Presentation.html`](docs/BTP_Final_Presentation.html) | [`docs/BTP_Final_Presentation.pdf`](docs/BTP_Final_Presentation.pdf) | [`BTP_Complete_Project_Guide.pdf`](BTP_Complete_Project_Guide.pdf)
- **Verified Bibliography Registry (32 DOI-Checked Entries):** [`docs/references_verified.md`](docs/references_verified.md) | [`docs/references_verified.json`](docs/references_verified.json)
- **Authorship, Citation & License:** [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) | [`CITATION.cff`](CITATION.cff) | [`LICENSE`](LICENSE) (MIT License)
