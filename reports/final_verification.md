# Stage 2 Final Independent Verification Report

- **Repository**: `/Users/akshat/Desktop/btp-early-pmu-fsa`
- **Branch**: `audit-fixes` (base `HEAD`: `efd490703cf7869bc0b3912b183821013c8c5192`, 0 commits prior to Stage 3)
- **Date**: 2026-12-06
- **Verifier**: Independent swarm `verifier` (read-only code/artifact audit; bibliography co-verified by `ref-verifier` in `#79`)
- **Overall Verdict**: **PASS — All 14 Stage 2 Consistency Checklist items and all 7 Task 7.4 Definition of Done criteria verified PASS.** Ready for Stage 3 clean commit and final manifest commit-SHA stamping.

---

## 1. Stage 2 Examiner Consistency Checklist (14 / 14 PASS)

| # | Checklist Item | Status | Independent Verification Evidence |
|---|---|---|---|
| 1 | **Clean-clone end-to-end reproduction from source/config/templates only** | **PASS** | Copied ONLY source, config, script, template, test, and hygiene files (zero `data/`, `models/`, `results/`, or pre-rendered docs) into `/tmp/btp_clean_repro` (fresh `git init`). Executed `README.md`'s exact one-command instruction (`PYTHONPATH=src .venv/bin/python3 scripts/run_all.py --config configs/default_50hz.yaml --with-figures`): **EXIT 0 in 1,345 s**; exact file-set match (`54` CSV, `51` MD, `17` PNG, `17` PDF, `23` models, `750` `raw` + `750` `raw_sim`), `15/15` checks PASS, `render_docs.py --check` PASS byte-for-byte; `/tmp/btp_clean_repro` deleted cleanly afterward (Section 3). |
| 2 | **Solo full `pytest` suite 100% passing (zero concurrent load)** | **PASS** | `PYTHONPATH=src .venv/bin/python3 -m pytest tests/ -q` executed solo post-`#87`: **274 passed, 0 failed, 0 skipped** (`61` expected boundary/matplotlib warnings) in **`296.03 s` (4m 56s)** (`125` unit/integration + `149` E2E tests). |
| 3 | **Single-source-of-truth numeric traceability & byte-for-byte sync** | **PASS** | `PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py --check` and `make check-docs` both **PASS** byte-for-byte across all 4 synchronized documents (**2,250 live placeholders**: `README.md` `241`, `docs/IEEE_BTP_Research_Paper.md` `928`, `docs/BTP_Final_Presentation.html` `490`, `scripts/generate_project_guide.py` `591`; `0` leftover `{{}}`). `tests/test_doc_consistency.py` allowlist audited: contains only fixed CERC IEGC 2023 regulatory numbers and citation years (zero empirical metrics allowlisted). |
| 4 | **Deliberate-mutation drift check fails loudly** | **PASS** | Tested `scripts/render_docs.py --check --summary <tmp_mutated.json>` with `regression.models.linear.test_mae_mhz` mutated from `3.1` to `99.9` (workspace untouched): exited with **`returncode = 1`** and printed `DRIFT detected in README.md:`. Temp file deleted cleanly. Also covered by `tests/test_doc_consistency.py`. |
| 5 | **4-document cross-parity on all headline metrics** | **PASS** | Programmatically audited all 4 rendered documents (`README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, `scripts/generate_project_guide.py`) across 29 metric/regulatory dimensions (latency, ODE time, test/table/figure/scenario counts, nadir range, reserve margin, Grouped CV, Reserve Sweep, Conformal widths/coverages, Detection Delay, COI-vs-PMU gap, CERC IEGC 2023, Future Work): **100% consistent** (Section 4). |
| 6 | **Statistical claims supported by Holm-adjusted tables** | **PASS** | Audited `statistical_tests_regression_ridge.csv`, `statistical_tests_regression_ood.csv`, and `statistical_tests_classification.csv` against all prose claims. Every `p_Holm >= 0.05` comparison (ID: MLP `0.2515`, Poly Swing `0.1146`, SVR `0.3125`; OOD: MLP `0.7199`, Poly Swing `0.7199`; Classification: Cal. Ridge Platt vs. Cal. GBDT Platt `1.0000` and direct classifiers `>= 0.5627`) is explicitly reported as **not statistically significant (n.s.)**. Only Holm-significant (`p_Holm = 0.0018` regression; `p_Holm = 0.0016` Cal. Ridge Isotonic vs. Cal. GBDT Platt) gains are claimed significant. |
| 7 | **Physical turbine limits & pre-horizon arrest across all 750 scenarios** | **PASS** | Independently scanned all **750** `data/raw_sim/*.npz` trajectories: `max(Pm - Pmax) == 0.000000e+00 pu` (`0` violations), `max(t_nadir) = 3.6959 s < 10.0 s` (`0` non-arresting), COI nadir range `[48.2096, 49.9109] Hz`, `185` scenarios realistically engage valve limits (Check 15 `passed = True`). |
| 8 | **Zero test/OOD leakage & validation-only `tau` locking** | **PASS** | All `13` tunable models tuned strictly on `train` (`N = 148`) -> `val` (`N = 70`) (`hyperparameter_tuning.csv`); all 5 conformal predictors calibrated strictly on disjoint `val` (`N_cal = 70`, finite-sample ID guarantee `95.77%`, `conformal_diagnostics.json`); safety threshold `tau` selected strictly on 5-fold OOF `train + val` (`N_OOF = 218`, `113` insecure; `selection_source = oof_train_val_N218` / `theoretical_bayes` in `threshold_selection_validation.csv`) — Calibrated Ridge (Platt) `tau = 0.66` yields `0/52` ID and `0/480` OOD missed emergencies with zero test-set threshold tuning. |
| 9 | **All 32 references verified against `docs/references_verified.json`** | **PASS** | Confirmed via `ref-verifier` (`#79`) and independent re-scan: **32/32** references in `docs/IEEE_BTP_Research_Paper.md` match `docs/references_verified.json` with 0 metadata/DOI diffs, **32/32** bidirectionally cited individually (0 uncited, 0 dangling, 0 range-only), `Sarajcev` removed, `[10]`/`[11]`/`[16]`/`[17]`/`[20]`/`[24]`–`[32]` corrected, **29/29** slide citations & **9/9** guide citations aligned 1:1 with `[1]`–`[32]`, and **0** `[M*]`/`[R*]` working tags remaining anywhere. |
| 10 | **Explicit Scope before Results, candid Limitations, & EXACTLY 2 Future Work items** | **PASS** | In `docs/IEEE_BTP_Research_Paper.md`, Section II-B (`L49: Declared Modeling Scope and Physical Abstractions`) precedes Results (`L153: Section V`); Section VIII-A (`L314`) candidly documents all 7 methodological limitations alongside measured impacts; Section VIII-B (`L325`) — mirrored across README, Slides (Slide 19), and Guide (Ch. 6 & Q10) — specifies **EXACTLY 2** Future Work items: (1) reheat turbine dynamics (`TGOV1` or `IEEEG1`), and (2) randomised scenario sampling & explicit IBR modelling with redispatched power flow. |
| 11 | **Zero forbidden or inaccurate terminology** | **PASS** | Scanned all 12 doc/template/hygiene files (`4` templates, `4` rendered docs, `LICENSE`, `CITATION.cff`, `CONTRIBUTIONS.md`, `requirements.lock`): **0 hits** for `ironclad`, `Zero-to-Hero`, `hardware-measured`, `publication-ready`, `steam-reheat`, `TGOV1-equivalent`, `3rd-order`, `third-order`, `LightGBM`, `pandapower`, `Butterworth`, `Speedup`/`speed-up`, `A. Brown`, `within millihertz`, `hard real-time`, `Sarajcev`, `[M*]`, or `[R*]`. `conformal` is used exclusively for genuine split conformal / CQR predictors (`conformal.py`). MCE is omitted from headline `N = 52` tables (mentioned only twice in explanatory notes stating its deliberate omission). |
| 12 | **CERC IEGC 2023 regulatory attribution exact across all 4 docs** | **PASS** | Verified across README, Paper, Slides, and Guide: Reg. 30 nominal `50.000 Hz` (`49.900–50.050 Hz` band), Reg. 29(12) Table 2 Stage-1 UFLS `49.40 Hz` (Stages 2–4: `49.20`, `49.00`, `48.80 Hz`), Reg. 29(12) Note 2 automatic PSP pumping / ESS charging disconnection **prior to Stage-1 UFR**, and Annexure-2 `>= 49.50 Hz` reference-contingency nadir security floor (`0.10 Hz` safety buffer above Stage-1 UFLS). |
| 13 | **`reports/stage0_verification.md` complete with claim verdicts** | **PASS** | Verified present (`209` lines, `43,491` chars); every audited baseline claim explicitly marked (`37` `CONFIRMED`, `5` `PARTLY WRONG`, `10` `WRONG`, `0` `UNVERIFIED`), and all 18 stale `reports/final_audit/` files removed. |
| 14 | **`data/manifest.json` SHA-256 integrity across all shipped files** | **PASS** | Independently recomputed SHA-256 of **all 1,510 shipped dataset files** listed in `data/manifest.json` (`750` `raw_pmu` + `750` `raw_sim` + `10` `processed`): **1,510 verified, 0 missing, 0 mismatches**; `all_passed = True` (`15/15` checks), `dataset_aggregate_sha256 = a50b3cf07d19365a8b31e499d157ca786524664be40a28de51427b867ab219ac`. *(Final `git_commit` SHA will be stamped cleanly in Stage 3.)* |

---

## 2. Task 7.4 Definition of Done (7 / 7 PASS)

| # | Definition of Done Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Clean-clone reproduction succeeds end-to-end with zero pre-existing artifacts following `README.md` | **PASS** | `/tmp/btp_clean_repro` ran `scripts/run_all.py --config configs/default_50hz.yaml --with-figures` cleanly (`EXIT 0`, `1,345 s`), regenerating all 750 scenarios, 15 checks, 23 models, 54 CSV / 51 MD tables, 17 PNG + 17 PDF figures, `summary.json`, and 4 docs (`render_docs.py --check` PASS), then removed cleanly. |
| 2 | Full test suite passes 100% sequentially (no skipped/xfailed regressions) | **PASS** | `PYTHONPATH=src .venv/bin/python3 -m pytest tests/ -q` -> **`274 passed, 0 failed, 0 skipped`** (`296.03 s`). |
| 3 | All 4 documents synchronized deterministically from `results/summary.json` with drift detection active | **PASS** | `render_docs.py --check` and `make check-docs` PASS (`2,250` placeholders, `0` leftovers); deliberate mutation exits non-zero (`exit 1`). |
| 4 | All 3 compiled PDFs visually inspected page-by-page with zero formatting collisions or broken figures | **PASS** | Visually inspected all **47 pages** across all 3 PDFs: `docs/IEEE_BTP_Research_Paper.pdf` (`6,408,501` bytes, **10** balanced IEEE two-column pages), `docs/BTP_Final_Presentation.pdf` (`7,780,056` bytes, **20** 16:9 slides, zero footer collisions post-`#83`), `BTP_Complete_Project_Guide.pdf` (`6,799,163` bytes, **17** pages, 8 chapters + `Q1`–`Q10` Viva Q&A). |
| 5 | Physical fidelity (turbine limits + anti-windup + dense nadirs + reserve-adequacy crossover) verified | **PASS** | `max(Pm - Pmax) == 0.0 pu`, `0` non-arresting at `20%` (`185` saturated), 4-margin crossover verified (`10%` deficit `541` sat / `65` non-arresting / GBDT `38.1 mHz` beats Ridge `105.5 mHz` by `2.77x` vs. `20%` adequate Ridge `3.1 / 6.0 mHz` beats GBDT `8.1 / 19.0 mHz`). |
| 6 | Methodology rigor (Grouped CV primary, matched-noise, detection delay, genuine conformal, OOF `tau`, verified 32 refs) verified | **PASS** | LOGO/LOLO/LORO (`4.1` / `3.9` / `3.1 mHz` Ridge; MLP collapses to `32.5 mHz` / `141.4 mHz` Bus 39), LW Split Conformal (`0.0179 Hz` ID / `0.0258 Hz` OOD), OOF `N=218` locked `tau=0.66` (`0/52` ID & `0/480` OOD missed), matched-noise (`3.6–4.7 mHz` Ridge `5–20 mHz`), detection delay (`0–200 ms`, `227.2 -> 113.6 mHz`, `0` exclusions), `32/32` DOI-verified citations. |
| 7 | Repository hygiene (`LICENSE`, `CITATION.cff`, `CONTRIBUTIONS.md`, `requirements.lock`, clean deps, clean audit trail) complete | **PASS** | MIT `LICENSE` (2026, all 4 authors), valid `CITATION.cff` (CFF 1.2.0, mentor Dr. Deepak Kumar Gupta), `CONTRIBUTIONS.md`, `requirements.lock` (34 pinned packages, zero `lightgbm`/`pandapower`/`reportlab`), 18 stale `reports/final_audit/` files deleted, `reports/stage0_verification.md` & `reports/final_verification.md` present. |

---

## 3. Clean-Clone Reproduction Deep Comparison (`/tmp/btp_clean_repro`)

### 3.1 Setup & Execution
- **Copied inputs**: `src/`, `scripts/` (excluding generated `scripts/generate_project_guide.py`), `configs/`, `tests/`, `docs/templates/`, `docs/references_verified.{json,md}`, `reports/stage0_verification.md`, `Makefile`, `pyproject.toml`, `setup.py`, `requirements.txt`, `requirements.lock`, `LICENSE`, `CITATION.cff`, `CONTRIBUTIONS.md`, `.gitignore`.
- **Excluded artifacts**: Verified `test ! -d data && test ! -d models && test ! -d results` prior to execution (`0` pre-existing generated artifacts).
- **Command**: `PYTHONPATH=src /Users/akshat/Desktop/btp-early-pmu-fsa/.venv/bin/python3 scripts/run_all.py --config configs/default_50hz.yaml --with-figures`
- **Outcome**: **EXIT 0 in `1,345 s`**; subsequent `scripts/render_docs.py --check` **PASS** byte-for-byte (`2,250` placeholders).

### 3.2 Exact Artifact Inventory Parity

| Artifact Class | Workspace | Clean Clone | Exact File-Set Match |
|---|---:|---:|:---:|
| CSV tables (`results/tables/*.csv`) | 54 | 54 | **True** |
| Markdown tables (`results/tables/*.md`) | 51 | 51 | **True** |
| PNG figures (`results/figures/*.png`) | 17 | 17 | **True** |
| PDF figures (`results/figures/*.pdf`) | 17 | 17 | **True** |
| Trained models (`models/*.joblib`) | 23 | 23 | **True** |
| Raw PMU scenarios (`data/raw/*.npz`) | 750 | 750 | **True** |
| Raw ODE trajectories (`data/raw_sim/*.npz`) | 750 | 750 | **True** |
| Dataset validation (`data/manifest.json`) | `all_passed=True` (15/15) | `all_passed=True` (15/15) | **True** |

### 3.3 Section-by-Section `results/summary.json` Numerical Parity
- **15 / 22 sections achieved 0 diffs (100% bit-exact reproduction)**:
  `ablation`, `artifacts`, `classification` (all 9 classifiers + Platt + 6-knot PAVA Isotonic), `coi_gap`, `detection_delay`, `interpretability`, `intervals` (all 5 Split Conformal & CQR predictors), `noise` (all multi-trial matched-noise & clean-mismatched metrics), `ood` (all OOD regimes for Ridge, GBDT, Physics SFR, Calibrated Ridge/GBDT), `reliability_bins`, `sampling_rate`, `schema_version`, `sparse_pmu`, `threshold_sweep`, `threshold_validation`.
- **Raw waveform & feature numerical agreement**:
  - Spot-checked raw ODE scenario (`scen_gen30_loss100_ren10_ld100_000.npz`): **`max_abs_diff = 0.000e+00`** across all 9 floating-point arrays (`coi_frequency`, `bus_frequencies_true`, `generator_deltas`, `generator_speeds`, `generator_powers`, etc.).
  - Across all `750 x 28` entries of `data/processed/features.csv`: `ground_truth_nadir` max abs diff = **`2.842e-14 Hz`** (IEEE-754 machine epsilon), `freq_dev_integral` max diff = **`4.441e-16 Hz*s`**, `ground_truth_t_nadir` max diff = **`3.809e-07 s`** (Brent 1D `xatol=1e-7` at flat nadir vertex).
  - Note on `dataset.aggregate_sha256`: `.npz` ZIP archives embed wall-clock `mtime` headers, and 8-worker BLAS floating-point associativity introduces `~1e-14` ULP noise on a handful of scenarios, changing archive SHA-256 digests while preserving identical physics.
- **Model & reserve-sweep numerical agreement**:
  - **Ridge, Poly Swing, GBDT, HistGradientBoosting, Physics SFR**: Identical across ID, OOD, LOGO/LOLO/LORO, and all 4 reserve margins (`10%`: `541` sat / `65` non-arrest / `45.3096 Hz`, Ridge `105.5 mHz` vs. GBDT `38.1 mHz`; `15%`: `343` sat / `3` non-arrest / `47.7003 Hz`; `20%`: `185` sat / `0` non-arrest / `48.2096 Hz`, Ridge `3.1 / 6.0 mHz` vs. GBDT `8.1 / 19.0 mHz`; `Unlimited`: `0` sat / `0` non-arrest / `48.2556 Hz`).
  - **CART (`dt`), Random Forest (`rf`), SVR**: At most `0.1 mHz` (`0.0001 Hz`) rounding boundary shift on secondary folds/val metrics.
  - **Non-convex L-BFGS `MLP`**: `1e-14` input perturbation alters L-BFGS trajectory (`[64, 64]` vs. `[64, 32]`, separated by `0.058 mHz` on `val`), while **every qualitative and statistical conclusion holds identically**: MLP still collapses catastrophically under LOGO (`23.4 mHz` pooled, `85.0 mHz` worst bus) and LOLO (`35.3 mHz`), and remains not significantly different from Ridge on ID/OOD interpolation.
- **Desktop latency tolerance**:
  - Workspace vs. Clean Clone: GBDT total median `3.2861 ms` (`16.4%`) vs. `3.7614 ms` (`18.8%`); Ridge variant `2.7540 ms` (`13.8%`) vs. `3.3290 ms` (`16.6%`); ODE 10 s `159.38 ms` vs. `216.40 ms`; `latency_compliant_under_10ms = True` on both runs.
- **Cleanup**: `rm -rf /tmp/btp_clean_repro && test ! -d /tmp/btp_clean_repro` verified clean.

---

## 4. 4-Document Cross-Parity & Defect Resolution Audit

All 4 rendered documents (`README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, `scripts/generate_project_guide.py`) agree identically on:
- **Dataset & Physics**: `750` scenarios (`270` ID = `148/70/52`; `480` OOD = `180/180/120`), `20%` N-1 spinning-reserve ceiling (`185` saturated, `0` non-arresting, `max(Pm - Pmax) = 0.0 pu`), COI nadir `[48.2096, 49.9109] Hz`, `15/15` checks, `17` dual PNG/PDF figures, `274` passing tests.
- **Primary Grouped CV (`N = 270`)**: Ridge `4.1` / `3.9` / `3.1 mHz` (LOGO/LOLO/LORO; worst bus `gen_38 = 12.9 mHz`) vs. GBDT `11.2` / `22.1` / `8.8 mHz` and MLP LOGO collapse `32.5 mHz` (worst `gen_39 = 141.4 mHz`).
- **Held-Out ID & OOD**: Ridge `3.1 mHz` ID / `6.0 mHz` OOD-All vs. GBDT `8.1` / `19.0 mHz` (`p_Holm = 0.0018`); Physics SFR `124.6` / `170.7 mHz`.
- **Reserve-Adequacy Crossover**: `10%` (`541` sat, `65` non-arrest, `45.3096 Hz`, Ridge `105.5 mHz` vs. GBDT `38.1 mHz`, ratio `2.77`) -> `20%` (Ridge `3.1 mHz` vs. GBDT `8.1 mHz`, ratio `0.38`).
- **Calibration & Safety Thresholding**: Calibrated Ridge (Platt: Val `0.0049` / ID `0.0070` / OOD `0.0074`; Isotonic 6-knot PAVA: Val `0.0049` / ID `0.0000` / OOD `0.0037`); OOF `N = 218` locked `tau = 0.66` (`<= 2.62%` CP95 upper FNR; `0/52` ID and `0/480` OOD missed).
- **Split Conformal UQ (`N_cal = 70`, guarantee `95.77%`)**: Locally-Weighted Split Conformal Ridge `0.0179 Hz` ID (`96.2%` cov.) -> `0.0258 Hz` OOD (`+44.1%`, `90.6%` cov.) vs. GBDT CQR `0.2946 Hz` ID / `0.3378 Hz` OOD.
- **Operational Stress & Latency**: Matched-noise Ridge `3.6 / 5.6 mHz` (`5 mHz`) & `4.7 / 5.8 mHz` (`20 mHz`); Detection-delay pre-event `1 s` baseline halves Ridge `200 ms` MAE (`227.2 -> 113.6 mHz`, `0` exclusions, min lead `>= 0.58 s`); COI-vs-PMU RMSE `3.41 mHz`; Desktop latency `3.29 ms` (`16.4%`, P99 `4.71 ms` = `23.6%`) GBDT pipeline and `2.75 ms` (`13.8%`) Ridge + Calibrated GBDT variant (`159.38 ms` ODE reference cited in Paper, Slides, and Guide).
- **CERC IEGC 2023 & Exact Future Work**: Identical across all 4 docs.

### Defects Caught During Independent Verification & Verified Resolved Prior to Sign-Off
1. **Part B Working Tags & Legacy Citations (`#77` -> `#78`/`#79`)**: Fixed 19 leaked `[M*]` tags and 5 stale pre-drop legacy numbers in `BTP_Final_Presentation.html.tmpl` and `generate_project_guide.py.tmpl`.
2. **Part A Factual & Caption Fixes (`#80` -> `#81`)**: Aligned `README.md.tmpl` L104 14-feature list with `canonical_features.md` (adding `angle_divergence_max` & `tie_line_angle_excursion`); fixed `README.md.tmpl` L103 CERC Note 2 phrasing to *"prior to Stage-1 UFR"*; corrected Paper Fig. 5 caption (`fig10_ood_generalization.png`) and clarified `Calibrated GBDT (Platt)` on Fig. 6a / Fig. 7a / Fig. 7c.
3. **Part B Visual Layout & Latency Arithmetic Fixes (`#82` -> `#83`)**: Resolved PDF footer overlaps on Slides 11, 12, and 16 (`gapToFooter >= 7 px` across 20/20 slides, visually confirmed in regenerated `docs/BTP_Final_Presentation.pdf`); fixed Slide 18 latency stage sum wording so `0.196 + 0.925 + 2.041` maps explicitly to the `3.29 ms` (`16.4%`) GBDT pipeline and separately notes the `2.75 ms` (`13.8%`) Ridge variant.
4. **Latency Variant Row-Label Cleanup (`#84`/`#85`/`#86` -> `#87`)**: Fixed cosmetic `Pipeline_Variant` string in `scripts/evaluate_all.py` L880 and `results/tables/latency_model_comparison.{csv,md}` from `Validation-Selected (mlp) + Calibrated GBDT` to `Ridge + Calibrated GBDT (Platt)` (matching `models/linear.joblib` actually profiled), with matching variant parser update in `scripts/build_summary.py` L1357.

---

## 5. Pre-Stage-3 Sign-Off

- **Current Git HEAD**: `efd490703cf7869bc0b3912b183821013c8c5192` (`audit-fixes`, `0` commits — ready for Stage 3 commit).
- **Solo Test Suite Post-`#87`**: `274 passed, 0 failed, 0 skipped` in `296.03 s`.
- **Stage 2 Verdict**: **PASS**. All Stage 2 Consistency Checklist items (`14/14`) and Task 7.4 Definition of Done criteria (`7/7`) are satisfied with full empirical evidence.

---

## 6. Stage 3 Commit Log

All source, test, template, and hygiene changes were committed cleanly on branch `audit-fixes` above base `efd4907` (local only; not pushed), followed by stamping the final code commit SHA into `data/manifest.json` and `results/summary.json` prior to Commit 7 (regenerated artifacts, rendered docs/PDFs, and this report):

| Commit # | Short SHA | Full SHA | Scope / Subject |
|---:|---|---|---|
| 1 | `9055678` | `90556789fc2c0f91de77bc133adbe338a5e15710` | `docs(audit): record Stage 0 independent verification of audit brief (efd4907)` |
| 2 | `e62432f` | `e62432f0b8d1d6d178d81580d154f3bdb7401143` | `feat(sim): enforce N-1 turbine output limits with anti-windup and dense continuous nadir labels` |
| 3 | `4c6e261` | `4c6e261f45d97cabc7550caf07b2638135fdde33` | `feat(models): add Physics SFR, Calibrated Ridge, pooled PAVA, genuine split conformal UQ, and matched validation tuning` |
| 4 | `bc0efd4` | `bc0efd4cc74d6430fe5831d6d8894781a759bedb` | `feat(eval): add reserve-adequacy sweep, grouped CV, matched-noise, val-selected tau, COI gap, and detection-delay evaluations` |
| 5 | `64a3e69` | `64a3e69c1a7af5b71d0890780f067df5c4701f6f` | `feat(docs): add single-source-of-truth summary builder, template renderer, Makefile, and consistency tests` |
| 6 | `399d673` | `399d673800697da92b5139dad8a86851a7a15471` | `docs: rewrite templates around Calibrated Ridge and explicit Scope, add verified bibliography and repo hygiene, remove stale audits` |
| 7 | *(HEAD)* | *(this commit)* | `chore(artifacts): ship regenerated 750-scenario dataset, models, tables, figures, rendered docs/PDFs, and final verification` |

### Stage 3 Integrity Checklist
- [x] Final code commit SHA (`399d673800697da92b5139dad8a86851a7a15471` / `399d673`) stamped into `data/manifest.json` (`git_commit`) and `results/summary.json` (`environment.git_commit_full` / `environment.git_commit_short`).
- [x] All **1,510/1,510** dataset files in `data/manifest.json` (`750` `raw_pmu` + `750` `raw_sim` + `10` `processed`) re-verified post-stamp via SHA-256 (**0 missing, 0 mismatches**).
- [x] `scripts/build_summary.py`, `scripts/render_docs.py`, and `scripts/render_docs.py --check` re-run post-Commit 6: **PASS** byte-for-byte (`2,250` placeholders, `0` byte changes across the 4 rendered documents; all 3 compiled PDFs remain 100% consistent with their sources).
- [x] Working tree clean on `audit-fixes` after Commit 7 (`git push` intentionally NOT executed).

