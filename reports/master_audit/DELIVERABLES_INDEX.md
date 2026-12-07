# Master Deliverables Index — `btp-early-pmu-fsa`

- **Organization Repository (`origin`)**: `https://github.com/btp-early-pmu-fsa/btp-early-pmu-fsa`
- **Verified Delivery Branch**: `master-audit` (branched cleanly from `main` @ `4418b86f0e6b7587f3d5a4e156978f59ac7a08e2`; remote `main` untouched)
- **Verified Code Fingerprint (`source_tree_sha256`)**: `120cb5b7477b70bb29dc9e260607b7627a7cdf334051d41c732e04c384163ffb` (`42` result-source files, verified against `data/manifest.json` & `results/summary.json`)
- **Verified Dataset Aggregate Hash (`dataset_aggregate_sha256`)**: `641ab715328e4361301be7236c19c08f885aa4efaa0b61c1c77ca009e70255fc` (`750` scenarios, `15/15` validation checks PASS)
- **Solo Regression Gate**: **`314 passed, 0 failed, 0 skipped`** (`165` unit + `149` E2E; `372.73s` uncontended), `scripts/render_docs.py --check` **PASS** (`2,418` placeholders across 4 SSOT docs)
- **Audit Date**: `2026-12-06` (UTC) / `2026-12-07` (IST)

---

## 1. Deliverables & Verification Status Table

| Objective / Stage | Deliverable | Primary File(s) | Commit SHA (`master-audit`) | Status | Verification & Provisional Notes |
|---|---|---|---|---|---|
| **Obj. 1 (Stage B)** | Scientific, Evaluation, Citation & PDF Audit Fixes | `src/pmu_fsa/`, `scripts/`, `tests/test_objective1_fixes.py`, `docs/templates/`, `docs/references_verified.json` | `1edddd2` (`1edddd2f71ceaf950d1647f3eae34f6851ee9823`) | **VERIFIED** | Resolved all confirmed High/Medium audit findings (nested grouped CV target-scaled MLP, reserve-study parity & MVA-vs.-capability audit, matched-noise & delay-aug Ridge, OOF-locked `tau=0.66`, LW-Split Conformal `0.0208/0.0246 Hz`, gazetted CERC IEGC 2023, 34 verified refs). |
| **Obj. 1 (Stage B7)** | Regenerated Validated Benchmark, SSOT Docs, PDFs & Audit Reports | `data/manifest.json`, `data/processed/`, `models/` (`23` `.joblib`), `results/` (`55` CSV, `52` MD, `17` PNG + `17` PDF figs, `summary.json`), `README.md`, `docs/IEEE_BTP_Research_Paper.{md,pdf}` (`14 pp`), `docs/BTP_Final_Presentation.{html,pdf}` (`20 pp`), `BTP_Complete_Project_Guide.pdf` (`17 pp`), `reports/master_audit/` | `7b4d41d` (`7b4d41d5915bc1ca5388e6d089ed35c288a50f6b`) | **VERIFIED** | Clean uncontended full pipeline regeneration (`15/15` checks, `0` non-arresting, `0.0 MW` nameplate excess, `314/314` tests PASS, offline PDF visual QA PASS). |
| **Obj. 4 (Stage C)** | Conservative Code Readability Cleanup & Behavior Verification | `21` hand-edited Python files (`+50 / -86`, net `-36`) + synced provenance/docs/PDFs & `reports/master_audit/stage_c_cleanup_record.md` | `3aea6e8` (`3aea6e8fc29743a2ec7b320ba7d8e42656a103bf`), `91f097c` (`91f097cb22ac52d3b5226cf251fee5eaa11ee4d7`) | **VERIFIED** | AST-verified zero behavioral change (`23/23` `.joblib` `0.000e+00` diff, `0` scientific metric diffs across `55` CSVs & `summary.json`, `dataset_aggregate_sha256` bit-identical, final desktop latency `2.04 / 4.24 / 3.50 ms` on `Intel Core i7-9750H`). |
| **Obj. 2 (Stage D)** | Beginner-to-Advanced Project Learning Guide (PDF, Editable Markdown, Build Suite & Checklist) | `docs/learning_guide/BTP_Complete_Learning_Guide.pdf` (`118 pp`, `17.2 MB`), `docs/learning_guide/BTP_Complete_Learning_Guide.md` (`2,790` lines), `docs/learning_guide/build_learning_guide.py`, `data_loader.py`, `chapters/*.py`, `diagrams/*.svg` (`5` SVGs), `README_BUILD.md`, `coverage_checklist.md` | `33a7a7b` (`33a7a7b2f25605288e34cae96d63dbe9deccab26`) | **VERIFIED** | 100% live-extracted metrics, live traced scenario (`scen_gen35_loss650_ren20_ld100_000`), all `17` embedded figures with *Cannot Establish* guards, all `34` references with honest access status, live tracked-file & `541`-symbol AST API appendices; Stage F visual + parity QA PASS (`0` blank pages/leaks, repeated `<thead>` headers fixed). |
| **Obj. 3 (Stage E)** | NSUT Template-Compliant Final Presentation (Editable PPTX, Native Speaker Notes, Slide PDF & Presenter Guide) | `docs/presentation/BTP_Final_Presentation_NSUT.pptx` (`25` slides, `14` editable tables, `25/25` native speaker notes), `docs/presentation/BTP_Final_Presentation_NSUT.pdf` (`25 pp`), `docs/presentation/presenter_guide.md`, `build_nsut_deck.py`, `speaker_notes.py`, `export_pptx_pdf.py`, `presentation_config.json` | `f539b0c` (`f539b0cca96d3089f8ba31327ca2d096d6bf4186`) | **PROVISIONAL** *(scientifically **VERIFIED**; awaiting 4 user institutional confirmations)* | Exact NSUT template geometry (`13.3333" × 7.5000"`), Office Theme, `Calibri Light`/`Calibri`, native `sldNum` (`2–25`), exact NSUT seal placement, original template (`76,247` bytes) untouched, strictly monotonic `[1]..[34]` first-citation order, `15:00` (`900 s`) speaker-note/guide timing parity. **4 Provisional Items**: (1) `[ROLL NO. — CONFIRM]` for all 4 students, (2) template footer `Mid Term Review / EEEEC22 B. Tech Project - I`, (3) assumed `15+5 min` timing, (4) Slide 19 target IEEE publication venue. |
| **Stage F** | Cross-Deliverable Consistency Audit, Deliverables Index & Finalized Progress Record | `reports/master_audit/DELIVERABLES_INDEX.md`, `reports/master_audit/progress.md` | *(Stage F final audit commit on `master-audit`)* | **VERIFIED** | Cross-checked every headline metric, equation, validator check, citation order, PDF layout, and test gate across all deliverables; `git status` clean and pushed to `origin/master-audit`. |

---

## 2. Stage F Cross-Deliverable Verification Summary

All deliverables (`docs/learning_guide/`, `docs/presentation/`, 4 SSOT rendered docs, and `reports/master_audit/`) were independently verified against `results/summary.json`, `results/tables/*.csv`, and `data/manifest.json`:

- **Exact Numerical Parity Confirmed**:
  - **Primary Regression & OOD**: Ridge ID **`3.0 mHz`** / OOD **`5.6 mHz`** (exact `5.64 mHz`, $p_{\text{Holm}} = 0.0018$ vs. GBDT `17.2 mHz`, RF `20.7 mHz`, HGB `24.5 mHz`, MLP `7.0 mHz`, SVR `48.2 mHz`, SFR `116.7 mHz`).
  - **Nested Grouped CV (`N=270`)**: Ridge **`4.3 / 4.4 / 3.3 mHz`** (`LOGO/LOLO/LORO`, $R^2 \ge 0.9993$, worst `14.4 mHz @ gen_38`) vs. properly target-scaled MLP **`6.8 / 11.9 / 3.3 mHz`** (worst `15.7 mHz @ gen_38`, beating all tree ensembles `11.6–30.2 mHz`; zero fabricated "MLP collapse").
  - **Reserve-Adequacy Crossover & Rating Basis**: `10%` starved reserve (`564` sat., `95` non-arresting, `45.31 Hz` min) triggers **`2.51×`** ID reversal (**RF `36.4` / HGB `37.9` / GBDT `43.2 mHz`** vs. Ridge **`108.6 mHz`**); `Nameplate only` retains **`92`** saturated cases; enforcing MW capability $\sqrt{S^2 - Q_0^2}$ at `20%` raises saturation `272 -> 351` with **`17` non-arresting** scenarios exclusively at `1.10×` load (`6` label flips, `2` ID).
  - **Calibration, OOF Threshold & Conformal UQ**: OOF-locked `tau = 0.66` (`N=218`, Clopper–Pearson 95% FNR $\le 2.62\%$) achieves **`0/31`** ID (`0` FA) and **`1/277`** OOD (`2` FA); **LW-Split Conformal Ridge** (`N_cal=70`, `95.77%` guarantee) delivers exact **`0.0208 Hz` (`96.2%` ID, `100%` near `49.50 Hz`)** and **`0.0246 Hz` (`+18.3%`, `91.5%` OOD, `94.9%` near `49.50 Hz`)** (`3.2×` sharper than LW-GBDT, `16.5×` sharper than CQR).
  - **Operational Stress & ROCOF**: Matched-Noise Ridge **`3.5 / 4.6 mHz`** ID (`5 / 20 mHz` $\sigma_f$, `F1=1.000`) vs. Clean-Mismatched **`61.3 / 262.0 mHz`**; Delay-Augmented Ridge at `200 ms` **`4.2 / 5.2 mHz`** (`1` ID / `5` OOD missed vs. clean Ridge `272.4 / 238.2 mHz`); ROCOF variance reduction **`95.00%`** analytical (`94.99%` MC, `20×`) for 5-pt backward OLS vs. **`99.97%`** for 26-pt window OLS.
  - **Desktop Frame Latency (Explicitly Qualified)**: Pure Calibrated Ridge (Platt) **`2.04 ms` (`10.2%`)**, `+ LW-Split Conformal` **`4.24 ms` (`21.2%`)**, GBDT + Cal. GBDT **`3.50 ms` (`17.5%`)** on `Intel Core i7-9750H CPU @ 2.60GHz` (`20 ms` frame) — explicitly qualified everywhere as user-space desktop Python timing, NOT RTOS/HIL certification.
  - **Regulatory, Bibliography & Hygiene**: Verbatim gazetted CERC IEGC 2023 (`Reg. 30`, `Reg. 29(12) Table 2` `49.40 Hz` + Note 2, `Annexure-2 Clause 6(b)` `49.50 Hz`), **`34`** verified references (`28` DOI + `6` ISBN/URL/Regulatory), **`314`** tests (`165` unit + `149` E2E), zero stale `akshat2005jain` links or template placeholders in new deliverables.
- **Stage F Surgical Defects Caught & Resolved Before Commit**:
  - *Learning Guide (`docs/learning_guide/`)*: (1) Fixed Chromium repeated-`<thead>` MathJax glyph disappearance on split tables (e.g., Page 45) by converting all 12 table-header math expressions to native HTML + `fontCache: "none"`, visually verified crisp white on Page 45; (2) corrected Viva Q9 channel-separation check reference `Check 5 -> Check 4` (`4_nan_inf_and_channel_separation`); (3) clarified `dataset_validator.py` summary to state MD5 partition-rule consistency + SHA-256 partition hashes (`scenario_ids_sha256`).
  - *NSUT Presentation (`docs/presentation/`)*: (1) Corrected channel-separation check reference `Check 2 -> Check 4` in Slide 9 speaker notes & `presenter_guide.md` Q8; (2) reordered Slide 3 `cerc_iegc_2023` registration so all `34/34` citations appear in strictly monotonic first-citation order `[1]..[34]`; (3) aligned all 25 native speaker-note `[TIME:]` headers to sum to exact `15:00` (`900 s`) matching `presenter_guide.md`.

---

## 3. Exact Reproduction Commands

```bash
# 1. End-to-end scientific pipeline (all 750 scenarios, models, 55 CSV tables, 17 figures, summary.json, 4 SSOT docs)
PYTHONPATH=src .venv/bin/python3 scripts/run_all.py --config configs/default_50hz.yaml --with-figures

# 2. Verify SSOT rendered documentation byte-for-byte & rebuild offline paper/guide/HTML-slides PDFs
PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py --check
make check-docs
PYTHONPATH=src .venv/bin/python3 scripts/build_pdfs.py

# 3. Full automated test suite (314 passed: 165 unit + 149 E2E; run solo for clean timing)
PYTHONPATH=src .venv/bin/python3 -m pytest tests/ -q

# 4. Rebuild Beginner-to-Advanced Learning Guide (118-page A4 PDF + live-generated Markdown + 5 SVGs)
PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py
# Or re-export PDF directly after hand-editing Markdown:
PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py --pdf-only

# 5. Rebuild NSUT Final Presentation PPTX + Slide PDF (isolated helper venv; keeps .venv untouched)
python3 -m venv /tmp/pptx_venv && /tmp/pptx_venv/bin/pip install python-pptx pillow
/tmp/pptx_venv/bin/python docs/presentation/build_nsut_deck.py
/tmp/pptx_venv/bin/python docs/presentation/export_pptx_pdf.py \
  docs/presentation/BTP_Final_Presentation_NSUT.pptx \
  docs/presentation/BTP_Final_Presentation_NSUT.pdf

# 6. Finalize the 4 PROVISIONAL NSUT fields once confirmed by team & Dr. Deepak Kumar Gupta
/tmp/pptx_venv/bin/python docs/presentation/build_nsut_deck.py \
  --review-title "End Term Review" \
  --course-label "EEEECXX B. Tech Project - II" \
  --roll-numbers 2022UEE0001 2022UEE0002 2022UEE0003 2022UEE0004 \
  --pub-plan "Publication plan: Target IEEE <Confirmed Venue>."
```

---

## 4. Recommended Beginner Reading Order

Follow this five-step progression to build independent, first-principles mastery of the entire project:

1. **Step 1 — Start Here (Big Picture & Zero-Prerequisites Foundations):**
   Open **`docs/learning_guide/BTP_Complete_Learning_Guide.pdf`** and read the **Front Matter**, **Chapter 1** (end-to-end story + live traced contingency `scen_gen35_loss650_ren20_ld100_000`), and **Chapter 2** (electrical power, swing inertia, calculus/ODEs, PMU filtering, linear algebra, statistics, and Python taught from scratch).
2. **Step 2 — Deepen Methodology & Code Understanding:**
   Read **Chapters 3–5** of `BTP_Complete_Learning_Guide.pdf` alongside the live source files in `src/pmu_fsa/` (using **Appendices A–C** as your symbol glossary, tracked-file map, and `541`-symbol API desk reference). Run the commands in Chapter 5 to inspect `data/processed/features.csv`, load `models/linear.joblib`, and run `pytest tests/test_provenance.py tests/test_doc_consistency.py -q`.
3. **Step 3 — Master the Experimental Evidence & Honest Limits:**
   Read **Chapters 6–8** of `BTP_Complete_Learning_Guide.pdf` (every figure `fig01`–`fig17`, all `34` references with honest access status, and deployment prerequisites), then read **`README.md`** and **`docs/IEEE_BTP_Research_Paper.pdf`** (`14` pages) to see the concise publication-grade synthesis.
4. **Step 4 — Practice Reasoning, Debugging & Viva Defense:**
   Complete **Chapter 9** of `BTP_Complete_Learning_Guide.pdf` (10 worked exercises, 4 debugging labs, 4 anti-pitfall scenarios, and 20 reasoning-based viva questions), then rehearse with **`docs/presentation/presenter_guide.md`** and **`docs/presentation/BTP_Final_Presentation_NSUT.pptx`** (using native Presenter View speaker notes on all 25 slides; preview quickly via **`docs/presentation/BTP_Final_Presentation_NSUT.pdf`**).
5. **Step 5 — Audit Provenance & Claim-to-Evidence Traceability (Optional Deep Dive):**
   Inspect **`reports/master_audit/objective1_fixes_and_claim_evidence_map.md`**, **`reports/master_audit/stage_b5_literature_matrix.md`**, and **`reports/master_audit/stage_c_cleanup_record.md`** to verify how every claim, number, citation, and refactor traces back to raw evidence and automated tests.
