# Stage D (Objective 2) — Comprehensive Learning Guide Coverage & Verification Checklist

- **Anchored Git Commit & Branch**: `91f097c` on `master-audit`
- **Verified Provenance Hash (`source_tree_sha256`)**: `120cb5b7477b70bb29dc9e260607b7627a7cdf334051d41c732e04c384163ffb` (unchanged — `docs/learning_guide/` verified outside `src/pmu_fsa/provenance.py:RESULT_SOURCE_GLOBS`)
- **Compiled PDF**: `docs/learning_guide/BTP_Complete_Learning_Guide.pdf` (**118 pages**, `17,185,402` bytes, ISO A4 `595.0 × 841.9 pt`, final page `4,889` chars, `0` blank pages, `0` MathJax/HTML leaks, `0` control-char issues)
- **Editable Source**: `docs/learning_guide/BTP_Complete_Learning_Guide.md` (`389,633` chars, `2,790` lines)

---

## 1. Pedagogy & Scientific Honesty Standard (`D1`)

| Requirement | Status | Verification Evidence |
|---|---|---|
| Zero prior knowledge assumed (EE, power systems, Python, CS, calculus, linear algebra, probability/stats, ML, research) | **PASS** | Chapter 1 analogies + Chapter 2 (Sections 2.1–2.9 from scratch) + Appendix A glossary |
| 6-part structure per major concept: what, why, how, repo `file:line`, assumptions/limits (where analogy stops), self-check | **PASS** | Color-coded callout boxes (`[Code Anchor]`, `[Assumptions & Where the Analogy Stops]`, `[Quick Self-Check]`) across Chapters 1–9 |
| Every equation explained in plain English with all symbols & units defined | **PASS** | Chapters 1–3, 9 + Appendix A.1 symbol/unit reference; MathJax SVG verified `0` leaks across 118 pages |
| Worked numerical examples cleanly separated (`[Illustrative Worked Example]` vs. `[Verified Project Result]`) | **PASS** | Distinct gold (`box-example`) vs. emerald (`box-verified`) callout boxes throughout |
| **ZERO hand-typed project results**: 100% pulled live from `summary.json`, `manifest.json`, `results/tables/*.csv`, `references_verified.json`, `features.csv`, `models/*.joblib`, `git ls-files`, and Python `ast` | **PASS** | `docs/learning_guide/data_loader.py` extracts all metrics, counts, p-values, latency numbers, traced scenario math, 286 tracked files, 541 AST symbols, and 34 references dynamically at build time |

---

## 2. Structural Content Coverage (`D2` — Front Matter + 9 Chapters + 4 Appendices)

| Section | PDF Pages | Verified Coverage Highlights | Status |
|---|---|---|---|
| **Front Matter** | p. 1–4 | Full-bleed cover (`91f097c`, `314` tests, team + Dr. Deepak Kumar Gupta), navigable chapter/section TOC, reading tracks & callout conventions | **PASS** |
| **Chapter 1 — Purpose & End-to-End Story** | p. 5–11 | Frequency, nadir, verbatim CERC IEGC 2023 (`Reg. 30`, `Reg. 29(12) Table 2` `49.40 Hz` + `Note 2`, `Annexure-2 Clause 6(b)` `49.50 Hz`), SCADA vs. 50-fps PMUs, `1.0 s` causal rule, live step-by-step trace of **`scen_gen35_loss650_ren20_ld100_000`** (all 14 standardized Ridge contributions `w_j*z_j`, `49.1120 vs. 49.1129 Hz` = `-0.90 mHz`, LW-Conformal `[49.1015, 49.1198] Hz`, Platt `P=3.59e-13 < 0.66`), `causal_window_timeline.svg`, `fig01` | **PASS** |
| **Chapter 2 — Foundations From Scratch** | p. 12–20 | Active/reactive power, per-unit, inertia/damping/governors/droop/reserves, calculus/ODEs/`RK45`, sampling & exact 5-pt (`95.00%`) vs. 26-pt (`99.97%`) OLS ROCOF, Kron reduction, Ridge vs. trees vs. target-scaled MLP, Brier/ECE/Platt/PAVA/conformal/Holm tests, Python/NumPy/pandas/sklearn, `power_balance_bicycle.svg` | **PASS** |
| **Chapter 3 — Scientific Methodology** | p. 21–31 | Live 10-gen table, NR AC power flow, Kron + 6-iter `t0+` constant-$P$ loop (`|V|^2 >= 0.65`, floor `0.8062 pu`), 3-state ODE + `Pmax = min((1+m)|Pm0|, S_rated)` + post-lag non-windup freeze + MVA-vs.-capability (`17` non-arresting @ `1.10x`), Approach B invariance proof (`+0.26% / -0.17%` Bus 31 nuance), dense COI vs. `3.17 mHz` PMU gap, all 14 canonical features, all 10 regressors & 9 classifiers, matched tuning, nested grouped CV, 5-fold OOF Platt & 6-knot PAVA, OOF-locked `tau=0.66` + Clopper–Pearson + Bayes ratios, Lei LW-Split Conformal (`train_dist_median_`) & Romano CQR, paired permutation + Holm, `kron_reduction_flow.svg`, `data_leakage_firewall.svg` | **PASS** |
| **Chapter 4 — Code Walkthrough & Architecture** | p. 32–36 | Annotated directory tree, 5 subsystems, all 11 CLI scripts, config/provenance (`source_tree_sha256`, `quantize.py`) & SSOT architecture, honest 4-way canonical vs. generated/binary/historical separation, substantive walkthrough of core source/test files | **PASS** |
| **Chapter 5 — Operation, Testing, Debugging & First Contribution** | p. 37–41 | `requirements.lock` setup, one-command & per-stage reproduction, live `.npz`/`.csv`/`.json`/`.joblib` Python recipes, full `314`-test inventory (`165` unit + `149` E2E), 7 debugging pitfalls, provenance-safe editing & first contribution tutorial | **PASS** |
| **Chapter 6 — Complete Experimental Results & Honest Interpretation** | p. 42–53 | ALL **17 figures (`fig01`–`fig17`)** embedded & explained with axes/units, generation path, verified findings, AND explicit **What This Plot CANNOT Establish**; live tables for nested grouped CV (Ridge `4.3/4.4/3.3`, target-scaled MLP `6.8/11.9/3.3` beating trees, zero fabricated MLP collapse), ID/OOD + Holm tests, 4-margin reserve crossover (`10%` RF `36.4`/HGB `37.9`/GBDT `43.2` vs. Ridge `108.6`; `Nameplate only` `92` sat.), MVA vs. capability, classification/calibration/`tau=0.66` (`0/31` ID, `1/277` OOD), Conformal (`LW Ridge 0.0208 Hz [96.2%] ID / 0.0246 Hz [91.5%] OOD`), Matched vs. Clean-Mismatched Noise (`3.5/4.6` vs. `61.3/262.0 mHz`), Delay & Delay-Augmented Ridge (`4.2/5.2 mHz`, `1` ID / `5` OOD missed), Window/Sparse/25-fps (explicit `train`-only GBDT attribution), and Desktop Latency (`2.04 / 4.24 / 3.50 ms` on `Intel Core i7-9750H`, NOT RTOS deployment proof!), `linear_vs_saturation_crossover.svg` | **PASS** |
| **Chapter 7 — Academic Context & Complete Literature Guide** | p. 54–65 | Problem framing, 4 literature gaps (honestly aligned with `DSA-SafetyBench [16]` and `X. Liu et al. [28]`), 9 threats to validity, `CONTRIBUTIONS.md` attribution, and structured summaries of ALL **34 verified references (`[1]`–`[34]`)** with exact honest access status (`3` `FULL-TEXT INSPECTED`, `25` `ABSTRACT/METADATA ONLY`, `6` `SECONDARY/STANDARD SUMMARY`) | **PASS** |
| **Chapter 8 — Practical Applications, Prerequisites & Improvements** | p. 66–68 | Demonstrated simulation capability vs. advisory EMS use, 6 non-negotiable deployment prerequisites (event trigger, bad-data/dropouts, EMT/IBR/reheat, HIL/RTOS, drift calibration, multi-event), prioritized `P0`–`P3` roadmap | **PASS** |
| **Chapter 9 — Roadmap, Exercises, Debugging & Viva Prep** | p. 69–75 | 4-stage study plan, 10 worked exercises with complete explained answers, 4 hands-on debugging labs, 4 anti-pitfall experiment scenarios, and **20 reasoning-based viva questions** | **PASS** |
| **Appendix A — Notation & Glossary** | p. 76–78 | Complete symbol/unit reference table + plain-English glossary | **PASS** |
| **Appendix B — Live Tracked-File Inventory** | p. 79–83 | Generated live from `git ls-files` (`286` tracked files; `42` in `source_tree_sha256`; repetitive artifacts cleanly grouped) | **PASS** |
| **Appendix C — Live Project API Reference** | p. 84–116 | Extracted live via Python `ast` across `src/pmu_fsa/` & `scripts/`: `43` modules, `46` classes, `249` methods, `246` functions (`541` total symbols with signatures, line anchors, purposes, side effects & imports) | **PASS** |
| **Appendix D — 34-Entry Verified IEEE Bibliography** | p. 117–118 | Complete 34-entry IEEE bibliography (`28` DOI + `6` ISBN/arXiv/JSTOR/CERC; `0` fabricated) with honest access status & dropped `[17]` audit note | **PASS** |

---

## 3. PDF Production, Visual QA & Repository Integrity Gates (`D3`)

- **Offline Build**: Headless Chrome (`--no-pdf-header-footer`, `--proxy-server=http://127.0.0.1:9`) using vendored `docs/vendor/{marked.min.js,tex-svg.js}` with offline autoload guard (`packages: { "[-]": ["autoload"] }`). Supports full live build (`build_learning_guide.py`), `--md-only`, and `--pdf-only` (re-exporting directly from manually edited Markdown).
- **Programmatic PDFKit Audit**: `118` A4 pages, `0` low-text/blank pages, `0` MathJax/TeX/HTML/control-char leaks, balanced final page (`4,889` chars).
- **Visual Inspection Passes (`read_file` on Swift PDFKit PNGs across Cover, TOC, Ch. 1–9, SVGs, Tables, Figures, Viva, Appendices A–D, Final Page)**:
  - Pass 1 caught (1) MathJax offline autoload failure on `\boldsymbol` (fixed globally -> `0` leaks), (2) Markdown 4-space indentation inside Cover HTML (fixed -> full-bleed edge-to-edge cover), (3) dark MathJax glyphs on dark-navy `<th>` headers (fixed -> crisp pure white), (4) `Figure 6.9` caption loss/asterisks (fixed -> 100% caption preservation), (5) mid-word table wraps & split Viva cards (fixed -> `table-layout: auto` on wide tables + `break-inside: avoid` on `.viva-item`), (6) 3 single-backslash TeX escapes (`\text`, `\alpha`) in f-strings (fixed -> `0` control chars), and (7) 3-row spillover onto page 119 (fixed -> balanced page 118).
  - Pass 2 visually confirmed all 7 fixes across cover, SVGs, equations, figures, tables, and final page; Pass 3 (post-Stage-F audit `#131`) set `svg: { fontCache: "none" }`, converted all 12 table-header math cells to native HTML so repeated continuation `<thead>` headers render crisp white `R²` / `p_Holm` on Page 45+, corrected Viva Q9 channel-separation check number (`Check 4`), clarified Ch. 4 MD5 partition-rule + SHA-256 partition hashes (`scenario_ids_sha256`), and visually verified Page 44–45 spotless; `/tmp/obj2_pdf_check` deleted.
- **Repository Invariants Verified After Final Build**:
  - `scripts/render_docs.py --check`: **PASS**
  - `pytest tests/test_provenance.py tests/test_doc_consistency.py -q`: **14 passed, 0 failed**
  - Strict file ownership confirmed via `git status -s`: all changes strictly inside `docs/learning_guide/` (uncommitted as instructed).
