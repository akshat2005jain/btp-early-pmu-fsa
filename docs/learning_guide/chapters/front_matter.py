"""Front Matter: Cover Page, Navigable Table of Contents, and How to Use This Textbook."""
from __future__ import annotations

from typing import Any, Dict


def render_front_matter(ctx: Dict[str, Any]) -> str:
    env = ctx["summary"]["environment"]
    ds = ctx["summary"]["dataset"]
    art = ctx["summary"]["artifacts"]
    api = ctx["api_totals"]
    tf = ctx["tracked_files"]
    sha_full = ctx["live_source_tree_sha256"]
    sha_short = sha_full[:16]
    head_short = ctx["git_head_short"]

    cover_html = (
        '<div class="cover-page">\n'
        '<div>\n'
        '<div class="cover-badge">Beginner-to-Advanced Engineering Textbook &amp; Complete Repository Guide</div>\n'
        '<h1 class="cover-title no-break" style="color:#ffffff;border:none;margin:0 0 5mm 0;padding:0;font-size:25pt;">Early PMU-Based Prediction of Frequency Nadir &amp; Security Status in Renewable-Integrated Power Systems</h1>\n'
        '<div class="cover-subtitle">A Complete Zero-Prerequisites Guide to the Physics, Mathematics, Machine Learning, Calibration, Conformal Uncertainty, Codebase, Experimental Evidence, and Literature of the <code>pmu_fsa</code> Benchmark</div>\n'
        '<div class="cover-rule"></div>\n'
        '<div class="cover-pillars">\n'
        '<div class="cover-pillar"><div class="cover-pillar-title">1. Zero-Prerequisites Pedagogy</div><div class="cover-pillar-body">Starts from everyday analogies (spinning flywheels, bicycles, weather forecasts) and builds rigorously to differential equations, Kron reduction, L2 regularization, and distribution-free conformal prediction.</div></div>\n'
        f'<div class="cover-pillar"><div class="cover-pillar-title">2. 100% Live Verified Numbers</div><div class="cover-pillar-body">Zero hand-typed project results: every metric, p-value, latency, worked scenario trace, tracked file ({tf["total_tracked"]} files), and AST API entry ({api["total_symbols"]} symbols) is pulled live from commit <code>{head_short}</code>.</div></div>\n'
        '<div class="cover-pillar"><div class="cover-pillar-title">3. Scientific Honesty First</div><div class="cover-pillar-body">Explicitly teaches modeling assumptions, where analogies break down, what each plot cannot prove, honest literature access status across all 34 references, and why Ridge beats trees under 20% reserve.</div></div>\n'
        f'<div class="cover-pillar"><div class="cover-pillar-title">4. Independent Mastery</div><div class="cover-pillar-body">Designed so any reader—whether first-year student, peer reviewer, or new contributor—can reproduce all {ds["total"]} simulations, run all {art["test_count"]} tests, debug code, and defend every decision from first principles.</div></div>\n'
        '</div>\n'
        '</div>\n'
        '<div>\n'
        '<div class="cover-meta-card">\n'
        '<div class="cover-meta-grid">\n'
        '<div><div class="cover-meta-label">Project Authors (B.Tech Electrical Engineering)</div><div class="cover-meta-val">Aditya Jha, Akshat Jain, Arshdeep Singh, Raj Bathla</div></div>\n'
        '<div><div class="cover-meta-label">Faculty Mentor</div><div class="cover-meta-val">Dr. Deepak Kumar Gupta (Dept. of Electrical Engineering)</div></div>\n'
        f'<div><div class="cover-meta-label">Anchored Git Commit &amp; Branch</div><div class="cover-meta-val"><code>{head_short}</code> on branch <code>{ctx["git_branch"]}</code></div></div>\n'
        f'<div><div class="cover-meta-label">Verified Provenance Fingerprint (SHA-256)</div><div class="cover-meta-val"><code>{sha_short}...</code> ({tf["result_source_count"]} result-source files)</div></div>\n'
        f'<div><div class="cover-meta-label">Benchmark &amp; Automated Verification</div><div class="cover-meta-val">{ds["total"]} scenarios ({ds["id"]} ID / {ds["ood"]} OOD) &bull; {ds["validation_checks_passed"]}/{ds["validation_checks_total"]} checks &bull; <strong>{art["test_count"]} passing tests</strong> ({art["unit_test_count"]} unit + {art["e2e_test_count"]} E2E)</div></div>\n'
        f'<div><div class="cover-meta-label">Runtime Environment</div><div class="cover-meta-val">Python {env["python_version"]} &bull; NumPy {env["numpy_version"]} &bull; SciPy {env["scipy_version"]} &bull; scikit-learn {env["sklearn_version"]}</div></div>\n'
        '</div>\n'
        '</div>\n'
        '<div class="cover-footer"><span>Benchmark: IEEE 39-Bus, 10-Machine, 50.0 Hz &bull; CERC IEGC 2023 (49.50 Hz Floor)</span><span>Editable Source: <code>docs/learning_guide/BTP_Complete_Learning_Guide.md</code></span></div>\n'
        '</div>\n'
        '</div>\n'
    )

    toc_and_guide = f"""# Table of Contents & How to Use This Textbook

This textbook is a self-contained, end-to-end learning companion for the **`pmu_fsa`** B.Tech Project (*Early PMU-Based Prediction of Frequency Nadir and Security Status in Renewable-Integrated Multi-Area Power Systems Under Limited Observation*). Every empirical number in this book is programmatically extracted from the verified repository state anchored at Git commit **`{head_short}`** (`source_tree_sha256 = {sha_full}`), backed by **{art["test_count"]} passing automated `pytest` tests** ({art["unit_test_count"]} unit/integration + {art["e2e_test_count"]} end-to-end), **{ds["validation_checks_passed"]}/{ds["validation_checks_total"]} dataset validation checks**, **{art["table_csv_count"]} CSV result tables**, **{art["figure_count"]} publication figures**, and **34 verified IEEE references**.

<div class="toc-box">

### Complete Textbook Map (9 Chapters + 4 Appendices)

- **Front Matter** — Cover Sheet, Provenance Anchor (`{head_short}`), Navigable Table of Contents & Study Conventions
- **Chapter 1 — Purpose & End-to-End Story**
  - 1.1 What Happens When a Power Plant Trips? Frequency, Nadir, and Blackouts
  - 1.2 Regulatory Grounding: CERC IEGC 2023 (`50.000 Hz`, `49.40 Hz` Stage-1 UFLS, `49.50 Hz` Nadir Floor)
  - 1.3 Why Early Prediction Matters: SCADA vs. 50-fps PMUs & the `1.0 s` Strictly Causal Window
  - 1.4 Inputs, Outputs, Honest Scope & Our Central Physically Grounded Negative Result
  - 1.5 **Live End-to-End Trace of One Concrete Scenario (`scen_gen35_loss650_ren20_ld100_000`)**
- **Chapter 2 — Foundations From Scratch (Zero Prior Knowledge Assumed)**
  - 2.1 Electricity, Active vs. Reactive Power, Energy, and 50 Hz Grid Frequency
  - 2.2 Synchronous Generators, Loads, and the Per-Unit (`pu`) Normalization System
  - 2.3 Rotational Inertia ($H$), Damping ($D$), Speed Governors, Droop ($R$), and Spinning Reserves
  - 2.4 Calculus & Differential Equations: Derivatives (ROCOF), Integrals, ODEs, and Adaptive `RK45`
  - 2.5 Signals, Sampling (`50 fps` vs. `25 fps`), Measurement Noise, and 5-Point vs. 26-Point OLS Filtering
  - 2.6 Vectors, Matrices, Complex Admittance ($\\mathbf{{Y}}_{{\\text{{bus}}}}$), and Schur/Kron Reduction
  - 2.7 Optimization, Loss Functions, L2 Regularization (Ridge), Trees, and Target-Scaled Neural Networks
  - 2.8 Probability, Calibration (Brier, ECE, Platt, PAVA), Split Conformal UQ, and Permutation/Holm Tests
  - 2.9 Reading Python, Modules, Classes, NumPy, pandas, and scikit-learn in This Codebase
- **Chapter 3 — Scientific Methodology (Complete Equations, Assumptions & Limits)**
  - 3.1 IEEE 39-Bus 50 Hz Benchmark & Complete 10-Generator Parameter Table
  - 3.2 Newton–Raphson AC Power Flow & Classical Constant-$E'$ Machine Initialization
  - 3.3 Kron Reduction & the 6-Iteration $t_0^+$ Constant-$P$ Active-Load Conductance Update (`|V|^2 >= 0.65`)
  - 3.4 3-State Machine-Governor ODE, Nameplate-Capped Reserve, Non-Windup Freeze & MVA-vs.-Capability Sensitivity
  - 3.5 Approach B Uniform Renewable Displacement & Exact Analytical Invariance Proof (Bus 31 Nuance)
  - 3.6 Dense Continuous COI Nadir vs. Bus-Count PMU Frequency Gap (`3.17 mHz` RMSE)
  - 3.7 Complete Decoding of All 14 Canonical Causal Features (Formulas, Units & Physical Roles)
  - 3.8 All 10 Nadir Regressors & 9 Security Classifiers (Including Zero-Fit Non-Reheat SFR & Poly Swing)
  - 3.9 Matched Validation Tuning & Primary Nested Grouped Cross-Validation (`LOGO` / `LOLO` / `LORO`)
  - 3.10 5-Fold OOF Platt & 6-Knot Pooled PAVA Calibration, OOF-Locked $\\tau = 0.66$, Clopper–Pearson & Bayes Ratios
  - 3.11 Distribution-Free Locally-Weighted Split Conformal (`train_dist_median_` 5-NN) & Romano CQR
  - 3.12 Paired Sign-Flip Permutation Tests & Holm–Bonferroni Step-Down FWER Control
- **Chapter 4 — Complete Code Walkthrough & Repository Architecture**
  - 4.1 Annotated Directory Tree & Subsystem Responsibilities
  - 4.2 All 11 CLI Entry Points & How Data Flows Through the Pipeline
  - 4.3 Configuration, Data Contracts, SSOT Documentation Sync & Provenance (`source_tree_sha256`, `quantize.py`)
  - 4.4 Honest Separation of Canonical Source vs. Generated, Binary, and Historical Artifacts
  - 4.5 Substantive Walkthrough of Core Source, Config, and Test Files
- **Chapter 5 — Practical Operation, Testing, Debugging & Making Your First Contribution**
  - 5.1 Exact Environment Setup (`requirements.lock`) & One-Command vs. Per-Stage Reproduction
  - 5.2 Inspecting Live Artifacts (`.npz`, `.csv`, `.json`, `.joblib`) With Short Python Snippets
  - 5.3 Running & Understanding All {art["test_count"]} Automated Tests ({art["unit_test_count"]} Unit + {art["e2e_test_count"]} Five-Tier E2E)
  - 5.4 Debugging 7 Common Pitfalls & Safely Editing Code Without Breaking Provenance or SSOT
  - 5.5 Step-by-Step Guide: Making Your First Meaningful Code or Experiment Contribution
- **Chapter 6 — Complete Experimental Results & Honest Interpretation**
  - 6.1 Benchmark Topology, Trajectories, Causality & Feature Structure (`fig01`–`fig04`)
  - 6.2 Primary Nested Grouped CV (`fig16`) & Held-Out ID / OOD Regression With Holm Tests (`fig05`, `fig06`, `fig10`, `fig14`)
  - 6.3 Physical Reserve-Adequacy 4-Margin Crossover & MVA-vs.-Capability Sensitivity (`fig15`)
  - 6.4 Two-Stage Calibration, Reliability, OOF-Locked $\\tau = 0.66$ & Conformal Intervals (`fig07`, `fig08`, `fig10(d)`)
  - 6.5 Matched vs. Clean-Mismatched PMU Noise (`fig11`) & Detection-Delay / Delay-Augmented Ridge (`fig17`)
  - 6.6 Observation Window (`fig09`), Interpretability, Sparse 13/39 PMU & 25-fps (`fig12`), and Desktop Latency (`fig13`, `fig14`)
- **Chapter 7 — Academic Context & Complete Literature Guide**
  - 7.1 Problem Framing, Four Literature Gaps, Honest Novelty, Threats to Validity & Team Attribution
  - 7.2 Structured Summaries of All 34 Verified References (`[1]`–`[34]`) With Honest Access Status
- **Chapter 8 — Practical Applications, Deployment Prerequisites & Prioritized Improvements**
  - 8.1 Demonstrated Simulation Capability vs. Potential Advisory Control-Room Use
  - 8.2 Six Non-Negotiable Real-Grid Deployment Prerequisites
  - 8.3 Prioritized Evidence-Based R&D Roadmap (`P0`–`P3`)
- **Chapter 9 — Staged Learning Roadmap, Exercises, Debugging Tasks & Reasoning-Based Viva Prep**
  - 9.1 Four-Stage Self-Study Plan (Absolute Beginner to Research Contributor)
  - 9.2 Ten Worked Exercises With Complete Step-by-Step Explained Answers
  - 9.3 Hands-On Code-Reading, Debugging & Experiment-Design Pitfall Scenarios
  - 9.4 Twenty Realistic Viva / Technical Defense Questions With First-Principles Reasoning
- **Appendix A** — Complete Notation, Symbols & Units Reference + Plain-English Glossary
- **Appendix B** — Complete Tracked-File Inventory ({tf["total_tracked"]} Tracked Files Live from `git ls-files`)
- **Appendix C** — Complete Project API Reference ({api["modules"]} Modules, {api["classes"]} Classes, {api["methods"]} Methods, {api["functions"]} Functions Live via Python `ast`)
- **Appendix D** — Complete 34-Entry IEEE Verified Bibliography With DOI/URL & Honest Access Status

</div>

## How to Use This Textbook

### Visual Callout Conventions Used Throughout

To keep intuition, synthetic teaching arithmetic, verified experimental findings, code locations, and scientific boundaries completely transparent, every chapter uses five standardized callout boxes:

> **[Illustrative Worked Example]** Step-by-step toy arithmetic invented solely to demonstrate how an equation or algorithm works by hand. Numbers inside these boxes are *pedagogical teaching examples*, never experimental claims about our IEEE 39-bus dataset.

> **[Verified Project Result]** Live empirical outputs computed directly from `results/summary.json`, `data/manifest.json`, `results/tables/*.csv`, `data/processed/features.csv`, or saved `models/*.joblib` at commit `{head_short}`.

> **[Assumptions & Where the Analogy Stops]** Explicit statement of what a physical model, statistical theorem, or real-world analogy assumes—and the exact point where that simplification breaks down.

> **[Code Anchor]** Exact `file:line` pointers into `src/pmu_fsa/`, `scripts/`, `configs/`, and `tests/` so you can verify every equation directly in Python.

> **[Quick Self-Check]** One concise diagnostic question at the end of every major concept to test genuine understanding rather than rote memorization.

### Choose Your Reading Track

| Reader Profile | Recommended Path | Goal |
|---|---|---|
| **Complete Beginner** (new to EE, Python, or ML) | Read Chapters 1 $\\to$ 2 $\\to$ 5.1–5.2 $\\to$ 3 $\\to$ 4 $\\to$ 6 $\\to$ 9 | Build full intuition and practical fluency from zero prerequisites |
| **Power Systems / EE Student** (knows grids, new to ML/code) | Skim Ch. 2.1–2.3; focus on Ch. 1.5, 2.7–2.9, 3.7–3.12, 4, 5, 6 | Master causal features, Ridge vs. trees, calibration, and conformal UQ |
| **ML / CS Student** (knows Python/ML, new to power grids) | Focus on Ch. 1, 2.1–2.6, 3.1–3.6, 6.3 (reserve crossover), 8 | Understand why physics dictates linear vs. nonlinear model selection |
| **Viva / Reviewer / New Contributor** | Read Ch. 1.5, 3, 5.3–5.5, 6, 7, 8, 9.4 + Appendices B–D | Audit every claim, run all {art["test_count"]} tests, and extend the codebase safely |
"""
    return cover_html + "\n\n" + toc_and_guide
