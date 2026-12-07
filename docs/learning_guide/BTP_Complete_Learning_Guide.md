<div class="cover-page">
<div>
<div class="cover-badge">Beginner-to-Advanced Engineering Textbook &amp; Complete Repository Guide</div>
<h1 class="cover-title no-break" style="color:#ffffff;border:none;margin:0 0 5mm 0;padding:0;font-size:25pt;">Early PMU-Based Prediction of Frequency Nadir &amp; Security Status in Renewable-Integrated Power Systems</h1>
<div class="cover-subtitle">A Complete Zero-Prerequisites Guide to the Physics, Mathematics, Machine Learning, Calibration, Conformal Uncertainty, Codebase, Experimental Evidence, and Literature of the <code>pmu_fsa</code> Benchmark</div>
<div class="cover-rule"></div>
<div class="cover-pillars">
<div class="cover-pillar"><div class="cover-pillar-title">1. Zero-Prerequisites Pedagogy</div><div class="cover-pillar-body">Starts from everyday analogies (spinning flywheels, bicycles, weather forecasts) and builds rigorously to differential equations, Kron reduction, L2 regularization, and distribution-free conformal prediction.</div></div>
<div class="cover-pillar"><div class="cover-pillar-title">2. 100% Live Verified Numbers</div><div class="cover-pillar-body">Zero hand-typed project results: every metric, p-value, latency, worked scenario trace, tracked file (286 files), and AST API entry (541 symbols) is pulled live from commit <code>91f097c</code>.</div></div>
<div class="cover-pillar"><div class="cover-pillar-title">3. Scientific Honesty First</div><div class="cover-pillar-body">Explicitly teaches modeling assumptions, where analogies break down, what each plot cannot prove, honest literature access status across all 34 references, and why Ridge beats trees under 20% reserve.</div></div>
<div class="cover-pillar"><div class="cover-pillar-title">4. Independent Mastery</div><div class="cover-pillar-body">Designed so any reader—whether first-year student, peer reviewer, or new contributor—can reproduce all 750 simulations, run all 314 tests, debug code, and defend every decision from first principles.</div></div>
</div>
</div>
<div>
<div class="cover-meta-card">
<div class="cover-meta-grid">
<div><div class="cover-meta-label">Project Authors (B.Tech Electrical Engineering)</div><div class="cover-meta-val">Aditya Jha, Akshat Jain, Arshdeep Singh, Raj Bathla</div></div>
<div><div class="cover-meta-label">Faculty Mentor</div><div class="cover-meta-val">Dr. Deepak Kumar Gupta (Dept. of Electrical Engineering)</div></div>
<div><div class="cover-meta-label">Anchored Git Commit &amp; Branch</div><div class="cover-meta-val"><code>91f097c</code> on branch <code>master-audit</code></div></div>
<div><div class="cover-meta-label">Verified Provenance Fingerprint (SHA-256)</div><div class="cover-meta-val"><code>120cb5b7477b70bb...</code> (42 result-source files)</div></div>
<div><div class="cover-meta-label">Benchmark &amp; Automated Verification</div><div class="cover-meta-val">750 scenarios (270 ID / 480 OOD) &bull; 15/15 checks &bull; <strong>314 passing tests</strong> (165 unit + 149 E2E)</div></div>
<div><div class="cover-meta-label">Runtime Environment</div><div class="cover-meta-val">Python 3.9.6 &bull; NumPy 2.0.2 &bull; SciPy 1.13.1 &bull; scikit-learn 1.6.1</div></div>
</div>
</div>
<div class="cover-footer"><span>Benchmark: IEEE 39-Bus, 10-Machine, 50.0 Hz &bull; CERC IEGC 2023 (49.50 Hz Floor)</span><span>Editable Source: <code>docs/learning_guide/BTP_Complete_Learning_Guide.md</code></span></div>
</div>
</div>


# Table of Contents & How to Use This Textbook

This textbook is a self-contained, end-to-end learning companion for the **`pmu_fsa`** B.Tech Project (*Early PMU-Based Prediction of Frequency Nadir and Security Status in Renewable-Integrated Multi-Area Power Systems Under Limited Observation*). Every empirical number in this book is programmatically extracted from the verified repository state anchored at Git commit **`91f097c`** (`source_tree_sha256 = 120cb5b7477b70bb29dc9e260607b7627a7cdf334051d41c732e04c384163ffb`), backed by **314 passing automated `pytest` tests** (165 unit/integration + 149 end-to-end), **15/15 dataset validation checks**, **55 CSV result tables**, **17 publication figures**, and **34 verified IEEE references**.

<div class="toc-box">

### Complete Textbook Map (9 Chapters + 4 Appendices)

- **Front Matter** — Cover Sheet, Provenance Anchor (`91f097c`), Navigable Table of Contents & Study Conventions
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
  - 2.6 Vectors, Matrices, Complex Admittance ($\mathbf{Y}_{\text{bus}}$), and Schur/Kron Reduction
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
  - 3.10 5-Fold OOF Platt & 6-Knot Pooled PAVA Calibration, OOF-Locked $\tau = 0.66$, Clopper–Pearson & Bayes Ratios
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
  - 5.3 Running & Understanding All 314 Automated Tests (165 Unit + 149 Five-Tier E2E)
  - 5.4 Debugging 7 Common Pitfalls & Safely Editing Code Without Breaking Provenance or SSOT
  - 5.5 Step-by-Step Guide: Making Your First Meaningful Code or Experiment Contribution
- **Chapter 6 — Complete Experimental Results & Honest Interpretation**
  - 6.1 Benchmark Topology, Trajectories, Causality & Feature Structure (`fig01`–`fig04`)
  - 6.2 Primary Nested Grouped CV (`fig16`) & Held-Out ID / OOD Regression With Holm Tests (`fig05`, `fig06`, `fig10`, `fig14`)
  - 6.3 Physical Reserve-Adequacy 4-Margin Crossover & MVA-vs.-Capability Sensitivity (`fig15`)
  - 6.4 Two-Stage Calibration, Reliability, OOF-Locked $\tau = 0.66$ & Conformal Intervals (`fig07`, `fig08`, `fig10(d)`)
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
- **Appendix B** — Complete Tracked-File Inventory (286 Tracked Files Live from `git ls-files`)
- **Appendix C** — Complete Project API Reference (43 Modules, 46 Classes, 249 Methods, 246 Functions Live via Python `ast`)
- **Appendix D** — Complete 34-Entry IEEE Verified Bibliography With DOI/URL & Honest Access Status

</div>

## How to Use This Textbook

### Visual Callout Conventions Used Throughout

To keep intuition, synthetic teaching arithmetic, verified experimental findings, code locations, and scientific boundaries completely transparent, every chapter uses five standardized callout boxes:

> **[Illustrative Worked Example]** Step-by-step toy arithmetic invented solely to demonstrate how an equation or algorithm works by hand. Numbers inside these boxes are *pedagogical teaching examples*, never experimental claims about our IEEE 39-bus dataset.

> **[Verified Project Result]** Live empirical outputs computed directly from `results/summary.json`, `data/manifest.json`, `results/tables/*.csv`, `data/processed/features.csv`, or saved `models/*.joblib` at commit `91f097c`.

> **[Assumptions & Where the Analogy Stops]** Explicit statement of what a physical model, statistical theorem, or real-world analogy assumes—and the exact point where that simplification breaks down.

> **[Code Anchor]** Exact `file:line` pointers into `src/pmu_fsa/`, `scripts/`, `configs/`, and `tests/` so you can verify every equation directly in Python.

> **[Quick Self-Check]** One concise diagnostic question at the end of every major concept to test genuine understanding rather than rote memorization.

### Choose Your Reading Track

| Reader Profile | Recommended Path | Goal |
|---|---|---|
| **Complete Beginner** (new to EE, Python, or ML) | Read Chapters 1 $\to$ 2 $\to$ 5.1–5.2 $\to$ 3 $\to$ 4 $\to$ 6 $\to$ 9 | Build full intuition and practical fluency from zero prerequisites |
| **Power Systems / EE Student** (knows grids, new to ML/code) | Skim Ch. 2.1–2.3; focus on Ch. 1.5, 2.7–2.9, 3.7–3.12, 4, 5, 6 | Master causal features, Ridge vs. trees, calibration, and conformal UQ |
| **ML / CS Student** (knows Python/ML, new to power grids) | Focus on Ch. 1, 2.1–2.6, 3.1–3.6, 6.3 (reserve crossover), 8 | Understand why physics dictates linear vs. nonlinear model selection |
| **Viva / Reviewer / New Contributor** | Read Ch. 1.5, 3, 5.3–5.5, 6, 7, 8, 9.4 + Appendices B–D | Audit every claim, run all 314 tests, and extend the codebase safely |

# Chapter 1 — Purpose & End-to-End Story

Before touching a single line of Python or a single matrix equation, let us understand the human and engineering story behind this entire project in plain English.

## 1.1 What Happens When a Power Plant Trips? Frequency, Nadir, and Blackouts

**1. What it is.** An alternating-current (AC) electrical grid—such as India's national grid—is the world's largest synchronized machine. Hundreds of massive steel turbines in coal, hydro, gas, and nuclear power stations spin together in lockstep at exactly **$50.000\text{ Hz}$** ($50$ electrical cycles per second). Every light bulb, air conditioner, factory motor, and laptop charger pulls electrical power out of that grid, while power plants push mechanical power in. **Grid frequency ($f$)** is the live speedometer of that balance:

- When total generation equals total electricity demand, frequency stays rock-steady at $50.000\text{ Hz}$.
- If a large power plant suddenly disconnects from the grid (a **generation-loss disturbance** or **contingency**), demand instantaneously exceeds supply.
- Because the remaining spinning generators cannot magically create extra steam or water in a millisecond, the missing energy is pulled straight out of their own **rotational kinetic energy**. Every spinning rotor across the country immediately begins slowing down, and grid frequency drops.

**2. Why it matters.** Imagine ten cyclists riding a giant tandem bicycle uphill at exactly $50\text{ km/h}$. Suddenly, the strongest rider jumps off. The remaining nine riders are now carrying the full weight of the bicycle, so the speed immediately starts dropping. Until the remaining nine riders notice the slowdown and pedal harder (**governor action**), the bicycle keeps slowing down. The **lowest speed** it reaches before the extra pedaling stops the drop and pushes the speed back up is called the **frequency nadir ($f_{\text{nadir}}$)**.

If frequency falls too low during those first few seconds, automated emergency switches called **Under-Frequency Load Shedding (UFLS)** relays intentionally disconnect entire neighborhoods and industrial feeders to save the rest of the grid from a cascading total blackout. Worse still, as countries replace heavy spinning thermal/hydro generators with solar panels and wind turbines connected through power-electronic inverters (**converter-interfaced renewable energy sources, RES**), the grid loses heavy steel rotors (**rotational inertia**). Like swapping a heavy steel tandem bike for a feather-light carbon frame, the exact same generator outage now makes speed plummet much faster and reach a much deeper nadir in far fewer seconds.

**3. How it works in our study.** When a generator trips at time $t_0 = 1.0\text{ s}$, frequency decays along an inertial slope, curves upward as turbine speed governors open steam/water valves, hits its minimum $f_{\text{nadir}}$ at time $t_{\text{nadir}}$, and then recovers toward a new steady-state settling frequency. Across our **750-scenario 50.0 Hz IEEE 39-bus benchmark**, post-trip nadirs arrive just **1.94–3.07 seconds** after the outage ($t_{\text{nadir}} \in [2.94, 4.07]\text{ s}$, median post-trip **2.29 s**), spanning nadirs from **48.1983 Hz** (severe emergency) up to **49.9201 Hz** (benign).

> **[Code Anchor]** The benchmark frequency ($50.0\text{ Hz}$), disturbance inception ($t_0 = 1.0\text{ s}$), simulation horizon ($10.0\text{ s}$), and security floor ($49.50\text{ Hz}$) are declared in `configs/default_50hz.yaml:11-17` and `src/pmu_fsa/simulation/ieee39_data.py:6-18`.

> **[Assumptions & Where the Analogy Stops]** The tandem-bicycle analogy accurately explains *global energy balance* (average grid speed = Center-of-Inertia frequency $f_{\text{COI}}$). It stops being accurate in two crucial ways: (1) on a real AC grid, generators are connected through flexible electrical transmission lines rather than a rigid metal chain, so different regions oscillate slightly against one another (**inter-area electromechanical swings**); and (2) electrical power flow depends on bus voltages and complex impedances, not just mechanical speed. Chapter 3 models both effects explicitly via AC power flow and Kron-reduced multi-machine dynamics.

> **[Quick Self-Check]** If two grids experience the exact same $650\text{ MW}$ generator outage, why does the grid with $50\%$ solar/wind penetration experience a faster initial frequency drop than the grid with $10\%$ solar/wind penetration? *(Answer: Displacing synchronous generators reduces aggregate rotational inertia $H_{\text{tot}}$, leaving less stored kinetic energy to cushion the sudden power deficit—so initial ROCOF steepens roughly inversely with $H_{\text{tot}}$.)*

---

## 1.2 Regulatory Grounding: CERC Indian Electricity Grid Code (IEGC) 2023

**1. What it is.** Why did our project choose **$f_{\text{secure}} = 49.50\text{ Hz}$** as the dividing line between a **Secure** ($y_{\text{sec}} = 1$) and **Insecure** ($y_{\text{sec}} = 0$) contingency? This number is not arbitrary—it comes directly from the gazetted Indian regulatory code, the **Central Electricity Regulatory Commission (CERC) Indian Electricity Grid Code Regulations, 2023** (`L-1/265/2022/CERC`, notified `2023-05-29`, `Part III Section 4, No. 488 (2023-07-11)`, effective `2023-10-01`, reference `[6]`).

| IEGC 2023 Provision | Exact Verified Regulatory Requirement | Role in `pmu_fsa` |
|---|---|---|
| **Reg. 30(1)–(2)** | *"The National Reference Frequency shall be 50.000 Hz and the allowable band of frequency shall be 49.900-50.050 Hz."* | Sets nominal benchmark frequency `f_nominal = 50.0 Hz` |
| **Reg. 29(12), Table 2** | **Table 2 (Default UFR Settings): Stage-1 = 49.40 Hz, Stage-2 = 49.20 Hz, Stage-3 = 49.00 Hz, Stage-4 = 48.80 Hz.** | Establishes the emergency load-shedding cliff at **`49.40 Hz`** |
| **Reg. 29(12), Note 2** | *"Pumped storage hydro plants operating in pumping mode or ESS operating in charging mode shall be automatically disconnected before the first stage of UFR."* | Motivates pre-UFLS corrective action (disconnecting storage charging / pumping loads before `49.40 Hz`) |
| **Reg. 30(9) & 30(10)(f)** | Mandates NLDC minimum inertia to keep reference-contingency nadir above UFLS and incorporates **Annexure-2** | Connects inertia loss under high RES directly to statutory compliance |
| **Annexure-2, Clause 6(b)** | *"the nadir frequency should be at least 0.1 Hz above the first stage of under frequency load shedding scheme. This implies that the nadir frequency shall be above or 49.5 Hz (considering first stage of under frequency loading shedding setting as 49.4 Hz) for the reference contingency event"* | **Direct gazetted basis for `security_threshold_hz = 49.50 Hz`** ($0.10\text{ Hz}$ safety buffer above Stage-1 UFLS `49.40 Hz`) |

**2. Why it matters.** Every classification probability, calibration curve, Brier score, false-negative safety bound, and missed-emergency count in our entire repository anchors to this exact **$49.50\text{ Hz}$** legal operating boundary. Crossing below $49.50\text{ Hz}$ means the grid has exhausted its statutory $0.10\text{ Hz}$ margin above mandatory Stage-1 load shedding (`49.40 Hz`).

> **[Code Anchor]** The CERC IEGC 2023 regulatory mapping is recorded in `configs/default_50hz.yaml:5-9`, `src/pmu_fsa/simulation/ieee39_data.py:9-13`, `data/manifest.json:26`, and `docs/references_verified.json:27-44` (verified via direct full-text inspection of `180-Regulations.pdf`, `180-GAZ.pdf`, and the 2024 First Amendment `193.pdf`).

> **[Assumptions & Where the Analogy Stops]** CERC IEGC 2023 governs India's multi-regional 50 Hz transmission grid, whereas our electrical topology is the standard **IEEE 39-bus New England test system** parameterized at 50.0 Hz with a regional thermal plant at Bus 39 ($H_{39} = 42.0\text{ s}$). Pairing IEEE 39-bus topology with IEGC 2023 thresholds is a standard research benchmark design—it does *not* imply our simulator models the physical topology of India's actual grid.

---

## 1.3 Why Early Prediction Matters: SCADA vs. 50-fps PMUs & the `1.0 s` Causal Window

**1. What it is.** Traditional grid control centers rely on **SCADA** (Supervisory Control and Data Acquisition), which polls substations every **$2\text{–}4\text{ seconds}$**. Look back at the numbers from Section 1.1: across our 750 contingencies, the frequency nadir arrives just **1.94–3.07 seconds** after the generator trips! By the time a 4-second SCADA scan refreshes the operator's screen, the nadir has *already happened* and UFLS relays have already tripped feeders.

Modern **Phasor Measurement Units (PMUs)** governed by IEEE Std C37.118.1-2011 `[4]`, IEC/IEEE 60255-118-1-2018 `[32]`, and IEEE Std C37.118.2-2024 `[5]` solve this blind spot. Synchronized via GPS satellite clocks to microsecond precision, PMUs stream bus voltage magnitudes, phase angles, and local frequencies at **50 frames per second** (**one measurement frame every $20\text{ ms}$**).

**2. How our causal screening window works.** Immediately after disturbance detection at $t_0 = 1.00\text{ s}$, our pipeline collects *only* the first **$T_{\text{obs}} = 1.0\text{ s}$** of live PMU frames ($51$ frames covering $W = [1.00, 2.00]\text{ s}$). Crucially, it enforces a **strict pre-nadir causality rule**:

$$t_0 + T_{\text{obs}} < t_{\text{nadir}}^{(s)} - 10^{-6}\text{ s} \quad \Longrightarrow \quad t_{\text{lead}}^{(s)} = t_{\text{nadir}}^{(s)} - (t_0 + T_{\text{obs}}) > 0.$$

In plain English: the screening algorithm is mathematically forbidden from ever peeking at the nadir itself—or even one microsecond past the decision time $t_0 + T_{\text{obs}}$. At $T_{\text{obs}} = 1.0\text{ s}$, **all 750/750 (100.0%)** contingencies satisfy strict pre-nadir causality, leaving a mean warning lead time of **1.29 s** (minimum **0.94 s**, maximum **2.07 s**) *before* the nadir arrives!

![IEEE 39-bus topology and five-stage causal screening pipeline](../../results/figures/fig01_system_and_architecture.png)
*Figure 1.1 (Repository `fig01_system_and_architecture.png`): (a) The 50.0 Hz IEEE 39-bus, 10-machine, 46-branch multi-area benchmark ($H_{\text{tot}} = 324.7\text{ s}$) partitioned into 3 coherent areas with inter-area tie-lines and the sparse 13-bus PMU subset. (b) Our five-stage strictly causal PMU-to-decision screening pipeline.*

> **[Code Anchor]** Strict causal window slicing lives in `src/pmu_fsa/features/window_slicer.py:185-330` (`extract_causal_window`), and automated dataset-wide Check 14 causality enforcement lives in `src/pmu_fsa/simulation/dataset_validator.py:633-700`.

---

## 1.4 Inputs, Outputs, Honest Scope & Our Central Scientific Finding

Every run of our online screening engine maps **purely observable PMU waveforms** over $W = [t_0, t_0 + T_{\text{obs}}]$ into **four actionable outputs**:

1. **Continuous Frequency Nadir Point Prediction** ($\hat{f}_{\text{nadir}}$ in Hz): tells operators *how severe* the drop will be ($49.48\text{ Hz}$ vs. $48.20\text{ Hz}$), not just a crude pass/fail flag.
2. **Distribution-Free 95% Prediction Interval** ($[L_{0.95}, U_{0.95}]$ in Hz): tells operators the mathematically calibrated uncertainty band around $\hat{f}_{\text{nadir}}$, automatically widening when an event looks unfamiliar (**Locally-Weighted Split Conformal Prediction**, `[29]`).
3. **Calibrated Probability of Security** ($\hat{P}(f_{\text{nadir}} \ge 49.50\text{ Hz} \mid \mathbf{x})$): maps continuous predicted nadir into an honest probability between $0$ and $1$ via 5-fold out-of-fold **Platt scaling** (`[20]`).
4. **Safety-Locked Binary Decision** ($\hat{y}_{\text{sec}} = \mathbb{I}(\hat{P} \ge \tau)$): flags an **Insecure** alarm whenever $\hat{P} < \tau_{\text{locked}} = 0.66$, where $\tau_{\text{locked}}$ was locked *exclusively* on out-of-fold validation data (`N_OOF = 218`, zero test-set peeking!).

> **[Verified Project Result]** **Our Central Scientific Finding — A Physically Grounded Negative Result for Complex Nonlinear Models Under Adequate Reserves:** Before running experiments, many students assume a deep neural network or gradient-boosted tree ensemble must beat a simple linear model. Our benchmark proves the exact opposite—*and discovers the physical reason why*:
> - Under our primary **$20\%$ nameplate-capped spinning-reserve margin** (`272/750` scenarios hit a cap, `0` non-arresting), physics-informed **Ridge Linear Regression** beats GBDT, HistGradientBoosting, and Random Forest on **every single nested grouped cross-validation and out-of-distribution (OOD) axis**: **4.3 mHz LOGO**, **4.4 mHz LOLO**, **3.3 mHz LORO**, and **5.6 mHz OOD-All** (vs. GBDT `11.6` / `22.4` / `8.5` / `17.2 mHz`).
> - A properly target-scaled **MLP** (`MLPNadirRegressor` via `TransformedTargetRegressor`) also generalizes strongly (**6.8 mHz LOGO**, **11.9 mHz LOLO**, **3.3 mHz LORO**, beating all tree ensembles!), yet trails Ridge in worst-fold transfer (`15.7 mHz` vs. `14.4 mHz`) and carries non-convex cross-OS L-BFGS sensitivity whereas Ridge is convex and deterministic.
> - **Why?** Sweeping spinning reserve from nameplate-only down to **$10\%$** (below the largest single generator's `16.1%` share) reveals the physical mechanism: at $10\%$ reserve, **564/750** contingencies slam into governor valve ceilings and **95** fail to arrest within $10\text{ s}$, shattering linear physics and causing nonlinear trees (**RF `36.4 mHz`**, **HGB `37.9 mHz`**, **GBDT `43.2 mHz`**) to decisively overtake Ridge (**`108.6 mHz`**) on ID test!

---

## 1.5 Live End-to-End Trace of One Concrete Verified Scenario

Nothing makes a complex software-and-physics pipeline click faster than watching **one single real event** travel through every file from start to finish. Let us trace held-out ID test scenario **`scen_gen35_loss650_ren20_ld100_000`** live from `configs/default_50hz.yaml` through every stage to its final alarm!

![Causal timeline for traced scenario](diagrams/causal_window_timeline.svg)
*Figure 1.2: Step-by-step causal timeline for held-out ID test scenario `scen_gen35_loss650_ren20_ld100_000` (live values extracted from `data/processed/features.csv`, `data/raw/`, `models/linear.joblib`, and `models/calibrated_ridge_platt.joblib`).*

### Step 1 — Configuration & Scenario Definition (`configs/default_50hz.yaml` $\to$ `scenario_generator.py`)

Look at the filename token **`scen_gen35_loss650_ren20_ld100_000`**—it encodes the exact physical contingency:
- **`gen35`**: Generator Unit 6 at **Bus 35** (Nuclear plant, nameplate $S = 800\text{ MVA}$, base dispatch $P_{m0} = 650.0\text{ MW}$, base inertia $H_{35} = 34.8\text{ s}$ on $100\text{ MVA}$ base; `ieee39_data.py:106-110`).
- **`loss650`**: Outage fraction $\eta = 1.00$ ($100\%$ complete unit trip), disconnecting **650.0 MW** of active power at $t_0 = 1.00\text{ s}$.
- **`ren20`**: Target load-referenced renewable penetration $p_{\text{ren}} = 20\%$ (realized generation-referenced share **19.86%**). Uniformly derating the 9 non-slack generators cuts total pre-fault synchronous inertia from $H_{\text{base}} = 324.7\text{ s}$ down to **$H_{\text{eff,pre}} = 260.27\text{ s}$**. Once Bus 35 disconnects completely at $t_0 = 1.00\text{ s}$, post-fault inertia drops further to **$H_{\text{eff,post}} = 233.08\text{ s}$**.
- **`ld100`**: Nominal load scale $\lambda = 1.00\times$ ($6,150.1\text{ MW}$ total demand).
- **Partition (`assign_scenario_partition`)**: Deterministic MD5 hashing places this contingency in held-out ID **`test`** (`ood_type = "id"`), meaning **zero** model weights, scalers, hyperparameters, Platt parameters, conformal quantiles, or decision thresholds ever saw this scenario during training!

### Step 2 — Physics Simulation & Ground-Truth Label (`dynamic_engine.py` $\to$ `data/raw_sim/`)

1. `solve_power_flow()` converges the 39-bus AC power flow to $< 10^{-11}\text{ pu}$ mismatch at $50.000\text{ Hz}$.
2. At $t_0 = 1.00\text{ s}$, `_build_post_disturbance_kron()` removes Bus 35's Norton admittance, runs 6 fixed-point $t_0^+$ constant-$P$ active-load conductance updates (`|V|^2 >= 0.65`), and locks $\mathbf{Y}_{\text{red,post}}$.
3. Dormand–Prince `RK45` integrates the remaining $27$ active states ($9$ online units $\times 3$ states) over $[1.0, 10.0]\text{ s}$ with `dense_output=True`, and bounded Brent minimization refines the exact continuous COI minimum:
   - **Ground-truth COI nadir**: **$f_{\text{nadir}} = 49.112947\text{ Hz}$** (below `49.50 Hz` $\implies$ **`is_secure = 0` [INSECURE]**; in fact, below Stage-2 UFLS `49.20 Hz`!).
   - **Exact nadir arrival time**: **$t_{\text{nadir}} = 3.1888\text{ s}$** ($2.1888\text{ s}$ after the trip).
   - **Actionable warning lead time at $T_{\text{obs}} = 1.0\text{ s}$**: **$t_{\text{lead}} = 3.1888 - 2.0000 = 1.1888\text{ s}$** ahead of nadir (`is_prior_to_nadir = True`).

### Step 3 — PMU Emulation & Strict Channel Isolation (`pmu_recorder.py` $\to$ `data/raw/`)

`PMURecorder` samples the 39 bus voltages and bus frequencies at $50\text{ fps}$ ($501$ timestamps from $0.00$ to $10.00\text{ s}$) and saves *only* observable bus channels to `data/raw/scen_gen35_loss650_ren20_ld100_000.npz` (locking all internal generator rotor arrays safely behind the channel wall in `data/raw_sim/`). From the 39 bus frequencies alone (zero knowledge of generator inertias!), `estimate_pmu_system_frequency()` computes bus-count area-weighted $f_{\text{sys,pmu}}(t)$:
- At $t_0 = 1.00\text{ s}$ (frame 50): $f_{\text{sys,pmu}} = 50.000000\text{ Hz}$.
- At $t_{\text{end}} = 2.00\text{ s}$ (frame 100): $f_{\text{sys,pmu}} = 49.396730\text{ Hz}$ (already down by `-0.603270 Hz`!).
- Across the $[1.0, 2.0]\text{ s}$ causal window, the PMU-reconstructed curve tracks true $f_{\text{COI}}(t)$ to within **7.21 mHz** RMSE (and reaches its own discrete minimum $49.11576\text{ Hz}$ at $t = 3.50\text{ s}$).

### Step 4 — Causal 14-Feature Extraction & Exact Ridge Linear Arithmetic (`extractor.py` $\to$ `models/linear.joblib`)

`extract_causal_window()` slices frames `50..100` ($51$ samples strictly on $[1.00, 2.00]\text{ s}$), and `FeatureExtractor` computes the 14 canonical features (`data/processed/features.csv`). Because our primary regressor is a transparent **standardized Ridge linear model** (`LinearNadirRegressor(alpha=0.0001)`, trained on `train + val`, $N = 218$), we can inspect **every single multiplication and addition** that produces its prediction:

$$\hat{f}_{\text{nadir}} = b + \sum_{j=1}^{14} w_j \cdot \underbrace{\frac{x_j - \mu_j}{s_j}}_{z_j}, \qquad b = 49.453996\text{ Hz}.$$

> **[Verified Project Result]** **Exact Live Linear Decomposition for `scen_gen35_loss650_ren20_ld100_000`** (pulled directly from `data/processed/features.csv` and `models/linear.joblib`):

| # | Feature Name | Raw Value <i>x</i><sub><i>j</i></sub> | Train+Val Mean &mu;<sub><i>j</i></sub> | Std <i>s</i><sub><i>j</i></sub> | Standardized <i>z</i><sub><i>j</i></sub> | Learned Weight <i>w</i><sub><i>j</i></sub> | Contribution <i>w</i><sub><i>j</i></sub><i>z</i><sub><i>j</i></sub> (Hz) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `rocof_init` | `-0.771945` | `-0.470488` | `0.221396` | `-1.3616` | `-0.38885` | `+0.52946` |
| 2 | `rocof_peak_neg` | `-0.782048` | `-0.477611` | `0.224645` | `-1.3552` | `+0.43296` | `-0.58674` |
| 3 | `rocof_end` | `-0.548928` | `-0.321297` | `0.159472` | `-1.4274` | `+0.00800` | `-0.01142` |
| 4 | `rocof_mean` | `-0.579760` | `-0.349676` | `0.159217` | `-1.4451` | `+0.15491` | `-0.22386` |
| 5 | `freq_drop_end` | `-0.603270` | `-0.361260` | `0.166503` | `-1.4535` | `+0.19617` | `-0.28513` |
| 6 | `freq_drop_max` | `-0.603270` | `-0.361260` | `0.166503` | `-1.4535` | `+0.19617` | `-0.28513` |
| 7 | `freq_dev_integral` | `-0.311507` | `-0.189673` | `0.086983` | `-1.4007` | `-0.33446` | `+0.46847` |
| 8 | `bus_drop_worst` | `-0.687939` | `-0.394711` | `0.177993` | `-1.6474` | `-0.02889` | `+0.04759` |
| 9 | `area_freq_spread_max` | `+0.015161` | `+0.016435` | `0.008439` | `-0.1509` | `-0.00358` | `+0.00054` |
| 10 | `bus_freq_std_mean` | `+0.016010` | `+0.010878` | `0.004947` | `+1.0374` | `-0.00814` | `-0.00844` |
| 11 | `angle_divergence_max` | `+13.326400` | `+7.983530` | `3.826326` | `+1.3963` | `+0.00522` | `+0.00729` |
| 12 | `tie_line_angle_excursion` | `+0.887233` | `+0.754564` | `0.452740` | `+0.2930` | `-0.00010` | `-0.00003` |
| 13 | `freq_curvature_init` | `+0.532539` | `+0.365713` | `0.270971` | `+0.6157` | `+0.01936` | `+0.01192` |
| 14 | `freq_curvature_mean` | `+0.134503` | `+0.119865` | `0.061137` | `+0.2394` | `-0.02701` | `-0.00647` |
| — | **Intercept $b$** | — | — | — | — | — | **`+49.45400`** |
| — | **Total Ridge Prediction $\hat{f}_{\text{nadir}}$** | — | — | — | — | — | **`49.112044 Hz`** |

Look at that astonishing accuracy:
- **Ridge Linear (`models/linear.joblib`)**: predicts **`49.112044 Hz`** vs. true **`49.112947 Hz`** $\implies$ error of just **`-0.90 mHz`** (less than **one thousandth of a Hertz**, $1.1888\text{ s}$ *before* the nadir even happens!).
- For comparison on this exact same scenario: **MLP** predicts `49.113553 Hz` (`+0.61 mHz`), **Poly Swing Surrogate** predicts `49.107610 Hz` (`-5.34 mHz`), **GBDT** predicts `49.086328 Hz` (`-26.62 mHz`), and **Zero-Fit Physics SFR** predicts `48.930295 Hz` (`-182.65 mHz`, systematically pessimistic because single-machine aggregation omits multi-area load relief).

### Step 5 — Conformal Uncertainty Interval, Platt Calibration & Locked Safety Alarm (`models/calibrated_ridge_platt.joblib`)

1. **Distribution-Free 95% Prediction Interval**:
   - The conformal proper-training base model (`split_base_model_`, trained strictly on `train` $N=148$) predicts `49.110657 Hz`.
   - **Unweighted Split Conformal** ($\hat{q}_{0.95} = 0.012420\text{ Hz}$ from disjoint `val` $N_{\text{cal}} = 70$) emits **`[49.0982, 49.1231] Hz`** (width `0.0248 Hz`, covers truth: **`True`**).
   - **Locally-Weighted Split Conformal** ($\gamma = 2.0$, normalized by `train_dist_median_ = 0.9492`) notices this scenario lies in a well-populated region of feature space and tightens the 95% interval to **`[49.1015, 49.1198] Hz`** (width **`0.0182 Hz`**, still cleanly containing true `49.1129 Hz`: **`True`**!). Notice the *entire* upper bound (`49.1198 Hz`) lies almost $0.38\text{ Hz}$ below $49.50\text{ Hz}$!
2. **Platt Calibrated Security Probability**:
   - Passing Ridge's nadir score $s = 49.112044\text{ Hz}$ through the 5-fold OOF Platt sigmoid ($A = 74.5693$, $B = -3690.9075$, $50\%$ decision midpoint $-B/A = 49.4963\text{ Hz}$):
     $$z = A\,s + B = 74.5693(49.112044) + (-3690.9075) = -28.6554,$$
     $$\hat{P}(y_{\text{sec}} = 1 \mid s) = \frac{1}{1 + e^{-z}} = 3.590e-13.$$
3. **Final Security Decision Against OOF-Locked Threshold $\tau = 0.66$**:
   - Since $3.590e-13 < 0.66$, the engine triggers an immediate **INSECURE EMERGENCY ALARM** in **2.04 ms** median desktop time (**4.24 ms** including LW-Split Conformal)—delivering **1.1888 seconds** of early warning before the true nadir hits!

> **[Quick Self-Check]** In Step 4 above, `freq_drop_end` ($z_5$) and `freq_drop_max` ($z_6$) have large opposite-signed standardized weights in the Ridge decomposition, yet their sum produces an error under $1\text{ mHz}$. Why can individual weights of highly correlated features take large positive and negative values in Ridge regression with $\alpha = 0.0001$—and what happens when PMU noise is injected without retraining? *(Hint: When two features are nearly collinear, small $\alpha$ lets Ridge take large opposite weights that cancel on clean data; independent noise breaks that cancellation—which is why Chapter 6's Matched-Noise Ridge study increases $\alpha$ under noise and slashes error by $>50\times$!)*

# Chapter 2 — Foundations From Scratch

This chapter assumes **zero prior background** in electrical engineering, power systems, calculus, linear algebra, probability, machine learning, or Python programming. Every single prerequisite is taught strictly because it appears directly in `pmu_fsa`, and every concept ends with an exact repository pointer, honest limits, and a self-check.

---

## 2.1 Electricity, Active vs. Reactive Power, Energy, and 50 Hz Frequency

**1. What it is.** Think of water flowing through a pressurized pipe:
- **Voltage ($V$, Volts or kilovolts kV)** is the electrical *pressure* pushing electrons.
- **Current ($I$, Amperes A)** is the *flow rate* of electrons.
- **Power ($P$, Watts W or Megawatts MW = $10^6\text{ W}$)** is the *rate* at which work is done ($P = V \cdot I$ in DC circuits).
- **Energy ($E$, Joules J or Megawatt-seconds $\text{MW}\cdot\text{s}$)** is *power accumulated over time* ($E = P \times \text{time}$). A $100\text{ MW}$ generator running for $10\text{ s}$ delivers $1,000\text{ MJ}$ of energy.

In **alternating current (AC)** grids, voltage and current oscillate smoothly back and forth as sine waves **$50$ times every second** ($f_0 = 50.0\text{ Hz}$ in India and Europe; $60\text{ Hz}$ in North America). Because voltage and current waves can be slightly shifted in time (a **phase angle $\theta$**), AC power splits into two distinct components:
- **Active Power ($P$, measured in MW)**: Does real physical work (turning motors, lighting rooms, heating stoves). **Active power balance directly controls grid frequency ($f$).**
- **Reactive Power ($Q$, measured in MVAR)**: Sloshes back and forth to sustain magnetic fields inside transformers, transmission lines, and motors. **Reactive power balance primarily controls bus voltage magnitudes ($|V|$).**
- **Apparent Power ($S$, measured in MVA)**: The geometric combination $S = \sqrt{P^2 + Q^2}$ that sets the thermal current limit of a generator's copper windings.

**2. Why it matters.** When a generator trips, we lose **active power ($\Delta P$ MW)**, immediately dragging frequency down, *and* we lose its **reactive support ($Q$)**, causing nearby bus voltages $|V|$ to sag. Moreover, a generator with nameplate apparent rating $S$ carrying reactive output $Q_0$ only has active-power ceiling $\sqrt{S^2 - Q_0^2}$ (a distinction we test explicitly in Chapter 3.4 and Chapter 6.3!).

> **[Illustrative Worked Example]** Suppose a generator has nameplate rating $S = 800\text{ MVA}$ and currently supplies $Q_0 = 200\text{ MVAR}$ of reactive power. What is its true maximum active power capability?
> $$P_{\text{cap}} = \sqrt{S^2 - Q_0^2} = \sqrt{800^2 - 200^2} = \sqrt{640{,}000 - 40{,}000} = \sqrt{600{,}000} \approx 774.6\text{ MW}.$$
> Treating $S = 800\text{ MVA}$ directly as an $800\text{ MW}$ ceiling (unity power factor assumption) overestimates active headroom by $25.4\text{ MW}$ on that unit.

> **[Code Anchor]** Nominal frequency (`NOMINAL_FREQ = 50.0`), synchronous angular velocity (`OMEGA_0 = 2 * pi * 50.0 = 314.159 rad/s`), bus loads `(P_mw, Q_mvar)`, and generator nameplate ratings `S_mva` are defined in `src/pmu_fsa/simulation/ieee39_data.py:6-158`.

> **[Assumptions & Where the Analogy Stops]** The water-pipe analogy explains steady pressure ($V$) and flow ($I$), but fails to represent AC phase angles ($\theta$) or reactive power ($Q$), which require complex numbers (phasors $V\angle\theta = V e^{j\theta}$) introduced in Section 2.6.

> **[Quick Self-Check]** Why does losing a $650\text{ MW}$ generator cause grid frequency to drop immediately, whereas switching on a capacitor bank mostly raises local voltage? *(Answer: Active power $P$ directly governs turbine-generator rotational energy balance and thus frequency $f$; capacitors supply reactive power $Q$, which primarily supports bus voltage $|V|$.)*

---

## 2.2 Synchronous Generators, Loads, and the Per-Unit (`pu`) System

**1. What it is.** Real power networks contain transformers stepping voltage from $20\text{ kV}$ at generators up to $345\text{ kV}$ on transmission lines and down to $138\text{ kV}$ at substations. Tracking Volts, Amperes, and Ohms across every voltage level creates messy transformer turn-ratio factors everywhere. Power engineers solve this with the **per-unit (`pu`) system**: pick one shared system power base (**$S_{\text{base}} = 100.0\text{ MVA}$** in `pmu_fsa`) and divide every power by $S_{\text{base}}$ (and every voltage by its bus nominal kV):

$$P_{\text{pu}} = \frac{P_{\text{MW}}}{S_{\text{base}}}, \qquad Q_{\text{pu}} = \frac{Q_{\text{MVAR}}}{S_{\text{base}}}, \qquad |V|_{\text{pu}} = \frac{|V|_{\text{kV}}}{V_{\text{base,kV}}}.$$

**2. Why it matters.** In per-unit, a healthy bus voltage is always close to **$1.00\text{ pu}$** whether the line is $138\text{ kV}$ or $345\text{ kV}$, and Bus 35's $650.0\text{ MW}$ nuclear generator is simply **$6.50\text{ pu}$** on our $100\text{ MVA}$ base!

> **[Illustrative Worked Example]** On a $S_{\text{base}} = 100\text{ MVA}$ base:
> - A $650\text{ MW}$ generator has $P_{\text{pu}} = 650 / 100 = 6.50\text{ pu}$.
> - Its $5\%$ speed droop ($R = 0.05$) on its own $800\text{ MVA}$ machine base converts to system-base droop via `compute_system_droop_pu()` (`ieee39_data.py:42-50`):
> $$R_{\text{sys,pu}} = R \cdot \frac{S_{\text{base}}}{S_{\text{mva}}} = 0.05 \times \frac{100}{800} = 0.00625\text{ pu}.$$
> Why smaller on system base? Because an $800\text{ MVA}$ plant responds $8\times$ more powerfully in system MW per Hz of drop than a $100\text{ MVA}$ plant!

> **[Code Anchor]** `BASE_MVA = 100.0` and `compute_system_droop_pu()` appear at `src/pmu_fsa/simulation/ieee39_data.py:6,42-50`.

> **[Quick Self-Check]** Two generators both have $5\%$ machine droop ($R = 0.05$). Generator A is rated $350\text{ MVA}$ and Generator B is rated $1,200\text{ MVA}$. Which one contributes more extra MW when frequency drops by $0.25\text{ Hz}$? *(Answer: Generator B—a $0.25\text{ Hz}$ drop is $0.5\%$ of $50\text{ Hz}$, which requests $(0.5\% / 5\%) = 10\%$ of each machine's nameplate: $120\text{ MW}$ from B vs. only $35\text{ MW}$ from A!)*

---

## 2.3 Rotational Inertia ($H$), Damping ($D$), Governors, Droop ($R$), and Spinning Reserves

![Spinning flywheel analogy and closed-loop swing-governor dynamics](diagrams/power_balance_bicycle.svg)
*Figure 2.1: Intuitive flywheel / tandem-bicycle analogy mapped directly to our project's coupled swing equation and post-lag non-windup governor dynamics.*

Let us unpack the five physical actors shown in Figure 2.1:

1. **Rotational Inertia Constant ($H$, seconds):** The number of seconds a generator's stored rotor kinetic energy at $50\text{ Hz}$ could supply $S_{\text{base}} = 100\text{ MVA}$ all by itself before stopping. Higher $H$ means a heavier flywheel that resists sudden frequency change. Across our 10 units, base total inertia is **$H_{\text{tot}} = 324.7\text{ s}$** (`ieee39_data.py:265-267`).
2. **Damping Coefficient ($D$, pu power per pu speed deviation):** Natural electrical/mechanical friction and frequency-sensitive motor loads that reduce electrical demand slightly as speed drops ($D_i = 2.0\text{ pu}$ per unit in `ieee39_data.py`).
3. **Speed Governor & Time Constant ($T_g$, seconds):** The automatic throttle that senses frequency drop $\Delta\omega_i < 0$ and opens steam/water valves to boost mechanical power $P_{m,i}$. Opening heavy industrial valves is not instantaneous—it lags with first-order time constant **$T_g = 4.20\text{ s}$**.
4. **Proportional Droop ($R = 5\%$):** Sets how aggressively the governor reacts: a $5\%$ ($2.5\text{ Hz}$) drop commands a $100\%$ change in rated output. In steady state without hitting limits, $\Delta P_{m,i} = -\Delta\omega_i / R_{\text{sys},i}$.
5. **Spinning Reserve Ceiling ($P_{\max,i}$):** A real turbine cannot produce infinite power! In our benchmark, each unit's mechanical power ceiling is capped at **$P_{\max,i} = \min((1 + m)|P_{m0,i}|,\ S_i)$**, where $m = 0.20$ ($20\%$ dispatch-relative headroom) never exceeds nameplate rating $S_i$. Once $P_{m,i}$ hits $P_{\max,i}$, the valve is **saturated** (wide open)—no extra megawatts can come from that unit even if frequency keeps plunging!

> **[Illustrative Worked Example]** Suppose a grid with total inertia $H_{\text{tot}} = 250\text{ s}$ on $100\text{ MVA}$ base ($f_0 = 50\text{ Hz}$) suddenly loses $\Delta P = 500\text{ MW} = 5.0\text{ pu}$. Before governors move ($t = t_0^+$), what is the initial Rate of Change of Frequency (ROCOF)?
> $$\left.\frac{df}{dt}\right|_{t_0^+} = -\frac{f_0 \cdot \Delta P_{\text{pu}}}{2 H_{\text{tot}}} = -\frac{50 \times 5.0}{2 \times 250} = -\frac{250}{500} = -0.50\text{ Hz/s}.$$
> Now cut inertia in half ($H_{\text{tot}} = 125\text{ s}$ due to renewable displacement): initial ROCOF immediately doubles to **$-1.00\text{ Hz/s}$**!

> **[Code Anchor]** The 3-state machine-governor ODE and post-lag non-windup integrator freeze live in `src/pmu_fsa/simulation/dynamic_engine.py:534-615`.

> **[Assumptions & Where the Analogy Stops]** Our model uses a *single-lag* governor ($T_g = 4.20\text{ s}$, no steam reheat stage, no deadband, no boiler pressure depletion). Real coal/nuclear steam turbines often have fast high-pressure valves ($\sim 0.3\text{ s}$) plus slow reheaters ($\sim 7\text{–}10\text{ s}$, `TGOV1`/`IEEEG1` `[34]`), which stretches nadirs out to $5\text{–}10\text{ s}$ instead of our $1.94\text{–}3.07\text{ s}$. We declare this upfront as Scope Abstraction #1!

> **[Quick Self-Check]** If $H_{\text{tot}}$ drops by $50\%$ under high solar/wind penetration, what happens to (a) initial ROCOF and (b) the time available before frequency crosses $49.50\text{ Hz}$? *(Answer: Initial ROCOF roughly doubles in magnitude, cutting the time to cross $49.50\text{ Hz}$ roughly in half.)*

---

## 2.4 Calculus & Differential Equations: Derivatives, Integrals, ODEs & `RK45`

**1. Derivatives = Instantaneous Slope (ROCOF & Curvature).** If $f(t)$ is grid frequency at time $t$:
- The **first derivative** $\frac{df}{dt}$ (units: $\text{Hz/s}$) is the **Rate of Change of Frequency (ROCOF)**—how fast frequency is falling *right now*. At the nadir, frequency stops falling and starts rising, so $\frac{df}{dt} = 0$!
- The **second derivative** $\frac{d^2 f}{dt^2} = \frac{d(\text{ROCOF})}{dt}$ (units: $\text{Hz/s}^2$) is **frequency curvature**—how rapidly the downward slope is *flattening out* as governors push back. Positive curvature right after a negative ROCOF tells our model the governors are actively arresting the drop!

**2. Integrals = Accumulated Area Under a Curve (`freq_dev_integral`).** The definite integral
$$I(T_{\text{obs}}) = \int_{t_0}^{t_0 + T_{\text{obs}}} \big(f(t) - f_0\big)\,dt \qquad [\text{Hz}\cdot\text{s}]$$
measures the *shaded area* between the actual frequency curve and $50.0\text{ Hz}$ over the observation window. Physically, because speed governors integrate frequency error over time through their lag filter, this cumulative area is the single strongest predictor of final nadir (ranked **#1** in our permutation importance study in Chapter 6.6!). On discrete PMU samples spaced by $\Delta t = 0.02\text{ s}$, Python computes it via the **trapezoidal rule** (`np.trapezoid` / `np.trapz` in `extractor.py`).

**3. Ordinary Differential Equations (ODEs) & Adaptive `RK45`.** An **ODE** is a rule telling you the *rate of change* $\dot{\mathbf{y}} = g(t, \mathbf{y})$ of a system's state vector $\mathbf{y}(t)$ given its current state. In `pmu_fsa`, $\mathbf{y}(t)$ has **$30$ numbers**: $10$ rotor angles $\delta_i$, $10$ speed deviations $\Delta\omega_i$, and $10$ turbine mechanical powers $P_{m,i}$. Because coupled sine functions $\sin(\delta_i - \delta_j)$ and valve saturation switches have no closed-form pen-and-paper formula, SciPy's **`solve_ivp(..., method="RK45")`** (Dormand–Prince 4th/5th-order Runge–Kutta) marches forward in small adaptive time steps: it estimates both a 4th-order and 5th-order step, shrinks step size $\Delta t$ automatically whenever their difference exceeds tolerance (`rtol=1e-6`, `atol=1e-8`), and stores a smooth quartic polynomial (`dense_output=True`) so we can find the *exact* continuous nadir between 20 ms samples!

> **[Illustrative Worked Example]** Suppose frequency falls linearly from $50.00\text{ Hz}$ at $t = 1.0\text{ s}$ to $49.40\text{ Hz}$ at $t = 2.0\text{ s}$ ($\Delta f(1.0) = 0$, $\Delta f(2.0) = -0.60\text{ Hz}$).
> - Derivative (ROCOF): $\frac{df}{dt} = \frac{49.40 - 50.00}{2.0 - 1.0} = -0.60\text{ Hz/s}$.
> - Integral (area of the triangle): $\int_{1.0}^{2.0} (f(t) - 50.0)\,dt = \frac{1}{2} \times (1.0\text{ s}) \times (-0.60\text{ Hz}) = -0.30\text{ Hz}\cdot\text{s}$.
> Compare that with our traced scenario in Chapter 1.5 (`freq_drop_end = -0.603 Hz`, `freq_dev_integral = -0.312 Hz*s`)—the slight difference from $-0.30$ is literally the upward curvature caused by governor action!

> **[Code Anchor]** `solve_ivp(..., method="RK45", rtol=1e-6, atol=1e-8, dense_output=True)` and Brent nadir minimization appear at `src/pmu_fsa/simulation/dynamic_engine.py:878,1029,1059`.

> **[Quick Self-Check]** Why does our simulator split integration into two separate `solve_ivp` calls—$[0, t_0]$ pre-fault and $[t_0, 10.0]$ post-fault—instead of one single call over $[0, 10.0]$? *(Answer: The generator trip at $t_0 = 1.0\text{ s}$ creates an instantaneous discontinuity in the right-hand side $\dot{\mathbf{y}}$; adaptive RK45 assumes smoothness inside a step, so splitting cleanly at $t_0$ prevents step-rejection inaccuracy and guarantees exact $t_0^+$ switching.)*

---

## 2.5 Signals, Sampling (`50 fps`), Noise & 5-Point vs. 26-Point OLS Filtering

**1. What it is.** A continuous physical signal $f(t)$ is converted into a discrete digital array by **sampling** every $\Delta t = 1/\text{fps}$ seconds. At $50\text{ fps}$, $\Delta t = 0.02\text{ s}$ ($20\text{ ms}$); at $25\text{ fps}$, $\Delta t = 0.04\text{ s}$ ($40\text{ ms}$). Every real sensor adds tiny random **measurement noise** $\epsilon_n \sim \mathcal{N}(0, \sigma_f^2)$.

**2. Why naive derivatives explode under noise!** Suppose you estimate ROCOF using a **2-point finite difference** between adjacent frames:
$$\widehat{\text{ROCOF}}_{\text{2pt}} = \frac{f_n - f_{n-1}}{\Delta t}.$$
Because variances of independent noise samples *add* and dividing by $\Delta t = 0.02\text{ s}$ multiplies variance by $1/\Delta t^2 = 2,500$:
$$\operatorname{Var}\big(\widehat{\text{ROCOF}}_{\text{2pt}}\big) = \frac{2\sigma_f^2}{\Delta t^2} = 5{,}000\,\sigma_f^2!$$
At $\sigma_f = 0.030\text{ Hz}$ ($30\text{ mHz}$), 2-point finite-difference noise variance explodes to **$5{,}000 \times 0.0009 = 4.50\text{ (Hz/s)}^2$** (a standard deviation of **$2.12\text{ Hz/s}$**—completely drowning a real $-0.60\text{ Hz/s}$ contingency!).

**3. How Causal OLS Filtering fixes it.** Instead of subtracting 2 noisy points, fit a **straight line by Ordinary Least Squares (OLS)** through the last $M$ causal samples $f_{n-M+1}, \dots, f_n$ (never using future samples!). For a uniform grid of $M$ points spaced by $\Delta t$, the exact OLS slope variance is:
$$\operatorname{Var}\big(\widehat{\text{ROCOF}}_{\text{OLS},M}\big) = \frac{12\,\sigma_f^2}{M(M^2 - 1)\,\Delta t^2}.$$
Plug in **$M = 5$ points** (our instantaneous causal 5-point backward OLS filter in `compute_causal_rocof`, `pmu_recorder.py:78-141`):
$$\widehat{\text{ROCOF}}_n = \frac{2(f_n - f_{n-4}) + (f_{n-1} - f_{n-3})}{10\,\Delta t}, \qquad \operatorname{Var} = \frac{12\,\sigma_f^2}{5(24)\,\Delta t^2} = \frac{0.1\,\sigma_f^2}{\Delta t^2} = \frac{1}{20}\operatorname{Var}_{\text{2pt}}.$$
That is an exact **$20\times$ ($95.00\%$) analytical variance reduction**! And when we fit an OLS line across a longer $0.50\text{ s}$ window (**$M = 26$ points** at $50\text{ fps}$, like our window-mean `rocof_mean` feature family):
$$\operatorname{Var}_{\text{26pt}} = \frac{12\,\sigma_f^2}{26(675)\,\Delta t^2} \approx 0.000684\,\frac{\sigma_f^2}{\Delta t^2} \implies \mathbf{99.97\%\text{ variance reduction!}}$$

> **[Verified Project Result]** Live Monte Carlo verification in `results/summary.json` (`noise.rocof_ols_vs_2pt` at $\sigma_f = 30\text{ mHz}$, $50\text{ fps}$): 2-point FD empirical variance = **`4.6421 (Hz/s)^2`**; 5-point causal OLS = **`0.2327 (Hz/s)^2`** (**`94.99%`** empirical vs. **`95.00%`** analytical); 26-point (`0.50 s`) window OLS = **`0.001616 (Hz/s)^2`** (**`99.97%`** empirical & analytical). Notice how crucial it is never to conflate the 5-point ($95.00\%$) and 26-point ($99.97\%$) numbers!

> **[Illustrative Worked Example]** Given 5 noiseless samples at $50\text{ fps}$ ($\Delta t = 0.02\text{ s}$): $[50.00, 49.99, 49.98, 49.97, 49.96]\text{ Hz}$ (true slope $-0.50\text{ Hz/s}$):
> $$\widehat{\text{ROCOF}}_4 = \frac{2(49.96 - 50.00) + (49.97 - 49.99)}{10 \times 0.02} = \frac{2(-0.04) + (-0.02)}{0.20} = \frac{-0.10}{0.20} = -0.50\text{ Hz/s}.$$

> **[Code Anchor]** `compute_causal_rocof()` at `src/pmu_fsa/simulation/pmu_recorder.py:78-141` and `compare_ols_vs_endpoint_rocof()` at `src/pmu_fsa/evaluation/noise_stress.py:886-945`.

> **[Assumptions & Where the Analogy Stops]** Larger $M$ crushes random noise, but introduces a **causal group delay** of roughly $(M-1)\Delta t / 2$ ($40\text{ ms}$ for 5 points, $250\text{ ms}$ for 26 points) and smooths over fast initial curvature. That is why `pmu_fsa` pairs 5-point ROCOF (`rocof_peak_neg`, `rocof_end`) with 0.10 s OLS (`rocof_init`) and full-window OLS (`rocof_mean`).

---

## 2.6 Vectors, Matrices, Complex Admittance ($\mathbf{Y}_{\text{bus}}$), and Kron Reduction

**1. Vectors & Matrices.** A **vector** $\mathbf{x} \in \mathbb{R}^{14}$ is simply an ordered list of $14$ numbers (for us, one contingency's 14 PMU features). A **matrix** $\mathbf{A} \in \mathbb{C}^{39 \times 39}$ is a grid of numbers representing linear relationships between nodes. Multiplying a matrix by a vector ($\mathbf{I} = \mathbf{Y}_{\text{bus}}\mathbf{V}$) is Ohm's Law ($I = V / Z = Y V$) generalized to all 39 substations simultaneously!

**2. Complex Numbers & Admittance.** Because AC waves have both amplitude and phase shift, engineers bundle resistance $r$ and reactance $x$ into a complex impedance $z = r + jx$ (where $j = \sqrt{-1}$) and its reciprocal **admittance** $y = 1/z = g + jb$. Off-diagonal entry $Y_{ik} = -y_{ik}$ connects bus $i$ to bus $k$; diagonal entry $Y_{ii}$ sums all branches connected to bus $i$.

**3. Schur Complement / Kron Reduction.** Our 39-bus grid has $10$ generator internal nodes (with active voltage sources $\mathbf{E}'$) and $39$ network buses (with zero external current injections once loads are converted to shunt admittances). Partitioning the $49 \times 49$ augmented matrix into Generator ($G$) and Network ($N$) blocks:
$$\begin{bmatrix} \mathbf{I}_G \\ \mathbf{0} \end{bmatrix} = \begin{bmatrix} \mathbf{Y}_{GG} & \mathbf{Y}_{GN} \\ \mathbf{Y}_{NG} & \mathbf{Y}_{NN} \end{bmatrix} \begin{bmatrix} \mathbf{E}' \\ \mathbf{V}_{\text{bus}} \end{bmatrix}.$$
Solve the bottom equation for $\mathbf{V}_{\text{bus}}$ and plug it into the top equation:
$$\mathbf{V}_{\text{bus}} = \underbrace{-\mathbf{Y}_{NN}^{-1}\mathbf{Y}_{NG}}_{\mathbf{K} \in \mathbb{C}^{39 \times 10}} \mathbf{E}', \qquad \mathbf{I}_G = \underbrace{\big(\mathbf{Y}_{GG} - \mathbf{Y}_{GN}\mathbf{Y}_{NN}^{-1}\mathbf{Y}_{NG}\big)}_{\mathbf{Y}_{\text{red}} \in \mathbb{C}^{10 \times 10}} \mathbf{E}'.$$
**Why it is magical:** At every ODE time step, instead of solving a slow 39-bus nonlinear AC power flow, a tiny $10 \times 10$ matrix multiplication gives every generator's exact electrical power $P_{e,i}$, and $\mathbf{V}_{\text{bus}} = \mathbf{K}\mathbf{E}'$ reconstructs all 39 substation voltage phasors for our virtual PMUs!

> **[Code Anchor]** `build_ybus()`, `_kron_reduce_from_admittances()`, and `compute_kron_reduction()` live in `src/pmu_fsa/simulation/dynamic_engine.py:37-288`.

---

## 2.7 Optimization, Loss Functions, L2 Regularization (Ridge), Trees & Neural Networks

**1. Supervised Learning in One Sentence.** Given training pairs $\{(\mathbf{x}_i, y_i)\}_{i=1}^N$ (where $\mathbf{x}_i \in \mathbb{R}^{14}$ are PMU features and $y_i = f_{\text{nadir}}^{(i)}$ is true nadir), find a function $\hat{f}(\mathbf{x})$ that minimizes prediction error on *new, unseen* contingencies.

**2. Loss Functions & Metrics.**
- **Mean Absolute Error (MAE)**: $\frac{1}{N}\sum |\hat{y}_i - y_i|$ — average mistake in Hz (or millihertz, $1\text{ mHz} = 0.001\text{ Hz}$). Easy to interpret physically!
- **Root Mean Squared Error (RMSE)**: $\sqrt{\frac{1}{N}\sum (\hat{y}_i - y_i)^2}$ — penalizes rare big outliers much harder than MAE.
- **$R^2$ (Coefficient of Determination)**: $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ — fraction of variance explained ($1.0$ = perfect, $0.0$ = no better than always guessing the mean).

**3. Three Model Families You Must Understand Intuitively.**
- **Ridge Linear Regression (`LinearNadirRegressor`)**: First standardizes every feature $z_{ij} = (x_{ij} - \mu_j)/s_j$ so units ($\text{Hz}$ vs. $\text{deg}$) are comparable, then finds weights $\mathbf{w}$ minimizing squared error plus an **L2 penalty** $\alpha \|\mathbf{w}\|_2^2$:
  $$\min_{\mathbf{w}, b} \; \sum_{i=1}^N \big(y_i - (b + \mathbf{w}^\top \mathbf{z}_i)\big)^2 + \alpha \sum_{j=1}^{14} w_j^2.$$
  Why L2 penalty $\alpha$? When two features are correlated (e.g., `freq_drop_end` and `freq_drop_max`), ordinary least squares can choose wild, canceling weights $+500$ and $-500$; the $\alpha \|\mathbf{w}\|_2^2$ penalty shrinks weights gently, stabilizing predictions and giving a **unique global optimum** (convex closed-form solution: identical on every computer!). Because it is a global hyperplane, Ridge **extrapolates smoothly** past the lowest training nadir!
- **Decision Trees & Tree Ensembles (`CART`, `Random Forest`, `GBDT`, `HistGradientBoosting`)**: Partition feature space into rectangular boxes ("if `freq_dev_integral < -0.25` go left, else right") and output a **constant average** inside each leaf box. Random Forest averages many independent bootstrap trees (`[18]`); GBDT adds trees sequentially, each fixing the previous trees' errors (`[19]`). **Crucial limitation:** a tree's output is *always trapped inside the min–max range of its training leaves!* If `train` nadirs stop at $48.70\text{ Hz}$ and an unseen high-RES event drops to $48.20\text{ Hz}$, a tree **cannot extrapolate below $48.70\text{ Hz}$**—a phenomenon called **leaf-floor clipping**!
- **Multilayer Perceptron (`MLPNadirRegressor`)**: Layers of weighted sums passed through smooth nonlinearities (ReLU/tanh). **Critical lesson learned in this repo's audit:** our target $y \approx 49.5\text{ Hz}$ has mean $\sim 49.5$ and standard deviation only $\sim 0.27\text{ Hz}$! Training a raw `MLPRegressor` on unscaled $y \approx 49.5$ forces output biases to crawl from $0$ to $49.5$ and wrecks L-BFGS convergence—which previously fabricated a fake "MLP collapse"! Wrapping `MLPRegressor` in **`TransformedTargetRegressor(transformer=StandardScaler())`** centers $y$ to mean $0$, std $1$ and lets MLP generalize smoothly (though its non-convex optimization still has mild OS/BLAS sensitivity unlike convex Ridge).

> **[Code Anchor]** All 10 regressors (including `LinearNadirRegressor` and `TransformedTargetRegressor`-wrapped `MLPNadirRegressor`) live in `src/pmu_fsa/models/regressors.py:46-830`.

> **[Quick Self-Check]** Why can Ridge predict $48.20\text{ Hz}$ accurately even when the lowest nadir in its training set was $48.70\text{ Hz}$, while a Random Forest or GBDT cannot? *(Answer: Ridge learns a global linear slope that extends indefinitely beyond the training domain, whereas every tree leaf outputs an average of training targets, bounding all predictions inside $[y_{\text{train,min}}, y_{\text{train,max}}]$.)*

---

## 2.8 Probability, Calibration, Conformal Prediction & Statistical Hypothesis Tests

**1. Probability Calibration (Brier Score, ECE, Platt & PAVA).** Suppose a weather app says "80% chance of rain" on 100 different days. If it actually rains on ~80 of those days, the probabilities are **well-calibrated**. If it rains on only 40, the model is **overconfident** (dangerous in grid safety!).
- **Brier Score (`[23]`)**: $\text{Brier} = \frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2 \in [0, 1]$ (lower is better; strictly proper scoring rule rewarding both accuracy and calibration).
- **Expected Calibration Error (ECE)**: Groups predictions into $B = 10$ probability bins and takes the sample-weighted average gap between mean predicted probability and actual observed positive rate.
- **Platt Scaling (`[20]`)**: Fits a smooth 2-parameter S-curve $\hat{p}(s) = (1 + e^{-(As + B)})^{-1}$ on out-of-fold nadir predictions $s = \hat{f}_{\text{nadir}}$. Never outputs reckless exact `0.0` or `1.0`.
- **Isotonic Regression / PAVA (`[21]`)**: Pool-Adjacent-Violators Algorithm fits a non-parametric monotonic step function. Flexible on huge datasets, but on $N = 218$ samples it collapses onto just `6` knots and saturates to exact `0.0` or `1.0`—which is why our project recommends **Platt scaling** operationally!

**2. Distribution-Free Split Conformal Prediction (`[29]`).** Traditional $\pm 1.96\sigma$ confidence bands assume errors follow a Gaussian bell curve with constant variance. **Split Conformal Prediction** makes **zero parametric distribution assumptions**! Here is the entire magic in 3 lines:
1. Train your regressor $\hat{\mu}$ on proper training set $I_1$ (`train`, $N = 148$).
2. On a completely disjoint calibration set $I_2$ (`val`, $N_{\text{cal}} = 70$), measure the absolute errors $R_i = |y_i - \hat{\mu}(\mathbf{x}_i)|$.
3. Sort those $70$ errors from smallest to largest and pick the **$k$-th value**, where $k = \lceil (1 - \alpha)(N_{\text{cal}} + 1) \rceil = \lceil 0.95 \times 71 \rceil = 68$.
Then for any new exchangeable test point $\mathbf{x}_{\text{new}}$, the interval $[\hat{\mu}(\mathbf{x}_{\text{new}}) - \hat{q},\ \hat{\mu}(\mathbf{x}_{\text{new}}) + \hat{q}]$ is mathematically guaranteed to cover the true $y_{\text{new}}$ with probability **at least $k/(N_{\text{cal}} + 1) = 68/71 = 95.77\%$**! Dividing $R_i$ by a local difficulty scale $\hat{\sigma}(\mathbf{x}_i)$ (here k-NN feature distance) yields **Locally-Weighted Split Conformal Prediction** that automatically widens under domain shift!

**3. Paired Sign-Flip Permutation Tests & Holm–Bonferroni Adjustment (`[31]`).** When Model A gets $3.0\text{ mHz}$ MAE and Model B gets $4.0\text{ mHz}$ on $N = 52$ test scenarios, is A truly better or could that $1.0\text{ mHz}$ gap be luck? Compute the per-scenario error difference $d_i = |e_{A,i}| - |e_{B,i}|$. Under the null hypothesis (no real difference), flipping the signs of each $d_i$ randomly ($\pm d_i$) thousands of times generates the exact null distribution—giving a distribution-free $p$-value! Because testing $m$ baselines simultaneously increases false-alarm risk (like rolling a die 9 times to get a 6), **Holm's step-down procedure (`[31]`)** sorts $p$-values $p_{(1)} \le \dots \le p_{(m)}$, multiplies $p_{(r)}$ by $(m - r + 1)$, enforces monotonicity, and caps at $1.0$. We only call a difference statistically significant when **$p_{\text{Holm}} < 0.05$**!

> **[Illustrative Worked Example]** Suppose we compare 3 baselines against Ridge and get raw permutation $p$-values $[0.002, 0.020, 0.400]$.
> - Rank $r=1$: $p_{\text{Holm},1} = \min(1, 3 \times 0.002) = 0.006$ ($< 0.05$, significant!).
> - Rank $r=2$: $p_{\text{Holm},2} = \max(0.006, \min(1, 2 \times 0.020)) = 0.040$ ($< 0.05$, significant!).
> - Rank $r=3$: $p_{\text{Holm},3} = \max(0.040, \min(1, 1 \times 0.400)) = 0.400$ ($\ge 0.05$, **n.s.**).

> **[Code Anchor]** `brier_score` / `expected_calibration_error` (`models/calibration_metrics.py:39-118`), `_pava_isotonic` & `CalibratedRidgeClassifier` (`models/calibrated_gb.py:28,842`), `SplitConformalPredictor` & `LocallyWeightedSplitConformalPredictor` (`models/conformal.py:137,263`), and `holm_adjust_pvalues` / `_sign_flip_permutation_pvalue` (`evaluation/statistical_tests.py:102-150`).

---

## 2.9 Reading Python, Modules, Classes, NumPy, pandas & scikit-learn in This Codebase

If you have never written Python before, here is the 2-minute Rosetta Stone for reading every file in `src/pmu_fsa/` and `scripts/`:

- **Modules & Packages**: A `.py` file is a *module* (`dynamic_engine.py`); a folder with `__init__.py` is a *package* (`src/pmu_fsa/simulation/`). Setting `PYTHONPATH=src` tells Python to find `import pmu_fsa` inside `src/`.
- **Functions (`def`) vs. Classes (`class`)**: A `def` is a reusable recipe taking inputs and returning outputs (`def compute_crc_ccitt(data: bytes) -> int:`). A `class` bundles *data* (`self.alpha`, `self.model_`) and *recipes* (`fit()`, `predict()`) into one object. Attributes ending with a trailing underscore (`self.scaler_`, `self.q_hat_`) follow the scikit-learn convention meaning *"learned during `.fit()`, not passed in `__init__()`"*.
- **NumPy (`np`)**: Fast vectorized arrays (`np.ndarray`)—doing `f_bus - 50.0` subtracts `50.0` from all $501 \times 39 = 19,539$ numbers in one C-speed operation instead of slow Python loops!
- **pandas (`pd`)**: Named tables (`DataFrame`, like an Excel sheet in Python), used for `data/processed/features.csv` and all 55 tables in `results/tables/*.csv`.
- **scikit-learn (`sklearn`)**: Standard ML interface where every regressor/classifier implements `.fit(X, y)` and `.predict(X)` (plus `.predict_proba(X)` for classifiers).
- **Serialization (`joblib`, `.npz`, `.json`)**: Trained Python model objects are saved to `models/*.joblib`; multi-array waveforms are saved compressed in `data/raw/*.npz`; structured metadata and our Single Source of Truth live in human-readable `.json` (`data/manifest.json`, `results/summary.json`).

> **[Quick Self-Check]** In `models/linear.joblib`, what is the difference between `ridge.alpha` (no trailing underscore) and `ridge.scaler_` (with trailing underscore)? *(Answer: `alpha` is a hyperparameter configured before training; `scaler_` is fitted state learned from training data during `.fit()`.)*

# Chapter 3 — Scientific Methodology (Complete Equations, Assumptions & Limits)

This chapter walks rigorously through every physical, mathematical, and statistical equation implemented in `pmu_fsa`. Every equation is accompanied by a plain-English translation, complete symbol definitions with units, its exact `file:line` code anchor, and its explicit validity limits.

---

## 3.1 IEEE 39-Bus 50 Hz Benchmark & 10-Generator Parameter Table

The test network is the classical **IEEE 39-bus, 10-machine, 46-branch New England system** (`[2]`, `[3]`) parameterized at **$f_0 = 50.0\text{ Hz}$** ($\omega_0 = 2\pi f_0 = 314.159\text{ rad/s}$), **$S_{\text{base}} = 100.0\text{ MVA}$**, **$19$ PQ loads** totaling `6150.1 MW` and `1408.9 MVAR` at $\lambda = 1.00$, nominal scheduled generation `6192.8 MW` (Newton–Raphson solved active generation `6,192.30 MW` including $42.2\text{ MW}$ transmission $I^2R$ losses), and **3 coherent areas**:
- **Area 1 (South, 9 buses):** `[1, 2, 3, 4, 18, 25, 30, 31, 32]`
- **Area 2 (Central, 15 buses):** `[5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 33, 34, 35, 36]`
- **Area 3 (North, 15 buses):** `[9, 17, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 37, 38, 39]`
- **Monitored Inter-Area Tie-Lines:** `(4, 5)`, `(1, 39)`, and `(16, 17)`.

Unlike the original infinite-intertie New England variant where Bus 39 represents the huge US/Canada interconnection ($H_{39} = 500.0\text{ s}$), our default regional benchmark (`macro_intertie = false`) models Bus 39 as a realistic **regional thermal station** ($H_{39} = 42.0\text{ s}$, $X'_d = 0.0400\text{ pu}$), yielding base aggregate inertia **$H_{\text{tot}} = 324.7\text{ s}$** on $100\text{ MVA}$ base.

> **[Verified Project Result]** **Live 10-Machine Benchmark Parameters** (extracted directly from `src/pmu_fsa/simulation/ieee39_data.py:74-135`; uniform $D_i = 2.0\text{ pu}$, $R_i = 0.05$, $T_{g,i} = 4.20\text{ s}$):

| Unit | Bus | Plant Type | <i>S</i><sub><i>i</i></sub> (MVA) | <i>P</i><sub><i>m</i>0</sub> (MW) | <i>Q</i><sub>0</sub> (MVAR) | <i>H</i><sub><i>i</i></sub> (s) | <i>X</i>&prime;<sub><i>d,i</i></sub> (pu) | <i>R</i><sub>sys,<i>i</i></sub> (pu) | <i>P</i><sub>max</sub> (20% MVA, MW) | &radic;(<i>S</i><sub><i>i</i></sub><sup>2</sup> &minus; <i>Q</i><sub>0</sub><sup>2</sup>) (MW) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (G1) | Bus 30 | Thermal | 350 | 250.0 | 144.9 | 42.0 | 0.0310 | 0.01429 | 300.0 | 318.6 |
| 2 (G2) | Bus 31 | Nuclear/Slack | 750 | 572.8 | 398.7 | 30.3 | 0.0697 | 0.00667 | 687.4 | 635.2 |
| 3 (G3) | Bus 32 | Nuclear | 800 | 650.0 | 205.4 | 35.8 | 0.0531 | 0.00625 | 780.0 | 773.2 |
| 4 (G4) | Bus 33 | Fossil/Thermal | 750 | 632.0 | 108.9 | 28.6 | 0.0436 | 0.00667 | 750.0 | 742.1 |
| 5 (G5) | Bus 34 | Fossil/Thermal | 650 | 508.0 | 166.9 | 26.0 | 0.1320 | 0.00769 | 609.6 | 628.2 |
| 6 (G6) | Bus 35 | Nuclear | 800 | 650.0 | 211.2 | 34.8 | 0.0500 | 0.00625 | 780.0 | 771.6 |
| 7 (G7) | Bus 36 | Fossil/Thermal | 700 | 560.0 | 100.4 | 26.4 | 0.0490 | 0.00714 | 672.0 | 692.8 |
| 8 (G8) | Bus 37 | Nuclear | 650 | 540.0 | 0.6 | 24.3 | 0.0570 | 0.00769 | 648.0 | 650.0 |
| 9 (G9) | Bus 38 | Nuclear | 1000 | 830.0 | 22.7 | 34.5 | 0.0570 | 0.00500 | 996.0 | 999.7 |
| 10 (G10) | Bus 39 | Regional/Thermal | 1200 | 1000.0 | 87.9 | 42.0 | 0.0400 | 0.00417 | 1200.0 | 1196.8 |

---

## 3.2 Newton–Raphson AC Power Flow & Constant-$E'$ Initialization

Before simulating time $t \ge 0$, we must find the exact steady-state bus voltage magnitudes $|V_k|$ and phase angles $\theta_k$ ($k = 1, \dots, 39$) where every bus satisfies active and reactive power balance:

$$P_k(\mathbf{V}, \mathbf{\theta}) = |V_k| \sum_{m=1}^{39} |V_m| \big(G_{km}\cos\theta_{km} + B_{km}\sin\theta_{km}\big) = P_{g,k} - P_{L,k},$$
$$Q_k(\mathbf{V}, \mathbf{\theta}) = |V_k| \sum_{m=1}^{39} |V_m| \big(G_{km}\sin\theta_{km} - B_{km}\cos\theta_{km}\big) = Q_{g,k} - Q_{L,k},$$

where $Y_{km} = G_{km} + j B_{km}$ is the $(k,m)$ entry of the $39 \times 39$ bus admittance matrix $\mathbf{Y}_{\text{bus}}$ (`build_ybus`, `dynamic_engine.py:37-62`), $\theta_{km} = \theta_k - \theta_m$, Bus 31 is the slack bus ($|V_{31}| = 0.9820\text{ pu},\ \theta_{31} = 0$), generator buses `30, 32–39` are PV buses, and the remaining 29 buses are PQ buses.

**Plain-English Meaning:** `solve_power_flow()` (`dynamic_engine.py:65-201`) linearizes these nonlinear equations via the Jacobian matrix $\mathbf{J}$ and iterates Newton–Raphson until maximum power mismatch falls below **$10^{-11}\text{ pu}$** (less than $10^{-9}\text{ MW}$!). From the converged terminal phasors $V_i = |V_i|e^{j\theta_i}$ and generator outputs $P_{g,i} + j Q_{g,i}$, each machine's **constant internal transient voltage** $E'_i\angle\delta_{0,i}$ behind transient reactance $X'_{d,i}$ is computed exactly:

$$I_{g,i} = \left(\frac{P_{g,i} + j Q_{g,i}}{V_i}\right)^*, \qquad E'_i\angle\delta_{0,i} = V_i + j X'_{d,i} I_{g,i}.$$

Because $\delta_{0,i}$ is initialized from the converged AC power flow, a flat no-disturbance run holds **$0.0000\text{ Hz}$ drift** (verified to $1.42 \times 10^{-14}\text{ Hz}$!).

---

## 3.3 Kron Reduction & the 6-Iteration $t_0^+$ Constant-$P$ Load Conductance Update

![Network-to-Dynamics Kron Reduction Pipeline](diagrams/kron_reduction_flow.svg)
*Figure 3.1: From 39-bus Newton–Raphson AC power flow through Schur-complement Kron reduction and the 6-iteration $t_0^+$ constant-$P$ active-load conductance recalibration (`|V|^2 >= 0.65`) to adaptive `RK45` integration and Brent nadir refinement.*

**1. Pre-fault Kron Reduction (`compute_kron_reduction`, `dynamic_engine.py:204-288`).** Each PQ load at bus $k$ is converted to an equivalent constant shunt admittance at pre-fault voltage $V_{0,k}$:
$$Y_{L,k} = \frac{P_{L,k} - j Q_{L,k}}{|V_{0,k}|^2} = G_{L,k} + j B_{L,k}.$$
Each generator $i$ connects to its terminal bus via Norton admittance $y_{g,i} = 1 / (j X'_{d,i})$. Eliminating all 39 network buses via the Schur complement yields the $10 \times 10$ reduced admittance matrix $\mathbf{Y}_{\text{red}} = \mathbf{Y}_{GG} - \mathbf{Y}_{GN}\mathbf{Y}_{NN}^{-1}\mathbf{Y}_{NG}$ and voltage reconstruction matrix $\mathbf{K} = -\mathbf{Y}_{NN}^{-1}\mathbf{Y}_{NG} \in \mathbb{C}^{39 \times 10}$. At any rotor angle vector $\mathbf{\delta}(t)$, electrical power output of generator $i$ is:

$$P_{e,i}(\mathbf{\delta}) = \sum_{j=1}^{10} |E'_i||E'_j| \Big(G_{\text{red},ij}\cos(\delta_i - \delta_j) + B_{\text{red},ij}\sin(\delta_i - \delta_j)\Big),$$

and all 39 substation bus voltage phasors reconstruct instantaneously as $\mathbf{V}_{\text{bus}}(t) = \mathbf{K}\mathbf{E}'(t)$.

**2. Post-Disturbance Trip & 6-Iteration $t_0^+$ Constant-$P$ Conductance Update (`_build_post_disturbance_kron`, `dynamic_engine.py:457-512`).** At $t_0 = 1.0\text{ s}$, generator $j$ loses fraction $\eta \in \{0.40, 0.70, 1.00\}$:
- For a **complete trip** ($\eta = 1.00$), generator $j$'s Norton admittance $y_{g,j}$ is deleted from $\mathbf{Y}_{NN,\text{post}}$, its active state is zeroed, and $H_j$ is excluded from post-fault COI inertia weighting.
- For a **partial multi-unit plant trip** ($\eta \in \{0.40, 0.70\}$), $y_{g,j}, H_j, D_j, P_{m0,j}, R_{\text{sys},j}^{-1}, P_{m,j}(t_0^+)$ all scale by $(1 - \eta)$.
- **Crucial Physical Nuance (Explicitly Disclosed):** Immediately at $t_0^+$, disconnecting a major generator sags nearby bus voltages $|V_{\text{post}}|$. Pure constant-impedance loads ($P_L \propto |V|^2$) would artificially shed hundreds of megawatts simply because voltage dipped! To prevent unrealistic load collapse while keeping fast ODE integration, `_build_post_disturbance_kron()` executes **6 fixed-point iterations** recalibrating active-load conductances while holding reactive susceptances $B_{L,k}$ at their pre-fault values:
  $$G_{L,k}^{(r+1)} = \frac{P_{L,k}}{\max\big(|V_{\text{post},k}^{(r)}|^2,\; 0.65\big)}, \qquad r = 0, 1, \dots, 5.$$
  The denominator floor $0.65$ corresponds to a voltage floor of **$\sqrt{0.65} \approx 0.8062\text{ pu}$**. After iteration 6, $\mathbf{Y}_{\text{red,post}}$ and $\mathbf{K}_{\text{post}}$ are locked as a fixed constant-impedance network for $t > t_0$.

> **[Assumptions & Where the Analogy Stops]** On the most severe Bus 39 $1.10\times$-load complete outage (`1,100 MW`), the 6 fixed-point iterations leave residual conductance mismatch $\max|\Delta g| \approx 0.103\text{ pu}$ and voltage dip below $0.8062\text{ pu}$ provides $\sim 542.6\text{ MW}$ of instantaneous voltage-dependent load relief—which physically explains why Bus 39's `1,100 MW` trip yields a slightly shallower nadir than Bus 38's `913 MW` trip! Documenting this exact mechanism ensures complete physical honesty.

---

## 3.4 3-State Machine-Governor ODE, Non-Windup Ceiling & MVA-vs.-Capability Sensitivity

Each synchronous generator $i \in \{1, \dots, 10\}$ evolves according to **3 coupled ordinary differential equations** ($30$ states total; `_rhs_segment`, `dynamic_engine.py:534-615`):

$$\frac{d\delta_i}{dt} = \omega_0\,\Delta\omega_i \qquad [\text{rad/s}],$$
$$\frac{d\Delta\omega_i}{dt} = \frac{1}{2 H_i}\Big(P_{m,\text{eff},i} - P_{e,i}(\mathbf{\delta}) - D_i\,\Delta\omega_i\Big) \qquad [\text{pu/s}],$$
$$P_{m,\text{eff},i} = \operatorname{clip}(P_{m,i},\ 0,\ P_{\max,i}), \qquad P_{\max,i} = \min\Big((1 + m)|P_{m0,i}|,\; S_i\Big),$$
$$\frac{dP_{m,i}}{dt} = \begin{cases} 0, & \text{if } (P_{m,i} \ge P_{\max,i} \text{ and } u_i > 0) \text{ or } (P_{m,i} \le 0 \text{ and } u_i < 0), \\ u_i, & \text{otherwise}, \end{cases}$$
$$u_i = \frac{1}{T_{g,i}}\left(P_{m0,i} - \frac{\Delta\omega_i}{R_{\text{sys},i}} - P_{m,i}\right) \qquad [\text{pu/s}].$$

**Plain-English Symbol Check:**
- $\delta_i$ (`rad`): internal rotor electrical angle.
- $\Delta\omega_i = (f_i - f_0)/f_0$ (`pu`): per-unit rotor speed deviation ($-0.01\text{ pu} = -0.50\text{ Hz}$ at $50\text{ Hz}$).
- $P_{m,i}$ (`pu`): turbine mechanical power state; $P_{m,\text{eff},i}$ is applied mechanical power clipped to $[0, P_{\max,i}]$.
- **Post-Lag Non-Windup Anti-Windup Limit:** Notice carefully that the **command** $P_{m0,i} - \Delta\omega_i / R_{\text{sys},i}$ is *unclipped* inside $u_i$, while the **output integrator** freezes $\dot{P}_{m,i} = 0$ whenever $P_{m,i}$ reaches $[0, P_{\max,i}]$ and $u_i$ tries to push further outside. This prevents integrator windup *and* hits the valve ceiling in finite time—distinct from pre-lag setpoint clipping (which only approaches $P_{\max}$ asymptotically). Because adaptive `RK45` steps can step fractionally across the switching boundary before clipping, Check 15 verifies both: applied $P_{m,\text{eff},i}$ has **`0.0 MW` excess** over nameplate and $P_{\max}$ (`0` violations), and pre-clip state overshoot stays below **`0.0079 pu`** (tolerance `0.01 pu`).

### Nameplate MVA vs. Strict MW Capability ($\sqrt{S_i^2 - Q_{0,i}^2}$) Sensitivity

In our primary dataset, each generator's active ceiling uses $S_i$ (MVA treated as MW at unity power factor). What happens if we tighten every unit's cap to its strict pre-fault MW capability $\sqrt{S_i^2 - Q_{0,i}^2}$? Our reserve study (`run_reserve_study.py:356-402`) re-simulates all 750 contingencies under both bases:

> **[Verified Project Result]** **Rating-Basis Sensitivity at $20\%$ Reserve Margin (`results/tables/rating_basis_sensitivity.csv`)**:

| Rating Basis | Secure / 750 | Saturated | Non-Arresting | Non-Arrest @ 1.10× | Label Flips (ID) | Max Nadir Deepening (Hz) | Lowest Nadir (Hz) |
|---|---:|---:|---:|---:|---|---:|---:|
| MVA nameplate (shipped) | 329 | 272 | 0 | 0 | 0 (0 ID) | 0.0000 | 48.1983 |
| MW capability sqrt(S^2-Q0^2) | 323 | 351 | 17 | 17 | 6 (2 ID) | 2.3033 | 45.8950 |

Notice the physical honesty: at $0.70\text{–}1.00\times$ load, *zero* contingencies fail to arrest under either basis; at $1.10\times$ load, reactive output $Q_0$ trims active headroom enough to cause `17` non-arresting trajectories and `6` security label flips (`2` in ID `train`). And at $1.20\times$ load, Bus 33 already requires $758.4\text{ MW} > 750\text{ MVA}$ pre-fault (infeasible dispatch!), proving why our benchmark envelope stops at $1.10\times$ load.

---

## 3.5 Approach B Uniform Renewable Displacement & Exact Analytical Invariance Proof

Converter-interfaced solar/wind generation operating in grid-following (GFL) constant-power mode contributes zero physical rotational inertia ($H_{\text{vir}} = 0$) and zero primary droop. Under **Approach B** (`apply_renewable_displacement`, `renewables.py:47-153`), we displace non-slack synchronous capacity by fraction $\alpha$ while keeping pre-fault AC dispatch and disturbance MW constant:

$$\alpha = \frac{p_{\text{ren}} \cdot P_{\text{load,base}}}{\sum_{i \ne 31} P_{m0,i}} = \frac{p_{\text{ren}} \cdot 6150.1}{5620.0},$$
$$H_{\text{eff},i} = (1 - \alpha) H_i, \qquad D_{\text{eff},i} = (1 - \alpha) D_i, \qquad R_{\text{sys,eff},i}^{-1} = (1 - \alpha) R_{\text{sys},i}^{-1} \quad (\forall i \ne 31),$$

while the slack unit at Bus 31 remains undisplaced ($\text{scale} = 1.0$) to preserve power-flow convergence.

### Exact Analytical Proof of Approximate $(\omega_n, \zeta)$ Invariance (and the Bus 31 Nuance!)

Aggregate all 10 machines into a single equivalent unsaturated System Frequency Response (SFR) pair with $H_{\text{eff}} = \sum H_i$, $D_{\text{eff}} = \sum D_i$, $K_{\text{eff}} = \sum R_{\text{sys},i}^{-1}$, and common $T_g = 4.20\text{ s}$. Eliminating $P_m$ from the 2-state linear ODE gives the classic damped second-order equation:

$$2 H_{\text{eff}} T_g \frac{d^2 \Delta\omega}{dt^2} + \big(2 H_{\text{eff}} + D_{\text{eff}} T_g\big)\frac{d\Delta\omega}{dt} + \big(D_{\text{eff}} + K_{\text{eff}}\big)\Delta\omega = -\Delta P,$$

whose natural frequency $\omega_n$ and damping ratio $\zeta$ are:

$$\omega_n = \sqrt{\frac{D_{\text{eff}} + K_{\text{eff}}}{2 H_{\text{eff}} T_g}}, \qquad \zeta = \frac{2 H_{\text{eff}} + D_{\text{eff}} T_g}{2\sqrt{2 H_{\text{eff}} T_g (D_{\text{eff}} + K_{\text{eff}})}}.$$

**Watch what happens if EVERY unit scaled by $(1 - \alpha)$:** the factor $(1 - \alpha)$ appears linearly in BOTH the numerator AND denominator of $\omega_n$ and $\zeta$, **canceling out identically!** Only the response *amplitude* scales by $(1 - \alpha)^{-1}$, while the *shape and timing* ($t_{\text{nadir}}$) stay fixed—making $f_{\text{nadir}}$ an almost exact linear function of early causal measurements until governors hit $P_{\max,i}$!

Because Bus 31 (slack) is **not** displaced, $(1 - \alpha)$ cancellation is *approximate* rather than exact. Let us compute the exact drift live from `ieee39_data.py`:

> **[Verified Project Result]** **Exact Approach B Aggregate $(\omega_n, \zeta)$ Across 0%–50% RES** (live computation from `ieee39_data.py`, demonstrating the exact **`+0.26%` / `-0.17%`** Bus 31 undisplaced nuance):

| Target <i>p</i><sub>ren</sub> | Non-Slack &alpha; | <i>H</i><sub>eff</sub> (s) | <i>D</i><sub>eff</sub> (pu) | <i>K</i><sub>eff</sub> (pu) | &omega;<sub><i>n</i></sub> (rad/s) | &zeta; | &omega;<sub><i>n</i></sub> Drift vs. 0% | &zeta; Drift vs. 0% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0.0000 | 324.70 | 20.00 | 1530.0 | 0.75385 | 0.17835 | +0.00% | +0.00% |
| 10% | 0.1094 | 292.48 | 18.03 | 1379.0 | 0.75407 | 0.17831 | +0.03% | -0.02% |
| 20% | 0.2189 | 260.27 | 16.06 | 1228.0 | 0.75434 | 0.17827 | +0.06% | -0.04% |
| 30% | 0.3283 | 228.05 | 14.09 | 1076.9 | 0.75469 | 0.17821 | +0.11% | -0.08% |
| 40% | 0.4377 | 195.83 | 12.12 | 925.9 | 0.75515 | 0.17814 | +0.17% | -0.12% |
| 50% | 0.5472 | 163.62 | 10.15 | 774.9 | 0.75579 | 0.17804 | +0.26% | -0.17% |

Across the entire $0\%\text{–}50\%$ RES span, $\omega_n$ shifts by at most **`+0.26%`** and $\zeta$ by at most **`-0.17%`** (`< 0.3%`)! That tiny Bus 31 residual explains why `t_nadir` varies smoothly while amplitude scales nearly linearly—providing the exact mathematical root cause of Ridge's dominance at $20\%$ spinning reserve!

---

## 3.6 Dense Continuous COI Nadir vs. Bus-Count PMU Frequency Gap

1. **Ground-Truth Label (`dynamic_engine.py:862-905`):** Ground-truth Center-of-Inertia frequency averages post-fault online rotor speeds weighted by each unit's effective inertia:
   $$f_{\text{COI}}(t) = f_0 \left(1 + \frac{\sum_{i \in \mathcal{G}_{\text{post}}} H_{\text{post},i}\,\Delta\omega_i(t)}{\sum_{i \in \mathcal{G}_{\text{post}}} H_{\text{post},i}}\right).$$
   Rather than picking the minimum on the coarse $20\text{ ms}$ grid, `DynamicSimulator` evaluates the continuous quartic `RK45` dense output `sol_post.sol(t)` inside `scipy.optimize.minimize_scalar(..., method="bounded")` (Brent's method). Across all 750 scenarios, discrete 50-fps vs. continuous dense nadir differs by only **`0.0056 mHz`** mean (**`0.0893 mHz`** max), while nadir timing shifts by **`5.01 ms`** mean (**`10.20 ms`** max, half a frame).
2. **Online PMU Reconstruction (`pmu_recorder.py:163-214`):** Real control-room PMUs cannot read hidden rotor speeds or live unit inertias $H_{\text{post},i}$! Instead, `estimate_pmu_system_frequency()` reconstructs wide-area frequency solely from observed bus frequencies via bus-count area weighting:
   $$f_{\text{sys,pmu}}(t_k) = \frac{1}{39}\sum_{a=1}^{3} w_a \left(\frac{1}{|\mathcal{B}_{\text{obs},a}|}\sum_{b \in \mathcal{B}_{\text{obs},a}} f_{\text{bus}}(t_k, b)\right), \qquad (w_1, w_2, w_3) = (9, 15, 15).$$
   By Milano & Ortega's Frequency Divider theory (`[25]`), bus frequencies are electrical-distance-weighted mixtures of rotor speeds rather than inertia-weighted COI. Across all 750 scenarios over $[1, 2]\text{ s}$, this structural **COI-vs.-PMU gap** averages **`3.17 mHz` RMSE** (ID-All `2.53 mHz`, OOD-All `3.53 mHz`, OOD-RES `4.78 mHz`, max `13.59 mHz`)—explaining the $\sim 3\text{–}5\text{ mHz}$ irreducible physical floor of PMU-only prediction!

---

## 3.7 Complete Decoding of All 14 Canonical Causal Features

Every model receives the exact same **14 strictly causal PMU features** computed exclusively over $W = [t_0, t_0 + T_{\text{obs}}]$ (`src/pmu_fsa/features/extractor.py:68-83`, zero access to `metadata` or `raw_sim/`):

| # | Feature Name | Exact Mathematical Formula on <i>W</i> = [<i>t</i><sub>0</sub>, <i>t</i><sub>0</sub> + <i>T</i><sub>obs</sub>] | Units | Physical Role & Noise Behavior |
|---:|---|---|---|---|
| 1 | `rocof_init` | $\operatorname{OLS\_slope}(t, f_{\text{sys,pmu}})$ on $[t_0, \min(t_0 + 0.10, t_{\text{end}})]$ | $\text{Hz/s}$ | Initial inertial decay slope $\propto -\Delta P f_0 / (2 H_{\text{eff}})$ (6 points at 50 fps) |
| 2 | `rocof_peak_neg` | $\min_{t \in W} \operatorname{rocof}_{\text{5pt}}(t)$ | $\text{Hz/s}$ | Steepest downward instantaneous 5-point causal backward OLS ROCOF |
| 3 | `rocof_end` | $\operatorname{rocof}_{\text{5pt}}(t_0 + T_{\text{obs}})$ | $\text{Hz/s}$ | Instantaneous 5-pt ROCOF right at the decision boundary (shows how close to arrest!) |
| 4 | `rocof_mean` | $\operatorname{OLS\_slope}(t, f_{\text{sys,pmu}})$ over full $W$ | $\text{Hz/s}$ | Window-wide average slope ($51$ points at $1.0\text{ s}$; ultra-low noise variance!) |
| 5 | `freq_drop_end` | $f_{\text{sys,pmu}}(t_0 + T_{\text{obs}}) - f_{\text{sys,pmu}}(t_0)$ | $\text{Hz}$ | Net wide-area frequency drop from fault onset to window end (Rank #2 importance!) |
| 6 | `freq_drop_max` | $\min_{t \in W} f_{\text{sys,pmu}}(t) - f_0$ | $\text{Hz}$ | Deepest wide-area excursion below nominal $50.0\text{ Hz}$ (Rank #3 importance) |
| 7 | `freq_dev_integral` | $\int_{t_0}^{t_0+T_{\text{obs}}} (f_{\text{sys,pmu}}(t) - f_0)\,dt$ | $\text{Hz}\cdot\text{s}$ | Cumulative kinetic-energy deficit driving primary droop (**Rank #1 importance!**) |
| 8 | `bus_drop_worst` | $\operatorname{nanmin}_{t \in W,\ b \in \mathcal{B}_{\text{obs}}} (f_{\text{bus}}(t, b) - f_0)$ | $\text{Hz}$ | Deepest localized bus dip near the tripped generator |
| 9 | `area_freq_spread_max` | $\max_{t \in W} \max_{a,b \in \{1,2,3\}} |\mu_{A_a}(t) - \mu_{A_b}(t)|$ | $\text{Hz}$ | Peak inter-area coherent frequency separation |
| 10 | `bus_freq_std_mean` | $\operatorname{mean}_{t \in W} \operatorname{nanstd}_{b \in \mathcal{B}_{\text{obs}}} f_{\text{bus}}(t, b)$ | $\text{Hz}$ | Mean spatial frequency dispersion across observed substations |
| 11 | `angle_divergence_max` | $\max_{t \in W} \max_{a,b} |\operatorname{wrap}_{180}(\Delta\theta_a(t) - \Delta\theta_b(t))|$ | $\text{deg}$ | Peak relative bus phase-angle swing (measures synchronizing stress) |
| 12 | `tie_line_angle_excursion` | $\max_{t \in W} \max_{(a,b) \in \mathcal{T}_1} |\operatorname{wrap}_{180}(\Delta\theta_{ab}(t))|$ | $\text{deg}$ | Peak angle swing across tie-lines `(4,5)`, `(1,39)`, `(16,17)` |
| 13 | `freq_curvature_init` | $\operatorname{OLS\_slope}(t, \operatorname{rocof}_{\text{5pt}})$ on $[t_0, \min(t_0 + 0.20, t_{\text{end}})]$ | $\text{Hz/s}^2$ | Early 2nd-derivative deceleration rate as initial oscillations settle |
| 14 | `freq_curvature_mean` | $\operatorname{OLS\_slope}(t, \operatorname{rocof}_{\text{5pt}})$ over full $W$ | $\text{Hz/s}^2$ | Window-wide governor arrest curvature (positive = slowing the fall!) |

> **[Code Anchor]** All 14 features are extracted by `FeatureExtractor` (`src/pmu_fsa/features/extractor.py:68-1047`), with cross-OS float determinism enforced via `quantize_feature()` (`src/pmu_fsa/quantize.py:22-29`, 9 decimals then 6 significant digits). Note that `bus_rocof` and `voltage_magnitudes` are recorded in `data/raw/*.npz` for PMU completeness and TVE checks, but are intentionally excluded from the 14 canonical features.

---

## 3.8 All 10 Nadir Regressors & 9 Security Classifiers

Every regressor enforces physical output bounds $[45.0, 50.5]\text{ Hz}$ (`BaseNadirRegressor`, `regressors.py:46-211`):

1. **Constant Mean Baseline (`mean`, `MeanNadirRegressor`)**: Always predicts training mean $\bar{y}$ (sanity floor, $R^2 \approx 0$).
2. **Zero-Fit Closed-Form Physics SFR (`physics_sfr`, `PhysicsSFRNadirRegressor`, `regressors.py:233-404`)**: **Zero learned parameters!** Solves the exact non-reheat ($F_H = 0$) single-lag specialization of Anderson & Mirheydar's SFR ODE (`[24]`) across all three analytical branches (underdamped $\zeta < 1$, critically damped $\zeta = 1$, overdamped $\zeta > 1$) using `rocof_init` and `freq_curvature_mean` to infer disturbance magnitude and aggregate inertia/droop parameters.
3. **Poly Swing Surrogate (`analytical`, `AnalyticalSwingNadirRegressor`, `regressors.py:407-470`)**: Physics-informed L2-regularized polynomial model over 3 temporal kinematics (`rocof_init`, `freq_drop_end`, `freq_curvature_mean`) plus their pairwise products/squares and the closed-form parabolic vertex proxy $-r_0^2 / (2\max(|\bar{c}|, \epsilon))$!
4. **Ridge Linear Regression (`linear`, `LinearNadirRegressor`, `regressors.py:473-502`)**: `StandardScaler` + `Ridge(alpha)` over all 14 canonical features — **our primary recommended regressor** (convex, OS-deterministic, zero leaf-floor clipping).
5. **Decision Tree (`dt`, `DecisionTreeNadirRegressor`)**: Single CART tree (`max_depth`, `min_samples_leaf`).
6. **Random Forest (`rf`, `RandomForestNadirRegressor`, `[18]`)**: Bagged ensemble of decorrelated CART trees.
7. **Gradient Boosting (`gbdt`, `GradientBoostingNadirRegressor`, `[19]`)**: Sequential squared-error boosted trees.
8. **HistGradientBoosting (`lgbm`, `HistGradientBoostingNadirRegressor`)**: Histogram-binned sklearn gradient boosting (key `"lgbm"` retained for artifact backward compatibility; pure scikit-learn, zero external LightGBM binary required).
9. **Target-Scaled MLP (`mlp`, `MLPNadirRegressor`, `regressors.py:671-718`)**: `StandardScaler` on $\mathbf{x}$ + `TransformedTargetRegressor(regressor=MLPRegressor(solver="lbfgs", ...), transformer=StandardScaler())` on $y$. Scaling $y \approx 49.5\text{ Hz}$ to zero mean / unit variance is *essential* for clean L-BFGS convergence!
10. **Support Vector Regressor (`svr`, `SVRNadirRegressor`, `regressors.py:721-792`)**: RBF-kernel SVR wrapped in `TransformedTargetRegressor(StandardScaler())`.

**All 9 Security Classifiers (`classifiers.py` & `calibrated_gb.py`):**
- **5 Direct Binary Classifiers** (trained directly on $y_{\text{sec}} \in \{0, 1\}$): `Logistic Regression` (`logistic_clf`), `Decision Tree` (`dt_clf`), `Random Forest` (`rf_clf`), `Uncalibrated GBDT` (`gbdt_clf`), `HistGradientBoosting` (`lgbm_clf`).
- **4 Two-Stage Regress-Then-Calibrate Classifiers**: `Calibrated Ridge (Platt)` (**recommended**), `Calibrated Ridge (Isotonic)`, `Calibrated GBDT (Platt)`, and `Calibrated GBDT (Isotonic)`.

---

## 3.9 Matched Validation Tuning & Primary Nested Grouped Cross-Validation

![Data-Leakage Firewall and Validation Architecture](diagrams/data_leakage_firewall.svg)
*Figure 3.2: Strict anti-leakage architecture isolating internal ODE states, held-out ID/OOD test splits, 5-fold OOF calibration, disjoint conformal calibration ($N_{\text{cal}} = 70$), and nested grouped CV (`LOGO`/`LOLO`/`LORO`).*

**1. Matched Validation Tuning (`scripts/train_models.py:223-620`).** Every tunable model searches $6\text{–}12$ candidate hyperparameter tuples strictly on `train` ($N=148$) $\to$ `val` ($N=70$) before final equalized refit on `train + val` ($N=218$):

> **[Verified Project Result]** **Selected Hyperparameters Strictly on `train -> val` (`results/tables/hyperparameter_tuning.csv`)**:

| Model | Task | Candidates | Selected Hyperparameters | Best Val Score |
|---|---|---:|---|---:|
| Poly Swing Surrogate | regression | 6 | `{"alpha": 0.01}` | 0.003695 |
| Ridge Linear Regression | regression | 9 | `{"alpha": 0.0001}` | 0.003551 |
| Decision Tree (CART) | regression | 8 | `{"max_depth": 8, "min_samples_leaf": 3}` | 0.015276 |
| Random Forest | regression | 8 | `{"max_depth": null, "min_samples_leaf": 1, "n_estimators": 200}` | 0.010755 |
| Gradient Boosting (GBDT) | regression | 12 | `{"learning_rate": 0.08, "max_depth": 4, "n_estimators": 200}` | 0.009295 |
| HistGradientBoosting (sklearn) | regression | 8 | `{"learning_rate": 0.08, "max_depth": 6, "min_child_samples": 5, "n_estimators": 100, "num_leaves": 31}` | 0.014027 |
| MLP Regressor | regression | 9 | `{"alpha": 0.01, "hidden_layer_sizes": [64, 64]}` | 0.002743 |
| SVR (RBF) | regression | 9 | `{"C": 10.0, "epsilon": 0.001, "gamma": "scale"}` | 0.010795 |
| Logistic Regression | classification | 8 | `{"C": 100.0, "class_weight": null}` | 0.007760 |
| Decision Tree | classification | 8 | `{"max_depth": 3, "min_samples_leaf": 3}` | 0.006349 |
| Random Forest | classification | 8 | `{"max_depth": 10, "min_samples_leaf": 2, "n_estimators": 200}` | 0.008384 |
| Uncalibrated GBDT | classification | 12 | `{"learning_rate": 0.05, "max_depth": 3, "n_estimators": 100}` | 0.013820 |
| HistGradientBoosting (sklearn) | classification | 8 | `{"learning_rate": 0.08, "max_depth": 5, "min_child_samples": 3, "n_estimators": 100, "num_leaves": 15}` | 0.014279 |

**2. Why Nested Grouped CV Is Primary Generalization Evidence (`grouped_cv.py:128-560`).** Because deterministic MD5 splitting over a Cartesian grid leaves **`42/52` (`80.8%`)** of ID `test` scenarios sitting right next to a $\pm 0.10\times$-load neighbor with identical `(gen, loss, RES)` in `train + val`, held-out ID `test` mostly tests *interpolation*. To measure genuine structural generalization, `GroupedCVEvaluator(nested_tune_models=True)` runs three strict grouped schemes across all $N = 270$ ID scenarios with **nested inner `GroupKFold` hyperparameter tuning inside every outer fold**:
- **10-fold LOGO (Leave-One-Generator-Out)**: Holds out an entire power plant (`gen_30` .. `gen_39`) so models must transfer to a bus never tripped during training!
- **3-fold LOLO (Leave-One-Loss-Out)**: Holds out an entire outage fraction (`40%`, `70%`, or `100%`) to test severity extrapolation!
- **3-fold LORO (Leave-One-RES-Out)**: Holds out an entire renewable penetration level (`10%`, `20%`, or `30%`) to test inertia-level transfer!

---

## 3.10 5-Fold OOF Platt & PAVA Calibration, OOF-Locked $\tau = 0.66$, Clopper–Pearson & Bayes Ratios

**1. Leak-Free 5-Fold Cross-Fitted Calibration (`calibrated_gb.py:28-928`).** Fitting a calibrator on in-sample training predictions overfits because training errors are artificially tiny! Instead, `CalibratedRidgeClassifier` and `CalibratedGBDTClassifier` run **5-fold stratified cross-fitting** on `train + val` ($N_{\text{cal}} = 218$) to collect honest out-of-fold continuous nadir predictions $s_{\text{oof},i} = \hat{f}_{\text{nadir}}^{(-k)}(\mathbf{x}_i)$, then fit a monotone map $s \mapsto \hat{P}(y_{\text{sec}} = 1 \mid s)$:
- **Platt Scaling (`[20]`, `calibrated_gb.py:616`)**: Fits `LogisticRegression(C=1e3)` yielding $\hat{p}(s) = (1 + \exp(-(A s + B)))^{-1}$ subject to physical monotonicity $A > 0$. For `Calibrated Ridge (Platt)`: **$A = 74.5693$, $B = -3690.9075$**, giving $50\%$ crossover at $-B/A = 49.4963\text{ Hz}$ (virtually identical to the $49.5000\text{ Hz}$ CERC legal floor!).
- **Pooled PAVA Isotonic (`[21]`, `_pava_isotonic`, `calibrated_gb.py:28-72`)**: Pre-pools ties, enforces non-decreasing step values via Pool-Adjacent-Violators, and collapses constant plateaus (`6` knots, `fallback_used = False`). Because it saturates to exact $0.0$ and $1.0$ on $N = 218$, **Platt scaling** is our operational recommendation (`[22]`).

**2. Validation-Only Locked Safety Threshold $\tau$, Bayes Cost Ratios & Clopper–Pearson Bounds (`threshold_validation.py:33-490`).** Tuning $\tau$ on the test set is **threshold leakage** (`[16]`). Instead, we lock $\tau$ strictly on the $N_{\text{OOF}} = 218$ (`113` insecure) OOF probabilities via two principled rules:
- **Theoretical Bayes Cost Ratio:** If missing an insecure event (False Negative) costs $C_{\text{FN}}$ and a false alarm (False Positive) costs $C_{\text{FP}}$, Bayes decision theory yields the exact risk-minimizing threshold:
  $$\tau_{\text{Bayes}} = \frac{C_{\text{FN}} / C_{\text{FP}}}{1 + C_{\text{FN}} / C_{\text{FP}}} \in \{0.5000,\ 0.8333,\ 0.9091,\ 0.9524\} \quad \text{for } \frac{C_{\text{FN}}}{C_{\text{FP}}} \in \{1, 5, 10, 20\}.$$
- **Empirical OOF Zero-Missed-Insecure Rule (`Val_Zero_Missed_Safe`):** Chooses the smallest $\tau$ achieving $0$ missed insecure cases on OOF (`tau = 0.66` for Calibrated Ridge Platt). Because $0$ misses in $n = 113$ insecure events does *not* prove true FNR $= 0\%$, we compute the **exact one-sided 95% Clopper–Pearson upper binomial bound (`[33]`)**:
  $$\text{FNR}_{\text{CP95}} = 1 - \alpha^{1/n} = 1 - 0.05^{1/113} = 2.62\% \quad (\text{for } k = 0 \text{ misses}).$$

> **[Verified Project Result]** **OOF-Locked Threshold Evaluation for `Calibrated Ridge (Platt)` (`results/tables/threshold_selection_validation.csv`, Zero Test Tuning)**:

| Selection Criterion | Locked &tau; | OOF Missed | OOF CP95 Upper FNR | ID Test Missed | ID False Alarms | OOD-All Missed | OOD False Alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Bayes_Ratio_1` | 0.5000 | 2/113 | 5.47% | 0/31 | 0 | 7/277 | 0 |
| `Bayes_Ratio_5` | 0.8333 | 0/113 | 2.62% | 0/31 | 2 | 0/277 | 11 |
| `Bayes_Ratio_10` | 0.9091 | 0/113 | 2.62% | 0/31 | 2 | 0/277 | 15 |
| `Bayes_Ratio_20` | 0.9524 | 0/113 | 2.62% | 0/31 | 2 | 0/277 | 16 |
| `Val_Zero_Missed_Safe` | 0.6600 | 0/113 | 2.62% | 0/31 | 0 | 1/277 | 2 |

---

## 3.11 Distribution-Free Locally-Weighted Split Conformal (`[29]`) & Romano CQR (`[30]`)

1. **Unweighted Split Conformal (`SplitConformalPredictor`, `conformal.py:137-260`, Theorem 2.2 of `[29]`):** Trains `split_base_model_` strictly on proper `train` ($N = 148$), computes absolute residuals $R_i = |y_i - \hat{\mu}(\mathbf{x}_i)|$ on disjoint `val` ($N_{\text{cal}} = 70$), and takes order statistic $k = \lceil (1 - 0.05)(70 + 1) \rceil = 68$ ($\hat{q} = R_{(68)}$), guaranteeing finite-sample marginal ID coverage $\ge 68/71 = 95.77\%$ (modulo mild post-selection dependence because `val` also selects hyperparameters).
2. **Locally-Weighted Split Conformal (`LocallyWeightedSplitConformalPredictor`, `conformal.py:263-552`, Sec. 5.2 / Remark 2.4 of `[29]`):** Computes mean Euclidean distance $\bar{d}_5(\mathbf{x})$ to the 5 nearest proper-training neighbors in train-standardized feature space, normalizes by the training median `train_dist_median_` (`0.9492`), and defines local scale:
   $$\hat{\sigma}(\mathbf{x}) = 1 + \gamma \cdot \frac{\bar{d}_5(\mathbf{x})}{\operatorname{median}_{\text{train}}(\bar{d}_5)},$$
   where $\gamma \ge 0$ is selected strictly on `train` OOF residuals via Laplace negative log-likelihood (`gamma_ = 2.0`). Normalized residuals $\tilde{R}_i = |y_i - \hat{\mu}(\mathbf{x}_i)| / \hat{\sigma}(\mathbf{x}_i)$ on disjoint `val` yield quantile $\hat{q}_{\text{LW}}$, and test intervals scale adaptively as $[\hat{\mu}(\mathbf{x}) \pm \hat{q}_{\text{LW}}\hat{\sigma}(\mathbf{x})]$—staying crisp on familiar ID events while automatically widening $+61.9\%$ under extreme `OOD-RES` domain shift!
3. **Conformalized Quantile Regression (`ConformalizedQuantileRegressor`, `conformal.py:555-734`, Theorem 1 of `[30]`):** Trains lower/upper quantile `HistGradientBoostingRegressor(loss="quantile")` models $\hat{q}_{0.025}, \hat{q}_{0.975}$ on proper `train` ($N = 148$), computes signed nonconformity scores $E_i = \max(\hat{q}_{0.025}(\mathbf{x}_i) - y_i,\ y_i - \hat{q}_{0.975}(\mathbf{x}_i))$ on disjoint `val` ($N_{\text{cal}} = 70$), and shifts both bounds by $Q_{0.95}(E)$. Because quantile tree forests have high variance on $N = 148$, GBDT CQR produces much wider bands (`0.3441 Hz` ID) than Locally-Weighted Split Conformal Ridge (`0.0208 Hz` ID).

---

## 3.12 Paired Sign-Flip Permutation Tests & Holm–Bonferroni FWER Control (`[31]`)

For every pairwise comparison between a reference model $A$ and baseline $B$ over $N$ paired scenarios (`statistical_tests.py:102-386`):
1. Compute per-scenario loss differences $d_i = L(y_i, \hat{y}_{A,i}) - L(y_i, \hat{y}_{B,i})$ ($L = |\cdot|$ for MAE; $L = (\cdot)^2$ for Brier) and observed mean difference $\bar{d}_{\text{obs}} = \frac{1}{N}\sum d_i$.
2. Draw $B = 2,000$ independent random sign vectors $\mathbf{s}^{(b)} \in \{-1, +1\}^N$ (`seed = 42`) and compute two-sided permutation $p$-value:
   $$p_{\text{raw}} = \frac{1 + \sum_{b=1}^{B} \mathbb{I}\big(|\bar{d}^{(b)}| \ge |\bar{d}_{\text{obs}}|\big)}{B + 1}.$$
3. Apply **Holm's (1979) step-down FWER adjustment (`[31]`)** across all $m$ simultaneous baseline comparisons in the family, alongside $2,000$-resample paired bootstrap 95% confidence intervals. Any $p_{\text{Holm}} \ge 0.05$ is explicitly reported as **not statistically significant (`n.s.`)**—and `tests/test_doc_consistency.py` enforces this programmatically across all rendered documents!

# Chapter 4 — Complete Code Walkthrough & Repository Architecture

This chapter turns the entire `pmu_fsa` repository from an intimidating folder of `286` tracked files into a crystal-clear, modular engineering map. For space and readability, this chapter explains the architecture, pipeline flow, entry points, provenance rules, and core files substantively; the **exhaustive tracked-file inventory** is generated live in **Appendix B**, and the **exhaustive AST-extracted API reference** of all **43 modules, 46 classes, 249 methods, and 246 functions** lives in **Appendix C**.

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
├── tests/                             # 314 automated tests (165 unit/integration + 149 5-tier E2E)
├── data/
│   ├── manifest.json                  # SHA-256 checksums for all 1,510 raw/processed files + 15/15 validator checks
│   ├── processed/                     # Committed 14-feature matrices (features.csv/.npz + w0.5/1.0/1.5/2.0 windows)
│   ├── raw/                           # (Gitignored) 750 observable PMU-only .npz waveforms
│   └── raw_sim/                       # (Gitignored) 750 internal rotor-state ODE .npz waveforms
├── models/                            # 23 serialized .joblib models + training_metrics.json & model_metadata.json
├── results/
│   ├── summary.json                   # SINGLE SOURCE OF TRUTH (SSOT) consumed by render_docs.py & tests
│   ├── tables/                        # 55 CSV + 52 Markdown empirical tables
│   ├── figures/                       # 17 dual high-DPI PNG + vector PDF publication figures
│   ├── dataset_quality_report.md      # Human-readable 15/15 Check audit report
│   └── evaluation_report.md           # Automated master benchmark report
├── docs/
│   ├── templates/                     # 4 Jinja-like {key} SSOT templates (README, Paper, Slides, Project Guide)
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
| `pmu_fsa.pipeline`, `provenance`, `quantize` | Parses `configs/default_50hz.yaml` into `ExperimentConfig`, fingerprints all `42` result-source files into `source_tree_sha256`, and quantizes generated floats for cross-OS reproducibility | Guarantees Windows, Linux, and macOS reproduce identical CSV hashes (`lineterminator="\n"`) and tree splits |

---

## 4.2 All 11 CLI Entry Points & End-to-End Pipeline Flow

Every experiment in this repository is executed through `scripts/`. Running the master orchestrator `scripts/run_all.py` chains Stages 1 through 7 in exact dependency order:

| Stage | CLI Script (`scripts/`) | Reads | Writes / Outputs | Typical Role |
|---:|---|---|---|---|
| **Master** | `run_all.py` | `configs/default_50hz.yaml` | Invokes all stages below in sequence | One-command full end-to-end reproduction (supports `--skip-simulation`, `--skip-reserve-study`, `--with-figures`) |
| **1** | `run_simulations.py` | `configs/default_50hz.yaml` | `data/raw/*.npz`, `data/raw_sim/*.npz`, `data/manifest.json`, `results/dataset_quality_report.md` | Simulates all 750 IEEE 39-bus contingencies in parallel (`--validate` runs all 15 checks) |
| **2** | `extract_features.py` | `data/raw/*.npz`, `data/manifest.json` | `data/processed/features*.{csv,npz}` (4 windows: `0.5, 1.0, 1.5, 2.0 s`) | Extracts strictly causal 14-feature tables with LF line endings and verifies Check 14 causality |
| **3** | `train_models.py` | `data/processed/features.csv` | `models/*.joblib` (23 files), `models/training_metrics.json`, `results/tables/nadir_regression.csv`, `security_classification.csv`, `hyperparameter_tuning.csv` | Runs matched `train -> val` tuning, refits on `train + val`, trains 5-fold OOF Platt & PAVA calibrators + conformal predictors |
| **4** | `run_reserve_study.py` | `configs/default_50hz.yaml`, `data/processed/` | `results/tables/reserve_adequacy_sweep.csv`, `reserve_adequacy_models.csv`, `rating_basis_sensitivity.csv` | Runs the 4-margin (`10%, 15%, 20%, Nameplate only`) crossover sweep (`3,000+` sims) + MVA-vs.-capability sensitivity |
| **5** | `evaluate_all.py` | `data/raw/`, `data/raw_sim/`, `data/processed/`, `models/` | Remaining ~45 CSV/MD tables in `results/tables/`, `results/evaluation_report.md` | Runs all 12 scientific benchmarks (Grouped CV, OOD, Noise, Delay, COI gap, Conformal, Thresholds, Stats, Ablations, Latency) |
| **6** | `generate_figures.py` | `results/tables/*.csv`, `results/summary.json`, `data/raw*` | `results/figures/fig01..fig17.{png,pdf}` | Renders all 17 dual PNG (300 DPI) + vector PDF publication figures |
| **7a** | `build_summary.py` | `results/tables/*.csv`, `data/manifest.json`, `models/training_metrics.json`, `tests/` | `results/summary.json` | Aggregates every empirical metric, CI, p-value, latency, and provenance hash into the Single Source of Truth |
| **7b** | `render_docs.py` | `results/summary.json`, `docs/templates/*.tmpl` | `README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, `scripts/generate_project_guide.py` | Substitutes all `2,418` `{{...}}` placeholders deterministically (`--check` fails CI if any doc drifts!) |
| **7c** | `build_pdfs.py` | Rendered Paper, Slides, and `generate_project_guide.py` | `docs/IEEE_BTP_Research_Paper.pdf`, `docs/BTP_Final_Presentation.pdf`, `BTP_Complete_Project_Guide.pdf` | Offline headless Chrome/Chromium PDF builder using `docs/vendor/{marked.min.js,tex-svg.js}` |
| **7d** | `generate_project_guide.py` | `results/figures/*.png` (rendered from `.tmpl`) | `BTP_Complete_Project_Guide.pdf` (compact 17-page executive project guide) | Complemented and expanded into a full zero-prerequisites textbook by `docs/learning_guide/` |

---

## 4.3 Configuration, Provenance (`source_tree_sha256`), Cross-OS Quantization & SSOT

A common failure in student ML projects is **silent drift**: someone edits a script, forgets to re-run one figure, and hand-types outdated numbers into the paper. `pmu_fsa` defeats silent drift with **four interlocking engineering mechanisms**:

1. **Validated YAML Configuration (`configs/default_50hz.yaml` $\to$ `ExperimentConfig` at `pipeline/run_experiments.py:103-191`):** Every key in `default_50hz.yaml` (including `train_ratio`, `val_ratio`, `test_ratio`, `model_type`, `calibration`, `manifest_file`, `dataset_report_file`) maps cleanly onto typed dataclass fields, and any misspelled or unknown YAML key emits an explicit `UserWarning` instead of being silently dropped.
2. **Content-Based Provenance (`src/pmu_fsa/provenance.py:22-81`):** `source_tree_sha256()` hashes the relative POSIX path and LF-normalized content of all **`42` result-source files** (`src/pmu_fsa/**/*.py`, `configs/*.yaml`, `requirements.lock`, and the 8 computation scripts in `scripts/`). Currently:
   ```text
   source_tree_sha256 = 120cb5b7477b70bb29dc9e260607b7627a7cdf334051d41c732e04c384163ffb
   ```
   Both `data/manifest.json` and `results/summary.json` record this hash, and `tests/test_provenance.py` recomputes it live! Because `docs/` (including `docs/learning_guide/`) and `tests/` are *excluded* from `RESULT_SOURCE_GLOBS`, editing documentation or tests never falsely invalidates verified simulation hashes.
3. **Cross-OS Determinism (`src/pmu_fsa/quantize.py:1-34` + `lineterminator="\n"`):** Different CPUs and BLAS/libm libraries differ in the 12th–15th decimal digit (`~1e-12`). Left unrounded, those tiny bits flip CART split thresholds across Windows/macOS/Linux! `quantize_feature()` rounds every feature once at creation to `9` decimals and `6` significant digits (`1e-6` relative — 1,000× finer than PMU noise), `quantize_target()` rounds nadir to `1e-9 Hz` and `t_nadir` to `0.1 ms`, and all 26 `.to_csv()` calls pass `lineterminator="\n"` so SHA-256 checksums in `data/manifest.json` match bit-for-bit on every OS!
4. **Single Source of Truth (`results/summary.json` $\to$ `scripts/render_docs.py`):** Four main project documents are never hand-edited directly—they are rendered from `docs/templates/*.tmpl` using `results/summary.json`, and `make check-docs` + `tests/test_doc_consistency.py` verify byte-for-byte sync and check that every empirical number and Holm significance claim matches `summary.json`!

---

## 4.4 Honest Separation of Canonical Source vs. Generated, Binary & Historical Artifacts

New contributors often ask: *"Which files should I edit, and which files are auto-generated outputs?"* Never guess—use this strict four-way classification:

| Artifact Class | Exact Repository Paths | Should You Hand-Edit? | How It Is Updated / Checked |
|---|---|---|---|
| **1. Canonical Source & Config** | `src/pmu_fsa/**/*.py`, `configs/default_50hz.yaml`, `scripts/*.py` (except `generate_project_guide.py`), `tests/**/*.py`, `docs/templates/*.tmpl`, `docs/references_verified.json`, `docs/learning_guide/*` | **YES** (carefully, with tests!) | Guarded by `pytest`, `source_tree_sha256`, and `render_docs.py --check` |
| **2. Generated Text / Data / Rendered Docs** | `data/manifest.json`, `data/processed/*.{csv,npz}`, `results/summary.json`, `results/tables/*`, `results/*.md`, `README.md`, `docs/IEEE_BTP_Research_Paper.md`, `docs/BTP_Final_Presentation.html`, `scripts/generate_project_guide.py` | **NO** — generated deterministically! | Re-generated by `run_all.py`, `build_summary.py`, and `render_docs.py` |
| **3. Generated Binary Artifacts** | `models/*.joblib` (23 pickles), `results/figures/fig*.{png,pdf}` (34 files), `docs/*.pdf`, `BTP_Complete_Project_Guide.pdf`, `docs/learning_guide/BTP_Complete_Learning_Guide.pdf`, gitignored `data/raw/*.npz` & `data/raw_sim/*.npz` | **NO** — binary outputs! | Re-generated by `train_models.py`, `generate_figures.py`, `build_pdfs.py`, and `build_learning_guide.py` |
| **4. Historical / Audit Trail & Vendored Assets** | `reports/*.md`, `reports/master_audit/*.md`, `docs/vendor/{marked.min.js,tex-svg.js}` | **DO NOT MODIFY** | Immutable engineering provenance & offline third-party JS libraries |

---

## 4.5 Substantive Walkthrough of Core Source, Config, and Test Files

Rather than dumping dry lists here (see **Appendix B** and **Appendix C** for complete catalogs), let us trace *how the key files actually work internally*:

1. **`src/pmu_fsa/simulation/dynamic_engine.py` (`1,325` lines):** The physics heart of the project. `build_ybus()` stamps all 46 branches (including off-nominal transformer taps `a` on the `from` side and $\pi$-model line charging susceptances `b/2`). `solve_power_flow()` executes vectorized Newton–Raphson with mismatch check `< 1e-11`. `DynamicSimulator.simulate()` runs pre-fault `[0, t0]`, switches to `_build_post_disturbance_kron()` (6-iter constant-$P$ active conductance loop with `max(|V|^2, 0.65)` floor), integrates post-fault `[t0, 10.0]` via `RK45` (`dense_output=True`), refines `(f_nadir, t_nadir)` with bounded Brent minimization, and returns cleanly separated simulator arrays + audit metadata.
2. **`src/pmu_fsa/simulation/dataset_validator.py` (`1,103` lines):** Implements all **15 automated quality checks**: file completeness, non-empty waveforms, uniform `dt`, zero NaN/Inf and strict channel separation (Check 4 asserting zero rotor keys in `data/raw/`), exact COI label agreement, zero duplicate IDs, MD5 partition-rule consistency and SHA-256 partition hashes (`scenario_ids_sha256`) with zero overlap, canonical 14-column schema, Check 14 strict pre-nadir causality across all 4 windows, and **Check 15** independent verification that applied `P_m` never exceeds `P_max(t)` or unit `S_mva` (or `sqrt(S^2 - Q0^2)` when `rating_basis=="capability"`), plus `saturated_scenario_count` and nadir arrest verification.
3. **`src/pmu_fsa/features/window_slicer.py` (`351` lines) & `extractor.py` (`1,047` lines):** `extract_causal_window()` slices indices where `t0 - 1e-6 <= timestamps <= t0 + T_obs + 1e-6`, raising or flagging non-causal windows when `strict_nadir=True` and `t_end >= t_nadir - 1e-6`. `FeatureExtractor` computes all 14 features purely from `pmu_sys_frequency`, `bus_frequencies`, and `voltage_angles`, wrapping every angle difference onto `[-180, 180)` deg before taking maxima so $179^\circ \to -179^\circ$ never looks like a $358^\circ$ spike!
4. **`src/pmu_fsa/models/calibrated_gb.py` (`928` lines) & `conformal.py` (`734` lines):** `CalibratedGBDTClassifier` (and its subclass `CalibratedRidgeClassifier`) encapsulates the entire regress-then-calibrate + uncertainty lifecycle: `base_regressor_` (refit on `train + val`), 5-fold stratified OOF `calibrator_` (Platt `LogisticRegression(C=1e3)` or pooled `_pava_isotonic()`), plus proper-train `split_base_model_` paired with disjoint-`val` `split_conformal_`, `lw_conformal_`, and `cqr_conformal_`.
5. **`src/pmu_fsa/evaluation/grouped_cv.py` (`776` lines) & `noise_stress.py` (`976` lines):** `GroupedCVEvaluator` orchestrates leak-free outer `GroupKFold` splits with strict nested inner-group hyperparameter selection for Ridge, Poly, CART, RF, GBDT, HGB, target-scaled MLP, and SVR. `MeasurementNoiseBenchmark` injects disjoint scenario-grouped Gaussian PMU noise across 5 trials (`0–20 mHz`), contrasting matched-noise Ridge (`RIDGE_NOISE_ALPHA_GRID` starting at `1e-4`) against clean-mismatched Ridge and verifying 5-pt vs. 26-pt OLS ROCOF variance suppression.
6. **`tests/test_provenance.py`, `tests/test_doc_consistency.py`, `tests/test_validator_mutations.py`, and `tests/test_objective1_fixes.py`:** Together with the remaining 18 test files, these act as an automated scientific referee—mutating individual scenarios to prove every validator check *can* fail, checking every single empirical number in the rendered docs traces to `summary.json`, and blocking regressions in grouped CV target scaling, Platt CLI honoring, and Check 15 enforcement!

> **[Quick Self-Check]** Suppose you edit a typo inside `docs/learning_guide/BTP_Complete_Learning_Guide.md` or add a new unit test in `tests/test_simulation.py`. Will `source_tree_sha256` change? What if you change `RIDGE_NOISE_ALPHA_GRID` in `src/pmu_fsa/evaluation/noise_stress.py`? *(Answer: Editing `docs/` or `tests/` leaves `source_tree_sha256` unchanged because neither is in `RESULT_SOURCE_GLOBS`; editing `src/pmu_fsa/evaluation/noise_stress.py` immediately changes `source_tree_sha256`, signaling that downstream results must be regenerated!)*

# Chapter 5 — Practical Operation, Testing, Debugging & Making Your First Contribution

Reading theory is only half the journey; true engineering mastery happens when you run the code yourself, inspect live binary artifacts, interpret test failures, and make clean modifications without breaking scientific reproducibility.

---

## 5.1 Exact Environment Setup & Reproduction Commands

### Clean Virtual Environment Setup (`requirements.lock`)

The verified benchmark was produced on **Python `3.9.6`**, **NumPy `2.0.2`**, **SciPy `1.13.1`**, **scikit-learn `1.6.1`**, **pandas `2.2.3`**, **Matplotlib `3.9.4`**, and **joblib `1.5.3`**. Always install from the pinned `requirements.lock` file inside an isolated virtual environment:

```bash
# 1. Clone and enter the repository
git clone https://github.com/btp-early-pmu-fsa/btp-early-pmu-fsa.git
cd btp-early-pmu-fsa

# 2. Create and activate an isolated virtual environment (macOS / Linux)
python3 -m venv .venv
source .venv/bin/activate
# (On Windows PowerShell use: .venv\Scripts\Activate.ps1)

# 3. Install exact locked dependency versions and editable package metadata
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.lock
python3 -m pip install -e . --no-deps
```

### One-Command Full Pipeline Reproduction

```bash
# Regenerates all 750 ODE simulations, 15 validation checks, 4 feature windows,
# 23 trained models, 4-margin reserve study, 55 CSV tables, 17 PNG/PDF figures,
# results/summary.json, and all 4 synchronized documents (~25-30 min on 6-core CPU)
PYTHONPATH=src .venv/bin/python3 scripts/run_all.py --config configs/default_50hz.yaml --with-figures
```

### Fast Per-Stage Reproduction Commands (When Iterating on One Subsystem)

You do *not* need to re-simulate all 750 contingencies every time you inspect or modify downstream ML, evaluation, figures, or documentation:

```bash
# Stage 1 only: Regenerate 750 raw/raw_sim waveforms + run all 15 validation checks
PYTHONPATH=src .venv/bin/python3 scripts/run_simulations.py --config configs/default_50hz.yaml --validate

# Stage 2 only: Re-extract strictly causal 14-feature tables across 0.5/1.0/1.5/2.0 s windows
PYTHONPATH=src .venv/bin/python3 scripts/extract_features.py --config configs/default_50hz.yaml

# Stage 3 only: Retrain all 10 regressors, 9 classifiers, Platt/PAVA calibrators & conformal models
PYTHONPATH=src .venv/bin/python3 scripts/train_models.py --config configs/default_50hz.yaml

# Stage 4 only: Re-run the 4-margin reserve-adequacy sweep (10%, 15%, 20%, Nameplate) + MVA vs capability
PYTHONPATH=src .venv/bin/python3 scripts/run_reserve_study.py --config configs/default_50hz.yaml

# Stage 5 only: Re-run all 12 evaluation benchmarks (Grouped CV, OOD, Noise, Delay, Latency, Stats...)
PYTHONPATH=src .venv/bin/python3 scripts/evaluate_all.py --config configs/default_50hz.yaml

# Stage 6 & 7: Rebuild summary.json, figures, synchronized docs, and offline PDFs
PYTHONPATH=src .venv/bin/python3 scripts/build_summary.py
PYTHONPATH=src .venv/bin/python3 scripts/generate_figures.py
PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py
PYTHONPATH=src .venv/bin/python3 scripts/build_pdfs.py

# Fast skip-simulation pipeline refresh (reuses existing data/raw* and reserve study)
PYTHONPATH=src .venv/bin/python3 scripts/run_all.py --skip-simulation --skip-reserve-study --with-figures

# Makefile shortcuts
make summary      # build_summary.py
make docs         # build_summary.py + render_docs.py
make check-docs   # verify byte-for-byte SSOT sync across all 4 rendered docs
make test         # run all 314 pytest tests
make pdfs         # rebuild Paper, Presentation & Project Guide PDFs offline
```

---

## 5.2 Hands-On Recipes: Inspecting `.npz`, `.csv`, `.json`, and `.joblib` Files

Never treat repository data or saved models as black boxes! Run these short, read-only inspection recipes directly from your terminal:

### Recipe 1 — Inspecting Raw PMU vs. Internal Simulator `.npz` Waveforms

```python
import numpy as np

pmu = np.load("data/raw/scen_gen35_loss650_ren20_ld100_000.npz", allow_pickle=True)
sim = np.load("data/raw_sim/scen_gen35_loss650_ren20_ld100_000.npz", allow_pickle=True)

print("PMU-only keys:", list(pmu.keys()))     # Notice: ZERO generator rotor states!
print("Sim-truth keys:", list(sim.keys()))    # Contains generator_deltas, coi_frequency...
meta = pmu["metadata"].item()
print("True nadir (Hz):", meta["ground_truth_nadir"], "@ t =", meta["ground_truth_t_nadir"])
print("PMU freq shape:", pmu["bus_frequencies"].shape)  # (501 timestamps, 39 buses)
```

### Recipe 2 — Inspecting `data/processed/features.csv` and `results/summary.json`

```python
import json, pandas as pd

df = pd.read_csv("data/processed/features.csv")
print(df["partition"].value_counts())         # ood_test: 480, train: 148, val: 70, test: 52
print(df.loc[df["scenario_id"] == "scen_gen35_loss650_ren20_ld100_000"].T)

with open("results/summary.json") as f:
    summary = json.load(f)
print("Provenance SHA-256:", summary["environment"]["source_tree_sha256"])
print("Ridge LOGO MAE (mHz):", summary["grouped_cv"]["logo"]["regression"]["linear"]["pooled_mae_mhz"])
```

### Recipe 3 — Loading a Saved `.joblib` Model & Running a Live Prediction

```python
import joblib, pandas as pd
from pmu_fsa.features.extractor import CANONICAL_FEATURE_NAMES

df = pd.read_csv("data/processed/features.csv")
row = df[df["scenario_id"] == "scen_gen35_loss650_ren20_ld100_000"]
X = row[CANONICAL_FEATURE_NAMES]

cal_ridge = joblib.load("models/calibrated_ridge_platt.joblib")
nadir_hat = float(cal_ridge.predict_nadir(X)[0])
p_secure = float(cal_ridge.predict_proba(X)[0, 1])
_, lo, hi = cal_ridge.lw_conformal_.predict_interval(X)

print(f"Predicted nadir = {nadir_hat:.4f} Hz | 95% LW-PI = [{lo[0]:.4f}, {hi[0]:.4f}] Hz")
print(f"P(Secure) = {p_secure:.3e} | Decision (tau=0.66): {'SECURE' if p_secure >= 0.66 else 'INSECURE ALARM'}")
```

---

## 5.3 Running & Understanding All 314 Automated Tests

The test suite comprises **`314` `pytest` cases** (**`165` unit/integration** across 12 files + **`149` five-tier E2E** across 9 files; some functions use `@pytest.mark.parametrize` to expand into multiple test cases):

```bash
# Run the complete verification suite (run solo/uncontended for crisp latency assertions)
PYTHONPATH=src .venv/bin/python3 -m pytest tests/ -q

# Fast targeted checks (< 5 seconds) after editing docs, configs, or provenance
PYTHONPATH=src .venv/bin/python3 -m pytest tests/test_provenance.py tests/test_doc_consistency.py tests/test_objective1_fixes.py -q
```

### Unit & Integration Test Files (`tests/test_*.py` — `165` Collected Cases)

| Test File | `def test_*` | What It Guarantees |
|---|---:|---|
| `tests/test_adversarial_sim_features.py` | 10 | Adversarial and numerical stress tests for 50 Hz simulation and 14-feature extraction. |
| `tests/test_benchmarks.py` | 16 | Tests for leak-free 50 Hz benchmarks, statistical tests, interpretability, and isolated CLIs. |
| `tests/test_doc_consistency.py` | 10 | Single-source-of-truth & documentation consistency tests. |
| `tests/test_feature_causality.py` | 19 | Causality, PMU-only anti-leakage, and analytical accuracy tests for the 14 canonical features. |
| `tests/test_methodology_fixes.py` | 11 | Unit and methodology-integrity tests for evaluation modules (noise, thresholds, grouped CV... |
| `tests/test_models.py` | 25 | Tests for 50 Hz nadir regressors, security classifiers, and probability calibration. |
| `tests/test_objective1_fixes.py` | 7 | Regression tests for scientific, evaluation, provenance, and configuration invariants. |
| `tests/test_pmu_recorder.py` | 7 | Tests for the 50 Hz IEEE C37.118 PMU measurement recorder and causal ROCOF. |
| `tests/test_provenance.py` | 4 | The shipped artifacts must have been produced by exactly the result-source files in this tree. |
| `tests/test_quantize.py` | 2 | Features and labels are rounded where they are created, so results match across operating sy... |
| `tests/test_simulation.py` | 20 | Tests for the 50 Hz IEEE 39-bus dynamic simulator, renewables, and dataset validator. |
| `tests/test_validator_mutations.py` | 3 | Every dataset-validator check must be able to fail. |

### Five-Tier End-to-End Test Suite (`tests/e2e/` — `149` Collected Cases)

| E2E Test File | `def test_*` | Tier Scope & Coverage |
|---|---:|---|
| `tests/e2e/test_tier1_r1_simulation.py` | 12 | End-to-end Tier 1 tests for 50 Hz IEEE 39-bus simulation, renewables, PMU recording, and dat... |
| `tests/e2e/test_tier1_r2_features.py` | 11 | End-to-end Tier 1 tests for 50 Hz causal PMU windowing and 14-column feature extraction. |
| `tests/e2e/test_tier1_r3_models.py` | 5 | End-to-end Tier 1 tests for 50 Hz nadir regressors, security classifiers, and calibration. |
| `tests/e2e/test_tier1_r4_benchmarks.py` | 7 | End-to-end Tier 1 tests for unsmoothed 50 Hz evaluation benchmarks, latency, interpretabilit... |
| `tests/e2e/test_tier2_boundaries.py` | 74 | Boundary and edge-case E2E tests across 50 Hz simulation, features, models, benchmarks, and... |
| `tests/e2e/test_tier3_combinations.py` | 13 | Cross-module E2E integration tests across 50 Hz simulation, 14-column features, models, and... |
| `tests/e2e/test_tier4_scenarios.py` | 10 | End-to-end 50 Hz disturbance and grid security assessment scenario tests (Tier 4). |
| `tests/e2e/test_tier5_adversarial_models_eval.py` | 7 | Stress and numerical edge-case E2E tests for 50 Hz models, calibration, benchmarks, and isol... |
| `tests/e2e/test_tier5_adversarial_sim_features.py` | 10 | Stress and numerical edge-case E2E tests for 50 Hz simulation and 14-column feature extraction. |

---

## 5.4 Debugging 7 Common Pitfalls & Safely Modifying Code

Here are the 7 most common pitfalls beginners (and even experienced engineers!) encounter in this codebase—along with the exact root cause and fix:

| # | Symptom / Failure | Root Cause | Clean Fix |
|---:|---|---|---|
| **1** | `ModuleNotFoundError: No module named 'pmu_fsa'` | Running `python scripts/...` without `PYTHONPATH=src` or without editable install | Prefix commands with `PYTHONPATH=src` or run `pip install -e . --no-deps` |
| **2** | `test_provenance.py` fails after editing `src/` | `source_tree_sha256` changed because a result-source file was modified without refreshing `manifest.json` and `summary.json` | Re-run affected pipeline stages + `scripts/build_summary.py` (or `run_all.py`) |
| **3** | `make check-docs` fails with diff in `README.md` or Paper | Someone hand-edited a rendered document instead of its template in `docs/templates/*.tmpl` | Always edit `docs/templates/*.tmpl`, then run `scripts/render_docs.py`! |
| **4** | `MLPRegressor` blows up (`> 50 mHz` MAE) in a custom experiment | Fitting raw `MLPRegressor` directly on unscaled $y \approx 49.5\text{ Hz}$ instead of canonical `MLPNadirRegressor` (`TransformedTargetRegressor`) | Always instantiate via `get_nadir_regressor("mlp")` or wrap in `TransformedTargetRegressor(StandardScaler())` |
| **5** | Stale local `data/raw/` files poison re-runs after switching branches | `data/raw/` and `data/raw_sim/` are gitignored, so old `.npz` files persist across `git checkout` | Delete `data/raw data/raw_sim` before regenerating when switching simulation configs |
| **6** | Inflated latency numbers (`> 10 ms`) when running `evaluate_all.py` | Background CPU contention (e.g. parallel pytest or video encoding) stalled Python's user-space benchmark loop | Run latency profiling and `evaluate_all.py` on an **uncontended** machine |
| **7** | CSV SHA-256 mismatch between Windows and macOS/Linux | Calling `df.to_csv(path)` without `lineterminator="\n"` writes CRLF on Windows | Always pass `lineterminator="\n"` on every CSV export (matching `.gitattributes`) |

---

## 5.5 Step-by-Step Guide: Making Your First Meaningful Contribution

Suppose you want to add a **15th experimental feature** or a **new operational stress sweep** (say, testing $10\%$ random PMU packet loss) cleanly like a senior contributor:

1. **Create a clean feature branch** so `master-audit` / `main` stays untouched:
   `git checkout -b feat/pmu-packet-dropout-study`
2. **Respect strict causality & channel isolation:** Read *only* from `data/raw/*.npz` (never `data/raw_sim/` or `metadata` truth keys!) and slice strictly on `[t0, t0 + T_obs]`. Use `quantize_feature()` on any newly computed feature.
3. **Add a clean module & unit test FIRST:** For example, add `src/pmu_fsa/evaluation/packet_dropout.py` and write `tests/test_packet_dropout.py` asserting (a) deterministic seeded dropout masks, (b) graceful handling without NaN crashes, and (c) zero test-set leakage.
4. **Wire into `scripts/evaluate_all.py` and `scripts/build_summary.py`** using `lineterminator="\n"` on CSV exports, then add placeholders to `docs/templates/*.tmpl` if reporting new numbers in the rendered docs.
5. **Run the complete verification checklist before committing:**
   ```bash
   PYTHONPATH=src .venv/bin/python3 scripts/build_summary.py
   PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py --check
   PYTHONPATH=src .venv/bin/python3 -m pytest tests/ -q
   ```
   When all tests pass and `render_docs.py --check` exits `0`, your contribution is scientifically verified, reproducible, and ready for review!

> **[Quick Self-Check]** Why must you NEVER edit `README.md` or `docs/IEEE_BTP_Research_Paper.md` directly to fix a typo in an empirical metric? *(Answer: Both are auto-rendered from `docs/templates/*.tmpl` + `results/summary.json`; direct edits fail `make check-docs` and `tests/test_doc_consistency.py`, and will be overwritten on the next `render_docs.py` run!)*

# Chapter 6 — Complete Experimental Results & Honest Interpretation

Every empirical result in this chapter is pulled live from `results/summary.json` and `results/tables/*.csv` at commit **`91f097c`**. More importantly, we explain **all 17 publication figures (`fig01`–`fig17`)**—explicitly stating for every figure its **axes & units**, **exact generation path**, **verified findings**, and **what that figure CANNOT establish**.

---

## 6.1 Benchmark Topology, Dynamic Physics, Causal Windows & Features (`fig01`–`fig04`)

- **`fig01_system_and_architecture.png`** *(embedded in Figure 1.1)* — **Generation Path:** `scripts/generate_figures.py:plot_fig01_system_and_architecture` from `ieee39_data.py` topology constants. **Axes/Panels:** (a) 39-bus 3-area schematic showing tie-lines and sparse 13-bus PMU subset; (b) 5-stage causal pipeline flow. **Cannot Establish:** Does not represent geographic distances of an actual utility grid or physical telecom routing delays.

![Simulated 50 Hz generation-loss and renewable-inertia trajectories](../../results/figures/fig02_generation_loss_response.png)
*Figure 6.1 (`fig02_generation_loss_response.png` — `plot_fig02_generation_loss_response` from `data/raw_sim/*.npz` & `data/raw/*.npz`): **Axes & Units:** Time $t$ (s) vs. frequency (Hz). **Verified Findings:** Shows (a) complete vs. partial outage scaling ($100\%, 70\%, 40\%$), (b) RES inertia displacement ($10\% \to 50\%$) plunging across the `49.50 Hz` CERC floor, and (c) 3-area inter-area swings vs. true COI and bus-count PMU frequency (`3.17 mHz` mean RMSE across 750 runs). **Cannot Establish:** Does not show multi-second reheat steam-turbine phase lag (`TGOV1`/`IEEEG1`) or converter fault ride-through transients.*

![Causal observation window and dataset-wide pre-nadir lead time](../../results/figures/fig03_causal_window_illustration.png)
*Figure 6.2 (`fig03_causal_window_illustration.png` — `plot_fig03_causal_window_illustration` from `data/raw/` & `data/processed/features*.csv`): **Axes & Units:** Time $t$ (s) vs. frequency (Hz) & 5-pt OLS ROCOF (Hz/s); lead time $t_{\text{lead}}$ (s) histogram. **Verified Findings:** Proves `750/750` (`100.0%`) strict pre-nadir causality at $T_{\text{obs}} = 1.0\text{ s}$ with `1.29 s` mean (`0.94 s` min) lead time, whereas $T_{\text{obs}} = 2.0\text{ s}$ incurs `1` non-causal exclusion (`t_lead_min = -0.06 s`). **Cannot Establish:** Uses oracle $t_0 = 1.0\text{ s}$ onset; practical event-trigger latency is tested separately in `fig17`.*

![PMU feature distributions and 14-feature Spearman correlation matrix](../../results/figures/fig04_pmu_and_feature_distributions.png)
*Figure 6.3 (`fig04_pmu_and_feature_distributions.png` — `plot_fig04_pmu_and_feature_distributions` from `data/processed/features.csv`): **Axes & Units:** Feature distributions (Hz, Hz/s, $\text{Hz}\cdot\text{s}$, deg) stratified by Secure vs. Insecure + $14 \times 14$ Spearman rank correlation heatmap on `train`. **Verified Findings:** Reveals strong physical collinearity among `freq_drop_end`, `freq_drop_max`, `freq_dev_integral`, and `rocof_mean`—explaining both Ridge's low clean error and why clean-trained tiny-$\alpha$ Ridge must be matched-noise trained under PMU noise (`fig11`). **Cannot Establish:** Correlation does not prove causal sufficiency under unseen $N-2$ line faults or load rejections.*

---

## 6.2 Primary Nested Grouped CV (`fig16`) & Held-Out ID / OOD Regression (`fig05`, `fig06`, `fig10`, `fig14`)

> **[Verified Project Result]** **Primary Generalization — Strict Nested Grouped Cross-Validation Across All $N = 270$ ID Scenarios (`results/tables/grouped_cv_summary.csv`, `T_obs = 1.0 s`)**:

| Regressor | LOGO Pooled MAE (mHz) | LOGO Worst Fold (mHz) | LOGO <i>R</i><sup>2</sup> | LOLO Pooled / Worst (mHz) | LORO Pooled / Worst (mHz) |
|---|---:|---|---:|---:|---:|
| **Ridge Linear** | 4.3 | 14.4 (`gen_38`) | 0.9993 | 4.4 / 6.2 | 3.3 / 4.2 |
| Poly Swing Surrogate | 5.0 | 10.8 (`gen_38`) | 0.9992 | 5.6 / 8.2 | 3.7 / 4.3 |
| MLP Regressor (target-scaled) | 6.8 | 15.7 (`gen_38`) | 0.9986 | 11.9 / 19.0 | 3.3 / 3.9 |
| Gradient Boosting (GBDT) | 11.6 | 42.8 (`gen_30`) | 0.9909 | 22.4 / 43.2 | 8.5 / 11.9 |
| Random Forest | 13.0 | 45.5 (`gen_30`) | 0.9881 | 26.9 / 55.6 | 10.0 / 14.6 |
| HistGradientBoosting (sklearn) | 14.4 | 48.1 (`gen_30`) | 0.9834 | 30.2 / 51.5 | 12.2 / 17.1 |
| Decision Tree (CART) | 14.6 | 45.2 (`gen_30`) | 0.9863 | 26.7 / 42.0 | 12.1 / 14.6 |
| SVR (RBF) | 19.6 | 73.5 (`gen_39`) | 0.9731 | 59.1 / 141.5 | 9.3 / 20.4 |
| Physics SFR (Zero-Fit) | 109.5 | 257.4 (`gen_39`) | 0.7080 | 109.5 / 144.0 | 109.5 / 127.7 |

![Primary nested grouped cross-validation across LOGO, LOLO, and LORO](../../results/figures/fig16_grouped_cv_generalization.png)
*Figure 6.4 (`fig16_grouped_cv_generalization.png` — `plot_fig16_grouped_cv_generalization` from `grouped_cv_summary.csv` & `grouped_cv_folds.csv`): **Axes & Units:** Regressor / held-out bus vs. MAE (mHz) and classification Brier score. **Verified Findings:** **Ridge leads every grouped transfer axis** (`4.3` / `4.4` / `3.3 mHz`). Properly target-scaled **MLP** (`MLPNadirRegressor` via `TransformedTargetRegressor`) generalizes smoothly (`6.8` / `11.9` / `3.3 mHz`, clearly beating every tree ensemble `11.6–30.2 mHz`!), completely refuting any notion of an inherent "MLP collapse"—yet still trails Ridge on worst-fold transfer (`15.7` vs. `14.4 mHz`) and carries non-convex cross-OS L-BFGS sensitivity. **Cannot Establish:** Grouped CV covers the $270$ ID contingencies ($\text{RES} \le 30\%$, $\lambda \ge 0.90\times$); domain extrapolation to $40\text{–}50\%$ RES is tested separately in OOD (`fig10`).*

> **[Verified Project Result]** **Secondary Held-Out ID ($N = 52$) & Unseen OOD-All ($N = 480$) Regression With Holm-Adjusted Paired Permutation Tests vs. Ridge (`nadir_regression.csv`, `ood_model_comparison.csv`, `statistical_tests_regression_*.csv`)**:

| Regressor | Val MAE (mHz) | ID MAE (mHz) | ID 95% CI (Hz) | ID <i>R</i><sup>2</sup> | ID <i>p</i><sub>Holm</sub> vs. Ridge | OOD-All MAE (mHz) | OOD <i>p</i><sub>Holm</sub> vs. Ridge |
|---|---:|---:|---|---:|---:|---:|---:|
| **Ridge Linear** | 3.6 | 3.0 | [0.0022, 0.0037] | 0.9998 | — | 5.6 | — |
| MLP Regressor | 2.7 | 2.7 | [0.0021, 0.0034] | 0.9998 | 0.5243 (n.s.) | 7.0 | **0.0018** |
| Poly Swing Surrogate | 3.7 | 4.2 | [0.0032, 0.0053] | 0.9995 | **0.0318** | 5.2 | **0.0168** |
| SVR (RBF) | 10.8 | 4.0 | [0.0025, 0.0061] | 0.9990 | 0.4335 (n.s.) | 48.2 | **0.0018** |
| Gradient Boosting (GBDT) | 9.3 | 7.9 | [0.0059, 0.0105] | 0.9978 | **0.0018** | 17.2 | **0.0018** |
| Random Forest | 10.8 | 8.7 | [0.0063, 0.0116] | 0.9973 | **0.0018** | 20.7 | **0.0018** |
| HistGradientBoosting (sklearn) | 14.0 | 9.0 | [0.0070, 0.0111] | 0.9978 | **0.0018** | 24.5 | **0.0018** |
| Decision Tree (CART) | 15.3 | 13.0 | [0.0093, 0.0183] | 0.9930 | **0.0018** | 25.3 | **0.0018** |
| Physics SFR (Zero-Fit) | 111.7 | 124.5 | [0.1030, 0.1501] | 0.6311 | **0.0018** | 116.7 | **0.0018** |
| Constant Mean Baseline | 232.1 | 210.6 | [0.1761, 0.2517] | -0.0116 | **0.0018** | 275.2 | **0.0018** |

![Held-out ID and OOD nadir parity and residual diagnostics](../../results/figures/fig05_nadir_parity_and_residuals.png)
*Figure 6.5 (`fig05_nadir_parity_and_residuals.png` — `plot_fig05_nadir_parity_and_residuals` from `models/gbdt.joblib` & `features.csv`): **Axes & Units:** True vs. predicted nadir (Hz) and residuals $\hat{f} - f_{\text{true}}$ (Hz). **Verified Findings:** Visually exposes GBDT's **leaf-floor clipping** under `OOD-RES`: when true nadirs drop below the minimum training leaf (`48.7016 Hz`) down to `48.1983 Hz`, GBDT systematically over-predicts (positive residual tail up to `+0.3 Hz`), driving `OOD-RES` MAE to `26.8 mHz`! **Cannot Establish:** Illustrates GBDT's residual pattern rather than Ridge's smooth extrapolation (compared directly in Table above and `fig06`/`fig16`).*

![Regressor benchmark comparison with paired bootstrap 95% confidence intervals](../../results/figures/fig06_regression_model_comparison.png)
*Figure 6.6 (`fig06_regression_model_comparison.png` — `plot_fig06_regression_model_comparison` from `nadir_regression.csv`): **Axes & Units:** Regressor vs. ID test MAE, RMSE, P95 $|e|$ (Hz/mHz) with $2,000$-resample bootstrap 95% CIs. **Verified Findings:** Smooth parametric/neural learners (`MLP 2.7`, `Ridge 3.0`, `SVR 4.0`, `Poly Swing 4.2 mHz`) cluster well below all tree ensembles (`7.9–13.0 mHz`) and Zero-Fit Physics SFR (`124.5 mHz`). Note that on ID test, MLP vs. Ridge (`p_Holm = 0.5243`) and SVR vs. Ridge (`p_Holm = 0.4335`) are **not statistically significant**. **Cannot Establish:** ID `test` ($N=52$) has `80.8%` adjacent-load grid overlap with `train + val`, so ID ranking alone cannot establish OOD transfer (where SVR degrades to `48.2 mHz` and Ridge beats MLP `5.6` vs. `7.0 mHz`, `p_Holm = 0.0018`).*

![OOD generalization and conformal prediction interval comparison](../../results/figures/fig10_ood_generalization.png)
*Figure 6.7 (`fig10_ood_generalization.png` — `plot_fig10_ood_generalization` from `ood_regime_breakdown.csv` & `uncertainty_coverage.csv`): **Axes & Units:** Regime (`ID`, `OOD-RES`, `OOD-Load`, `OOD-Combined`) vs. GBDT MAE/P95 (mHz), $F_1$/FNR, Brier/ECE, and 95% conformal width (Hz) labeled with empirical coverage (%). **Verified Findings:** Panel (d) proves that **Locally-Weighted Split Conformal Ridge** achieves **`0.0208 Hz` ID width (`96.2%` coverage)** and adapts **`+18.3%`** automatically to **`0.0246 Hz` OOD-All (`91.5%` coverage)**—over $14\times$ sharper than GBDT CQR (`0.3441 / 0.3597 Hz`). **Cannot Establish:** Finite-sample conformal coverage guarantees (`95.77%`) hold rigorously under exchangeability (ID); under covariate shift (`OOD-RES`), empirical coverage dips modestly to `90.0%` as expected theoretically.*

---

## 6.3 Physical Reserve-Adequacy 4-Margin Crossover & MVA-vs.-Capability Sensitivity (`fig15`)

![Physical regime crossover between 20% and 10% spinning reserve](diagrams/linear_vs_saturation_crossover.svg)
*Figure 6.8: Conceptual physical mechanism behind our 4-margin reserve-adequacy sweep (live metrics from `results/summary.json`).*

> **[Verified Project Result]** **Reserve-Adequacy 4-Margin Crossover Sweep ($N = 750$ per Margin, MAE in mHz, `results/tables/reserve_adequacy_models.csv`)**:

| Reserve Margin | Sat. / Non-Arrest | Min Nadir (Hz) | Ridge ID / OOD | GBDT ID / OOD | RF ID / OOD | HGB ID / OOD | MLP ID / OOD | Ridge / GBDT ID Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **10% (Starved)** | 564 / 95 | 45.3096 | 108.6 / 167.8 | 43.2 / 147.0 | 36.4 / 158.7 | 37.9 / 158.1 | 83.0 / 188.5 | **2.51×** |
| 15% (Borderline) | 404 / 8 | 47.4263 | 3.3 / 17.8 | 8.0 / 28.5 | 8.6 / 31.8 | 8.8 / 35.9 | 3.7 / 17.4 | **0.41×** |
| **20% (Primary)** | 272 / 0 | 48.1983 | 3.0 / 5.6 | 7.9 / 17.2 | 8.7 / 20.7 | 9.0 / 24.5 | 3.5 / 6.5 | **0.38×** |
| Nameplate only | 92 / 0 | 48.1983 | 3.0 / 5.0 | 7.7 / 16.6 | 8.7 / 19.9 | 8.9 / 23.9 | 2.8 / 5.4 | **0.39×** |

![Reserve-adequacy sweep regime crossover](../../results/figures/fig15_reserve_adequacy_sweep.png)
*Figure 6.9 (`fig15_reserve_adequacy_sweep.png` — `plot_fig15_reserve_adequacy_sweep` from `reserve_adequacy_sweep.csv` & `reserve_adequacy_models.csv`): **Axes & Units:** Spinning-reserve margin (`10%`, `15%`, `20%`, `Nameplate only`) vs. ID/OOD MAE (mHz) and saturation/non-arresting counts. **Verified Findings:** At **`20%`** and **`Nameplate only`** (`92` nameplate-clipped scenarios, NOT zero!), smooth near-affine dynamics let Ridge dominate (`0.38×`–`0.39×` of GBDT MAE). Dropping reserve to **`10%`** (below Bus 39's `16.1%` largest-unit share) saturates **`564/750`** scenarios with **`95` non-arresting** (nadirs down to `45.3096 Hz`), shattering linear superposition: **RF (`36.4`), HGB (`37.9`), and GBDT (`43.2 mHz`)** decisively overtake **Ridge (`108.6 mHz`, `2.51×` reversal)**! (Also note the MVA-vs.-MW capability sensitivity from Section 3.4: enforcing $\sqrt{S^2 - Q_0^2}$ at $20\%$ margin raises saturation `272 -> 351` and introduces `17` non-arresting contingencies exclusively at `1.10×` load.) **Cannot Establish:** Shows crossover under uniform reserve scaling; heterogeneous plant-by-plant reserves or steam-reheat deadbands may shift the exact saturation threshold.*

---

## 6.4 Regress-Then-Calibrate Classification, Reliability, OOF-Locked $\tau = 0.66$ & Conformal UQ (`fig07`, `fig08`)

> **[Verified Project Result]** **All 9 Classifiers on Held-Out ID Test ($N = 52$, Default $\tau = 0.50$, `results/tables/security_classification.csv`)**:

| Classifier | Val Brier | Test Brier | Test ECE | Test <i>F</i><sub>1</sub> | Missed Insecure (ID) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0078 | 0.0219 | 0.0238 | 0.9767 | 1/31 |
| Decision Tree | 0.0063 | 0.0192 | 0.0192 | 0.9767 | 1/31 |
| Random Forest | 0.0084 | 0.0077 | 0.0228 | 0.9767 | 1/31 |
| Uncalibrated GBDT | 0.0138 | 0.0191 | 0.0196 | 0.9767 | 1/31 |
| HistGradientBoosting (sklearn) | 0.0143 | 0.0106 | 0.0063 | 0.9767 | 1/31 |
| Proposed Calibrated GBDT (Platt) | 0.0058 | 0.0156 | 0.0282 | 0.9767 | 1/31 |
| Proposed Calibrated GBDT (Isotonic) | 0.0036 | 0.0145 | 0.0161 | 0.9767 | 1/31 |
| Calibrated Ridge (Platt) | 0.0048 | 0.0069 | 0.0291 | 1.0000 | 0/31 |
| Calibrated Ridge (Isotonic) | 0.0047 | 0.0000 | 0.0000 | 1.0000 | 0/31 |

- **Operational Safety Takeaway (Platt vs. Isotonic):** While `Calibrated Ridge (Isotonic)` gets `0.0000` test Brier on `N = 52`, that reflects exact 0/1 hard step saturation on 6 PAVA knots—not infinite certainty! **`Calibrated Ridge (Platt)`** (`Test Brier = 0.0069`, OOD Brier `0.0105`) never outputs reckless `0.0` or `1.0` probabilities and, with its OOF-locked safety threshold **`tau = 0.66`** (`Clopper–Pearson 95% upper FNR <= 2.62%`), achieves **`0/31` ID missed (`0` false alarms)** and **`1/277` OOD missed (`2` false alarms)**!

> **[Verified Project Result]** **Distribution-Free 95% Prediction Intervals ($N_{\text{cal}} = 70$, `results/tables/uncertainty_coverage.csv`)**:

| Conformal Method | ID Width (Hz) | ID Cov. | OOD-All Width (&Delta; vs ID) | OOD-All Cov. | OOD-RES Width (Cov.) |
|---|---:|---:|---:|---:|---:|
| **LW-Split Conformal Ridge** | 0.0208 | 96.2% | 0.0246 (+18.3%) | 91.5% | 0.0336 (90.0%) |
| Unweighted Split Conformal Ridge | 0.0248 | 100.0% | 0.0248 (+0.0%) | 88.1% | 0.0248 (82.2%) |
| LW-Split Conformal GBDT | 0.0670 | 100.0% | 0.0793 (+18.3%) | 92.7% | 0.1085 (89.4%) |
| Unweighted Split Conformal GBDT | 0.1084 | 100.0% | 0.1084 (+0.0%) | 93.8% | 0.1084 (88.3%) |
| GBDT CQR (Romano et al.) | 0.3441 | 96.2% | 0.3597 (+4.5%) | 92.3% | 0.4014 (87.2%) |

![Classification confusion matrix and all-classifier safety comparison](../../results/figures/fig07_classification_and_safety.png)
*Figure 6.10 (`fig07_classification_and_safety.png` — `plot_fig07_classification_and_safety` from `security_classification.csv`): **Axes & Units:** Confusion counts ($N=52$) and $F_1$ / PR-AUC / missed-insecure count across all 9 classifiers at $\tau = 0.50$. **Verified Findings:** Both `Calibrated Ridge` variants reach `F1 = 1.0000` and `0/31` missed insecure on ID test, ahead of direct binary classifiers (which discard continuous nadir margin). **Cannot Establish:** On $N=52$ alone (`31` insecure), zero misses only bounds true ID FNR below `9.2%` at 95% confidence—which is why we also evaluate OOF (`N_OOF=218`) and `OOD-All` (`N=480`).*

![Calibration curves, 10-bin reliability diagrams with bin counts, and Brier/ECE](../../results/figures/fig08_calibration_reliability.png)
*Figure 6.11 (`fig08_calibration_reliability.png` — `plot_fig08_calibration_reliability` from `reliability_bins.csv` & `calibration_comparison.csv`): **Axes & Units:** Predicted nadir (Hz) $\to$ calibrated probability; predicted vs. empirical security rate across 10 bins with log-scale per-bin sample counts; Val vs. ID Test Brier & ECE. **Verified Findings:** Demonstrates sharp smooth Platt sigmoid crossing near `49.50 Hz`, highlights why most contingencies fall cleanly into the `0.0–0.1` and `0.9–1.0` bins (making single-sample MCE noisy and intentionally omitted from headline tables!), and verifies strong calibration across `N=532` held-out events. **Cannot Establish:** Does not demonstrate calibration stability under unmodeled structural faults (e.g., $N-2$ line outages).*

---

## 6.5 Matched vs. Clean-Mismatched PMU Noise (`fig11`) & Detection Delay (`fig17`)

> **[Verified Project Result]** **Unconfounded PMU Noise Stress Study (5 Independent Trials, Mean $\pm$ SD in mHz, `results/tables/measurement_noise_matched.csv`)**:

| Noise &sigma;<sub><i>f</i></sub> | Matched Ridge ID / OOD | Clean-Mismatched Ridge ID / OOD | Matched GBDT ID / OOD | Matched Ridge OOD Platt Brier / <i>F</i><sub>1</sub> |
|---:|---|---|---|---|
| 0 mHz | 3.0±0.0 / 5.6±0.0 | 3.0±0.0 / 5.6±0.0 | 7.9±0.0 / 17.2±0.0 | 0.0105 / 0.9831 |
| **5 mHz** | 3.5±0.2 / 5.2±0.1 | 61.3±7.9 / 56.5±1.1 | 7.6±0.3 / 17.0±0.1 | 0.0101 / 0.9826 |
| 10 mHz | 3.8±0.3 / 5.0±0.1 | 120.9±5.4 / 120.5±4.0 | 7.8±0.2 / 16.0±0.1 | 0.0097 / 0.9893 |
| **20 mHz** | 4.6±0.3 / 5.0±0.0 | 262.0±17.9 / 259.2±5.0 | 6.5±0.5 / 15.7±0.1 | 0.0102 / 0.9845 |

![Matched-noise vs clean-mismatched PMU noise robustness](../../results/figures/fig11_pmu_noise_robustness.png)
*Figure 6.12 (`fig11_pmu_noise_robustness.png` — `plot_fig11_pmu_noise_robustness` from `measurement_noise_matched.csv`): **Axes & Units:** Gaussian PMU frequency noise $\sigma_f$ (`0–20 mHz`, where $\sigma_f = 5\text{ mHz}$ equals the IEEE C37.118 max absolute FE bound—a stricter stochastic stress test since $\sim 31.8\%$ of samples exceed `5 mHz`) vs. ID/OOD MAE (mHz) and OOD Brier. **Verified Findings:** Clean-trained Ridge (`alpha=1e-4`) blows up to **`61.3 mHz` (`5 mHz`)** and **`262.0 mHz` (`20 mHz`)** due to collinearity amplification; **Matched-Noise Ridge** increases regularization automatically, cutting `20 mHz` error by **`57.0×` ID / `51.8×` OOD** down to **`3.5` / `4.6 mHz`**, beating Matched-Noise GBDT at every noise level! **Cannot Establish:** Additive i.i.d. Gaussian noise does not emulate correlated CT/PT saturation, GPS spoofing, or bursty multi-frame PDC dropouts (`[11]`).*

![Disturbance detection-delay and pre-event baseline sensitivity](../../results/figures/fig17_detection_delay_sweep.png)
*Figure 6.13 (`fig17_detection_delay_sweep.png` — `plot_fig17_detection_delay_sweep` from `detection_delay_sweep.csv`): **Axes & Units:** Detection delay $\delta_{\text{det}} \in [0, 200]\text{ ms}$ vs. clean ID/OOD MAE (mHz), 5-mHz OOD Brier/$F_1$, and remaining lead time (s). **Verified Findings:** Zero causal exclusions across all 750 scenarios up to `200 ms` delay (`min lead = 0.8727 s` ID / `0.7400 s` OOD). However, evaluating a $0$-delay-trained Ridge model on $200\text{ ms}$-shifted windows suffers severe train/serve misalignment (**`272.4 mHz` ID**, missing `26/31` ID and `141/277` OOD; `1 s` pre-event baseline helps to **`164.1 mHz`** / `17` ID / `74` OOD, still unsafe!). **Retraining Calibrated Ridge (Platt) on delay-augmented windows (`0–200 ms`) solves the mismatch completely:** at `200 ms` delay, MAE plunges to **`4.2 mHz` ID / `5.2 mHz` OOD** with just **`1` ID / `5` OOD missed** (`9.2` / `10.6 mHz` at `5 mHz` noise), at a small zero-delay trade-off (`5.5` vs. `3.0 mHz` ID). **Cannot Establish:** Assumes an upstream event trigger fires within `200 ms`; designing and validating a false-alarm-free real-grid trigger under ambient fluctuations remains a deployment prerequisite (Chapter 8).*

---

## 6.6 Windows (`fig09`), Interpretability/Sparse/25-fps (`fig12`), Latency & Stats (`fig13`, `fig14`)

> **[Verified Project Result]** **Observation Window Trade-Off Under Uniform `train+val` (`N = 218`) Fitting (`window_sensitivity*.csv`)**:

| Window <i>T</i><sub>obs</sub> | Causal / 750 | Mean / Min Lead (s) | Ridge ID / OOD MAE (mHz) | Ridge ID <i>F</i><sub>1</sub> (Brier) | GBDT ID / OOD MAE (mHz) |
|---|---:|---:|---:|---:|---:|
| 0.5 s | 750/750 (100.00%) | 1.79 / 1.44 | 5.9 / 9.1 | 1.0000 (0.0050) | 11.1 / 19.6 |
| **1.0 s (Primary)** | 750/750 (100.00%) | 1.29 / 0.94 | 3.0 / 5.6 | 1.0000 (0.0069) | 7.9 / 17.2 |
| 1.5 s | 750/750 (100.00%) | 0.79 / 0.44 | 2.9 / 4.3 | 0.9767 (0.0112) | 5.3 / 15.4 |
| 2.0 s | 749/750 (99.87%) | 0.29 / -0.06 | 2.2 / 3.9 | 0.9767 (0.0104) | 5.9 / 15.6 |

![Observation-window sensitivity trade-off across 0.5 to 2.0 s](../../results/figures/fig09_window_sensitivity.png)
*Figure 6.14 (`fig09_window_sensitivity.png` — `plot_fig09_window_sensitivity` from `window_sensitivity*.csv`): **Axes & Units:** Window $T_{\text{obs}}$ (`0.5–2.0 s`) vs. MAE/RMSE, $F_1$, Brier/ECE, and warning lead time (s). **Verified Findings:** Under uniform `train+val` fitting, Ridge improves monotonically `5.9 -> 3.0 -> 2.9 -> 2.2 mHz` ID (`9.1 -> 5.6 -> 4.3 -> 3.9 mHz` OOD), confirming **$T_{\text{obs}} = 1.0\text{ s}$** as the optimal earliness-accuracy sweet spot (`100%` causal vs. `1` non-causal exclusion at `2.0 s`). **Cannot Establish:** Lead times (`0.94–2.07 s` at `1.0 s`) are tied to our non-reheat `T_g = 4.20 s` governor; reheat fleets will shift optimal $T_{\text{obs}}$ longer.*

> **[Verified Project Result]** **Top-6 Held-Out Permutation Feature Importances (5-Seed Rank Spearman $\rho = 0.8580$, `feature_importance.csv`)**:

| Rank | Feature | Permutation &Delta;MAE (Mean &plusmn; SD) | Impurity Share |
|---:|---|---:|---:|
| #1 | `freq_dev_integral` | +168.7 ± 14.2 mHz | 75.7% |
| #2 | `freq_drop_end` | +34.2 ± 3.5 mHz | 12.9% |
| #3 | `freq_drop_max` | +28.8 ± 3.1 mHz | 8.1% |
| #4 | `rocof_mean` | +15.0 ± 1.8 mHz | 2.3% |
| #5 | `rocof_end` | +1.3 ± 0.4 mHz | 0.1% |
| #6 | `freq_curvature_mean` | +0.7 ± 0.3 mHz | 0.0% |

![Feature permutation importance, feature-family ablations, sparse 13-bus PMU and 25-fps](../../results/figures/fig12_feature_importance_and_ablation.png)
*Figure 6.15 (`fig12_feature_importance_and_ablation.png` — `plot_fig12_feature_importance_and_ablation` from `feature_importance.csv` & `feature_ablations.csv`): **Axes & Units:** Feature / ablation variant vs. $\Delta$MAE (mHz), MAE (mHz), and security $F_1$. **Verified Findings (Explicit Model Attribution):** All feature-family, sparse `13/39`-bus PMU, and `25 fps` ablations are evaluated on **`train`-only GBDT** (`all_14` baseline = `7.8 mHz` ID) — *NOT* on Calibrated Ridge! Dropping aggregate frequency (`no_freq_level`) degrades GBDT to `13.4 mHz`; spatial/angle features alone (`spatial_angle_only`, 5 features) still achieve `29.8 mHz` (`F1 = 0.9302`); **Sparse `13/39` PMU coverage (`33.3%`)** retains `10.2 mHz` ID (`F1 = 1.0000`) / `22.1 mHz` OOD (`F1 = 0.9854`); and **25 fps** holds `8.0 mHz` ID / `19.8 mHz` OOD (`F1 = 0.9831`). **Cannot Establish:** Does not directly benchmark sparse 13-bus PMU or 25-fps behavior for Calibrated Ridge (an explicit candidate for future work).*

> **[Verified Project Result]** **Uncontended Single-Frame Desktop Latency (`Intel Core i7-9750H CPU @ 2.60GHz`, `100` Timed Reps + `10` Warmup, `20 ms` 50-fps Frame, `latency_model_comparison.csv`)**:

| Online Pipeline Variant | Median | P95 | P99 | % of 20 ms Frame (Med) | % of 20 ms Frame (P99) |
|---|---:|---:|---:|---:|---:|
| **Calibrated Ridge (Platt)** (pure proposed) | **2.04 ms** | 2.69 ms | 3.09 ms | **10.2%** | 15.4% |
| **Calibrated Ridge (Platt) + LW-Split Conformal** | **4.24 ms** | 5.63 ms | 6.05 ms | **21.2%** | 30.3% |
| GBDT + Calibrated GBDT (Platt) (baseline) | 3.50 ms | 4.56 ms | 5.41 ms | 17.5% | 27.1% |

![Desktop compute latency breakdown and scenario-level learning curve](../../results/figures/fig13_latency_and_learning_curve.png)
*Figure 6.16 (`fig13_latency_and_learning_curve.png` — `plot_fig13_latency_and_learning_curve` from `latency_model_comparison.csv`, `latency_stages.csv`, `learning_curve.csv`): **Axes & Units:** Pipeline stage / variant vs. ms & % of `20 ms` frame; training fraction (`20%–100%`) vs. MAE (mHz). **Verified Findings:** Pure **`Calibrated Ridge (Platt)`** executes in **`2.04 ms` (`10.2%` of one 20 ms frame)**; adding **LW-Split Conformal** 5-NN intervals takes **`4.24 ms` (`21.2%`)**; **`GBDT + Calibrated GBDT (Platt)`** takes **`3.50 ms` (`17.5%`)**. **Cannot Establish:** These are **user-space Python desktop timings on `Intel Core i7-9750H CPU @ 2.60GHz`**—they explicitly do **NOT** constitute real-time OS (RTOS) determinism, substation relay certification, or wide-area PDC communication latency proof!*

![Paired statistical significance differences and empirical latency distributions](../../results/figures/fig14_statistical_and_latency_distributions.png)
*Figure 6.17 (`fig14_statistical_and_latency_distributions.png` — `plot_fig14_statistical_and_latency_distributions` from `statistical_tests_*.csv` & `latency_trials.csv`): **Axes & Units:** Paired $\Delta$MAE (mHz) & $\Delta$Brier with 95% bootstrap CIs and Holm significance flags; empirical latency boxplots and CDF vs. `20 ms` frame budget. **Verified Findings:** Visually confirms that all 100 timed repetitions stay well below `10 ms` and illustrates exactly which pairwise model differences clear $p_{\text{Holm}} < 0.05$ versus which are statistically indistinguishable (`n.s.`). **Cannot Establish:** Statistical significance on $N = 52$ synthetic scenarios does not guarantee practical significance (`< 5 mHz` sits below typical PMU noise) or physical equivalence on real utility systems.*

# Chapter 7 — Academic Context & Complete Literature Guide

Great research never happens in a vacuum—and honest research never misrepresents what prior papers said or pretends to have read paywalled PDFs that were not inspected. This chapter situates `pmu_fsa` precisely inside the power-systems and machine-learning literature, declares all 9 threats to validity and team contributions transparently, and provides structured academic summaries of **all 34 verified references (`[1]`–`[34]`)**.

---

## 7.1 Problem Framing, Four Literature Gaps, Honest Novelty & Team Attribution

### How `pmu_fsa` Positions Itself Honestly Against Prior Work

1. **Gap 1 — Random Split Interpolation vs. Structural Transfer:** Many tabular FSA benchmarks evaluate random splits over structured contingency grids, emphasizing smooth interpolation rather than unseen-generator (`LOGO`), unseen-severity (`LOLO`), or unseen-RES (`LORO`) transfer. While `X. Liu et al. [28]` demonstrated GBDT/XGBoost leadership on WECC 240-bus pre-fault scheduling datasets, our study elevates **strict nested grouped CV** and **480 unseen OOD shifts** to primary generalization evidence.
2. **Gap 2 — Unquestioned Nonlinear Complexity vs. Physical Regime Selection:** Complex nonlinear learners (GBDT, CNNs, deep nets `[8]`–`[15]`) are routinely assumed superior without verifying whether the underlying electro-mechanical regime actually exhibits strong nonlinearity. Our **4-margin reserve-adequacy sweep (`10%`, `15%`, `20%`, `Nameplate only`)** resolves this physically—proving that Ridge dominates under ample `20%` nameplate-capped reserves while governor saturation at `10%` flips ID leadership to RF/HGB/GBDT!
3. **Gap 3 — Uncalibrated Direct Classifiers & Safety Threshold Leakage:** Direct binary classifiers discard continuous physical margin and output miscalibrated scores `[20]`–`[22]`. Explicitly *adopting* the validation-only locked decision-threshold paradigm from `DSA-SafetyBench [16]` (never falsely claiming we invented validation-locked $\tau$!), we pair two-stage **Calibrated Ridge (Platt)** with exact **Clopper–Pearson 95% FNR upper bounds `[33]`** and **Locally-Weighted Split Conformal intervals `[29]`** vs. **CQR `[30]`**.
4. **Gap 4 — Confounded Operational Stress Audits:** Clean-trained evaluation on noisy PMUs confounds noise sensitivity with train/test mismatch; oracle-$t_0$ training hides real trigger-delay failures; and desktop timings often conflate regressor and conformal overhead. We separate matched vs. clean-mismatched noise (`57×` ID error drop), fix `200 ms` delay via delay-augmented training (`272.4 -> 4.2 mHz`), quantify the `3.17 mHz` COI-vs.-PMU gap `[25]`, and profile all 3 pipelines transparently against one `20 ms` frame.

### Nine Declared Threats to Validity (`docs/IEEE_BTP_Research_Paper.md` §VIII-A)

1. **Electro-Mechanical Model Order:** Classical 2nd-order constant-$E'$ synchronous machines with 1st-order single-lag non-reheat governors ($T_g = 4.20\text{ s}$), 6-iteration $t_0^+$ constant-$P$ active-load conductance recalibration (`|V|^2 >= 0.65`), and locked post-fault Kron admittance $\mathbf{Y}_{\text{red,post}}$—omitting AVR/PSS flux decay, steam reheat (`TGOV1`/`IEEEG1` `[34]`), governor deadbands, boiler ramp limits `[7]`, and induction-motor dynamics.
2. **Single Event Class:** All 750 contingencies represent sudden under-frequency synchronous generation trips; $N-2$ line outages, 3-phase short circuits, load rejections, and over-frequency events are outside scope.
3. **Deterministic Cartesian Grid & Uniform Governors:** Uniform $R = 5\%, T_g = 4.20\text{ s}$ across a deterministic grid causes `80.8%` neighbor overlap in ID `test` (mitigated by elevating nested grouped CV to primary evidence).
4. **Oracle Disturbance Inception in Primary Training:** Baseline models assume exact $t_0 = 1.0\text{ s}$; deployment requires delay-augmented training (`4.2 mHz` ID / `5.2 mHz` OOD at `200 ms`) plus a validated real-time event trigger.
5. **Nominal `50.000 Hz` Pre-Fault Reference:** Primary training assumes exact `50.000 Hz` pre-fault steady state (partially mitigated by our `1 s` pre-event baseline study).
6. **Bus-Count PMU vs. Inertia-Weighted COI Gap:** Lack of real-time online inertia weights creates an irreducible `3.17 mHz` mean RMSE (`4.78 mHz` `OOD-RES`) structural discrepancy `[25]`.
7. **Simulation-Only PMU Emulation & User-Space Python Timing:** Additive Gaussian noise excludes GPS jumps, CT/PT transients, PDC packet jitter, and bursty multi-PMU dropouts `[11]`; desktop Python timing is not RTOS or HIL protection certification.
8. **Unit-Rating Envelope & MVA-as-MW Cap:** Enforcing strict MW capability $\sqrt{S^2 - Q_0^2}$ saturates `351` (vs. `272`) scenarios and creates `17` non-arresting runs at `1.10×` load (`6` label flips); `1.20×` load is infeasible pre-fault, so heavy-load extrapolation is outside scope.
9. **Cross-Platform Non-Convex MLP Sensitivity:** Unlike convex deterministic Ridge, L-BFGS `MLPRegressor` exhibits mild OS/BLAS local-minima sensitivity (most visible under starved `10%` reserve).

### Team Attribution (`CONTRIBUTIONS.md`)

| Team Member | Role | Subsystem Ownership |
|---|---|---|
| **Aditya Jha** | Power-System Modelling & Dynamic Simulation | IEEE 39-bus 50 Hz parameterization, NR AC power flow, Kron post-fault dynamics, spinning-reserve ceiling & anti-windup, reserve-adequacy sweep |
| **Akshat Jain** | Pipeline Architecture, ML Calibration & Reproducibility | `pmu_fsa` package architecture, Platt & PAVA calibration, LW-Split Conformal & CQR, OOF-locked $\tau$, 314-test suite, SSOT rendering |
| **Arshdeep Singh** | PMU Emulation & Causal Feature Engineering | C37.118-style PMU emulation, wrap-safe angle math, bus-count wide-area frequency, 5-pt causal OLS ROCOF, COI-gap analysis, strict causal windowing |
| **Raj Bathla** | Operational Stress Testing, Statistics & Visualization | Nested grouped CV, matched-noise trials, detection-delay sweeps, Holm–Bonferroni stats, 6-stage desktop latency profiling, figures & deck |
| **Dr. Deepak Kumar Gupta** | Faculty Mentor | Problem formulation, CERC IEGC 2023 regulatory framing, physical reserve validation, methodology review & supervision |

---

## 7.2 Complete Structured Summaries of All 34 Verified References (`[1]`–`[34]`)

> **[Verified Project Result]** **Strict Epistemic Honesty Audit (`docs/references_verified.json` & `stage_b5_literature_matrix.md`):** Zero fabricated papers (`0/34`); all `28` DOIs resolve live via CrossRef/DOI Handle API, and all `6` ISBN/arXiv/JSTOR/CERC entries resolve live. No paywalled full text is ever claimed to have been read:
> - **`FULL-TEXT INSPECTED`**: **3 entries** (`[6]` CERC IEGC 2023 primary PDFs `180-Regulations.pdf`/`180-GAZ.pdf`/`193.pdf`; `[29]` Lei et al. 2018 `arXiv:1604.04173`; `[30]` Romano et al. 2019 `arXiv:1905.03222`).
> - **`ABSTRACT/METADATA ONLY`**: **25 entries** (verified via CrossRef, publisher metadata, and abstracts).
> - **`SECONDARY/STANDARD SUMMARY`**: **6 entries** (canonical textbooks & IEEE/IEC engineering standards).

### A. Power System Dynamics, Benchmark Topology & Regulatory/PMU Standards

**[1] P. Kundur (1994)** — *Power System Stability and Control* (McGraw-Hill, New York, NY, USA; ISBN: `978-0-07-035958-1`) — **Access Status: `SECONDARY/STANDARD SUMMARY`**
- **Question / Focus:** How do synchronous machines, governors, excitation systems, and networks govern electro-mechanical frequency and voltage stability?
- **Method:** Canonical graduate textbook deriving per-unit swing equations, governor droop/lags, multi-machine modeling, and UFLS principles.
- **Findings:** Establishes the fundamental active-power/frequency balance, 2nd-order classical machine model, and primary-secondary-tertiary frequency control hierarchy.
- **Limits:** Pre-dates high-penetration converter-interfaced IBRs and modern distribution-free ML uncertainty methods.
- **Role in `pmu_fsa`:** Primary textbook foundation for our swing equation ($2H\dot{\Delta\omega} = P_m - P_e - D\Delta\omega$), 1st-order governor lag, and per-unit droop conversion (`dynamic_engine.py`, `ieee39_data.py`).

**[2] M. A. Pai (1989)** — *Energy Function Analysis for Power System Stability* (Kluwer Academic Publishers, Boston, MA, USA; ISBN: `978-0-7923-9035-3`) — **Access Status: `SECONDARY/STANDARD SUMMARY`**
- **Question / Focus:** How can transient stability of multi-machine networks be analyzed via energy functions and standardized benchmark systems?
- **Method:** Monograph presenting Lyapunov/energy-function theory and Appendix A parameter tables for the 10-machine, 39-bus New England test system.
- **Findings:** Provides the canonical 39-bus generator, branch, load, and transient-reactance dataset adopted across decades of power-system research.
- **Limits:** Original Bus 39 represents a massive external US/Canada intertie ($H_{39} = 500\text{ s}$), masking regional frequency drops unless re-parameterized.
- **Role in `pmu_fsa`:** Source of our IEEE 39-bus network parameters (`pai_gen` index mapping in `ieee39_data.py`), with our explicit regional thermal override $H_{39} = 42.0\text{ s}$.

**[3] T. Athay, R. Podmore, S. Virmani (1979)** — *A practical method for the direct analysis of transient stability* (IEEE Transactions on Power Apparatus and Systems; DOI: `10.1109/TPAS.1979.319407`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Can multi-machine transient stability margins be computed directly without full time-domain integration?
- **Method:** Direct transient energy function (TEF) analysis introducing the 10-machine, 39-bus New England test network.
- **Findings:** Demonstrates practical direct stability evaluation on the 39-bus benchmark under classical constant-$E'$ machine representations.
- **Limits:** Classical network-reduced assumptions neglect detailed AVR/PSS and modern inverter controls.
- **Role in `pmu_fsa`:** Historical origin of the IEEE 39-bus benchmark topology and classical constant-transient-EMF modeling precedent.

**[4] IEEE (2011)** — *IEEE Standard for Synchrophasor Measurements for Power Systems* (IEEE Std C37.118.1-2011; DOI: `10.1109/IEEESTD.2011.6111219`) — **Access Status: `SECONDARY/STANDARD SUMMARY`**
- **Question / Focus:** What accuracy and reporting-rate specifications must synchrophasor (PMU) instruments meet under steady-state and dynamic grid conditions?
- **Method:** IEEE measurement standard (amended by C37.118.1a-2014, verified DOI `10.1109/IEEESTD.2014.6804630`) specifying P-class and M-class TVE, FE, and RFE limits.
- **Findings:** Sets `50 fps` ($20\text{ ms}$) reporting for 50 Hz systems, 1% steady-state TVE limit, and `0.005 Hz` (`5 mHz`) maximum absolute steady-state frequency error (FE) bound.
- **Limits:** Superseded internationally by dual-logo IEC/IEEE 60255-118-1-2018 `[32]`; `5 mHz` is a hard max bound, not a Gaussian standard deviation.
- **Role in `pmu_fsa`:** Anchors our 50-fps `PMURecorder`, `compute_tve()` metric (`pmu_recorder.py:255`), and our strictly-framed `sigma_f = 5 mHz` stochastic noise stress benchmark.

**[5] IEEE (2024)** — *IEEE Standard for Synchrophasor Data Transfer for Power Systems* (IEEE Std C37.118.2-2024; DOI: `10.1109/IEEESTD.2024.10794635`) — **Access Status: `SECONDARY/STANDARD SUMMARY`**
- **Question / Focus:** How should synchrophasor data frames be structured, timestamped, and integrity-checked over wide-area telemetry links?
- **Method:** 2024 update to the IEEE synchrophasor communication standard specifying `SYNC`, `SOC`, `FRACSEC`, float/integer `FREQ`, and 16-bit `CRC-CCITT` framing.
- **Findings:** Maintains backward-compatible real-time binary frame structure for PDC aggregation across modern WAMS networks.
- **Limits:** Defines wire-format telemetry rather than analytics or predictive modeling.
- **Role in `pmu_fsa`:** Inspires `compute_crc_ccitt()` and `PMURecorder.serialize_frame()` (`pmu_recorder.py:16,389`), explicitly noted as a simplified single-station emulation carrying frequency deviation $f - f_0$ in float `FREQ`.

**[6] Central Electricity Regulatory Commission (CERC) (2023)** — *Central Electricity Regulatory Commission (Indian Electricity Grid Code) Regulations, 2023* (Notification No. L-1/265/2022/CERC, New Delhi, India; URL: `https://cercind.gov.in/Regulations/180-Regulations.pdf`) — **Access Status: `FULL-TEXT INSPECTED`**
- **Question / Focus:** What are India's statutory frequency operating bands, UFLS relay stages, inertia obligations, and post-contingency nadir security floors?
- **Method:** Primary statutory regulation (`L-1/265/2022/CERC`, Gazette No. 488, eff. 1 Oct. 2023; checked unchanged in 2024 First Amendment `193.pdf`).
- **Findings:** Reg. 30(1)–(2): `50.000 Hz` nominal, `49.900–50.050 Hz` band; Reg. 29(12) Table 2: Stage-1 UFLS `49.40 Hz` (`49.20/49.00/48.80 Hz`) & Note 2 PSP/ESS disconnect before Stage-1; Annexure-2 Clause 6(b) (via Reg. 30(10)(f)): reference-contingency nadir $\ge 49.50\text{ Hz}$.
- **Limits:** Governs the Indian national grid, not the New England 39-bus topology directly.
- **Role in `pmu_fsa`:** Verbatim gazetted legal justification for our `50.0 Hz` nominal benchmark and **`49.50 Hz`** binary security threshold across all configs, code, and reports.

**[32] IEEE/IEC (2018)** — *IEEE/IEC International Standard—Measuring Relays and Protection Equipment—Part 118-1: Synchrophasor for Power Systems—Measurements* (IEC/IEEE 60255-118-1-2018; DOI: `10.1109/IEEESTD.2018.8577045`) — **Access Status: `SECONDARY/STANDARD SUMMARY`**
- **Question / Focus:** How are IEEE C37.118.1 synchrophasor measurement requirements harmonized globally under IEC/IEEE protection-relay standards?
- **Method:** Dual-logo IEC/IEEE 2018 international standard replacing IEEE Std C37.118.1-2011 and its 2014 amendment.
- **Findings:** Preserves `50 fps` 50 Hz reporting and `0.005 Hz` (`5 mHz`) steady-state FE requirement across both Class P and Class M PMUs.
- **Limits:** Measurement compliance standard only; does not prescribe downstream ML architectures.
- **Role in `pmu_fsa`:** Modern international standard citation backing our `50 fps` PMU emulation and `5 mHz` steady-state compliance stress reference.

**[34] IEEE Committee Report (1973)** — *Dynamic models for steam and hydro turbines in power system studies* (IEEE Transactions on Power Apparatus and Systems; DOI: `10.1109/TPAS.1973.293570`) — **Access Status: `SECONDARY/STANDARD SUMMARY`**
- **Question / Focus:** What standardized dynamic block diagrams accurately model steam (reheat/non-reheat) and hydro turbine-governors in stability studies?
- **Method:** IEEE Committee Report formulating canonical tandem-compound reheat (`TGOV1`/`IEEEG1`) and hydro turbine transfer functions.
- **Findings:** Shows that high-pressure/low-pressure steam reheat stages introduce multi-second phase lag that shapes real-world nadir timing.
- **Limits:** Multi-stage parameters require plant-specific tuning absent from generic benchmark tables.
- **Role in `pmu_fsa`:** Justifies our candid scope declaration (our single-lag $T_g = 4.20\text{ s}$ non-reheat governor yields earlier `1.94–3.07 s` nadirs) and anchors Future Work #1 (`TGOV1`/`IEEEG1`).

### B. Analytical, Hybrid & Physical System Frequency Response (SFR) Methods

**[7] Y. Zhang, Q. Guo, Y. Zhou, H. Sun (2022)** — *Online frequency security assessment based on analytical model considering limiting modules* (CSEE Journal of Power and Energy Systems; DOI: `10.17775/CSEEJPES.2020.05350`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How do governor deadbands, valve ceilings, and rate limiters alter analytical frequency nadir predictions?
- **Method:** Derives an analytical SFR model explicitly incorporating nonlinear limiting modules (deadbands, amplitude caps, rate limits).
- **Findings:** Demonstrates that ignoring turbine limiting modules introduces severe errors under heavy contingencies when governors saturate.
- **Limits:** Analytical parameter estimation still relies on accurate online knowledge of fleet limiter settings.
- **Role in `pmu_fsa`:** Directly explains the physical mechanism of our Reserve-Adequacy Sweep (`fig15`): hard governor valve saturation at `10%` reserve shatters linear superposition and flips accuracy to nonlinear trees.

**[24] P. M. Anderson, M. Mirheydar (1990)** — *A low-order system frequency response model* (IEEE Transactions on Power Systems; DOI: `10.1109/59.65898`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Can a low-order aggregate model accurately capture system-wide frequency response following a large generation loss?
- **Method:** Formulates the classic closed-form reheat steam-turbine SFR ODE ($G_{ST}(s) = (1 + F_H T_R s)/(1 + T_R s)$) for single-machine equivalent grid frequency.
- **Findings:** Shows a compact 2nd-order transfer function predicts aggregate frequency nadir and settling frequency transparently.
- **Limits:** Assumes uniform single-machine aggregation without spatial network voltage effects or valve saturation.
- **Role in `pmu_fsa`:** Foundation for our Zero-Fit Closed-Form `PhysicsSFRNadirRegressor` (`regressors.py:233`), explicitly labeled as its **non-reheat ($F_H = 0$) single-lag specialization**.

**[25] F. Milano, Á. Ortega (2017)** — *Frequency divider* (IEEE Transactions on Power Systems; DOI: `10.1109/TPWRS.2016.2569563`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How are local substation bus frequencies mathematically related to synchronous generator rotor speeds across an AC network?
- **Method:** Derives the Frequency Divider formula $\mathbf{\omega}_m = \mathbf{D}\mathbf{\omega}_g$ from AC network admittance matrices.
- **Findings:** Proves bus frequencies are electrical-distance-weighted combinations of nearby machine speeds, diverging from inertia-weighted COI during transients.
- **Limits:** Requires accurate network admittance topology to invert local bus frequencies back to rotor speeds.
- **Role in `pmu_fsa`:** Explains physically why our PMU-only bus-count wide-area frequency deviates from true COI by `3.17 mHz` RMSE (`coi_vs_pmu_gap.csv`)—setting an irreducible floor for PMU-only screening.

**[26] L. Liu, W. Li, Y. Ba, J. Shen, C. Jin, K. Wen (2020)** — *An analytical model for frequency nadir prediction following a major disturbance* (IEEE Transactions on Power Systems; DOI: `10.1109/TPWRS.2019.2963706`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can multi-machine heterogeneous governor dynamics be approximated accurately for fast post-disturbance nadir prediction?
- **Method:** Decouples the feedback loop via a parabolic frequency approximation, fits nonlinear governor primary responses with polynomials, and solves via an iterative numerical scheme.
- **Findings:** Improves multi-machine nadir accuracy over single-machine SFR while remaining faster than full EMT/RMS simulation.
- **Limits:** Iterative polynomial solver (not a single closed-form formula) requiring online machine governor parameters.
- **Role in `pmu_fsa`:** Cited accurately in Related Work as an iterative polynomial multi-machine analytical approach (distinct from our closed-form non-reheat `PhysicsSFRNadirRegressor`).

**[27] Dhanuja Lekshmi J., Z. H. Rather, B. C. Pal (2024)** — *Online estimation of disturbance size and frequency nadir prediction in renewable energy integrated power systems* (IEEE Transactions on Power Systems; DOI: `10.1109/TPWRS.2023.3267744`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Can disturbance megawatt size and frequency nadir be estimated online in renewable-integrated grids from sparse PMUs?
- **Method:** Two-stage hybrid framework: Stage 1 estimates disturbance size analytically using sparse active-power PMUs and adaptive $Y_{\text{bus}}$; Stage 2 predicts nadir via a Neural Network (simulated with explicit IBRs in DIgSILENT PowerFactory on IEEE 39-bus and the real Gujarat grid).
- **Findings:** Achieves fast, accurate online nadir estimation on both synthetic IEEE 39-bus and a realistic Indian regional grid under renewable integration.
- **Limits:** Requires online $Y_{\text{bus}}$ adaptation and active-power flow telemetry; does not evaluate distribution-free conformal UQ or reserve-starvation crossovers.
- **Role in `pmu_fsa`:** Key hybrid benchmark contrasting explicit-IBR PowerFactory modeling and two-stage NN prediction against our PMU-frequency-only linear/conformal negative result.

### C. Data-Driven ML, Deep Learning, Partial Observability & Explainable FSA/DSA

**[8] H. Li, C. Li, Y. Liu (2022)** — *Machine learning-based frequency security early warning considering uncertainty of renewable generation* (International Journal of Electrical Power & Energy Systems; DOI: `10.1016/j.ijepes.2021.107403`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can machine learning provide early frequency-security warnings when renewable generation introduces operating-point uncertainty?
- **Method:** Supervised ML frequency-security early-warning pipeline trained over stochastic renewable operating conditions.
- **Findings:** Demonstrates rapid sub-second post-contingency screening under variable wind/solar output.
- **Limits:** Does not isolate linear-vs.-nonlinear model selection across reserve saturation margins or provide finite-sample conformal bands.
- **Role in `pmu_fsa`:** Early ML FSA precedent motivating renewable-uncertainty evaluation and early pre-nadir warning.

**[9] C. Wang, B. Li, C. Liu, P. Li (2021)** — *Convolutional neural network-based power system frequency security assessment* (IET Energy Systems Integration; DOI: `10.1049/esi2.12021`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Can convolutional neural networks (CNNs) classify frequency security directly from raw wide-area PMU time series?
- **Method:** Applies 1D/2D CNN architectures to post-disturbance WAMS/PMU trajectories for online FSA.
- **Findings:** Extracts temporal patterns automatically without manual feature engineering.
- **Limits:** Higher computational and data requirements; black-box probability outputs lack transparent physical feature weights.
- **Role in `pmu_fsa`:** Deep-learning benchmark contrasted against our 14 physically interpretable causal PMU features and transparent Ridge regression.

**[10] M. J. Jiménez-Navarro, J. M. Riquelme-Domínguez, M. Carranza-García, F. M. González-Longatt (2025)** — *A real-time machine learning-based methodology for short-term frequency nadir prediction in low-inertia power systems* (Neurocomputing; DOI: `10.1016/j.neucom.2025.129583`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Can real-time tabular ML predict short-term frequency nadir accurately in low-inertia power systems?
- **Method:** Tabular ML (Decision Trees with Bayesian hyperparameter optimization) validated in real time on a Typhoon HIL SCADA testbed.
- **Findings:** Confirms fast tabular ML nadir prediction in low-inertia scenarios with real hardware-in-the-loop execution.
- **Limits:** Tree models alone suffer leaf-floor extrapolation limits under severe unseen RES shifts unless dynamics are strongly nonlinear; lacks conformal PIs.
- **Role in `pmu_fsa`:** Recent 2025 low-inertia tabular nadir benchmark; its Typhoon HIL setup also highlights the exact hardware-validation contrast with our simulation-only scope (Chapter 8).

**[11] F. Boronuosi, S. Azad, M.-T. Ameli, M. R. Shadi (2025)** — *Dynamic security assessment of power systems using a deep learning and GAIN-based approach for addressing missing data* (Results in Engineering; DOI: `10.1016/j.rineng.2025.106585`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can deep-learning Dynamic Security Assessment survive consecutive multi-PMU missing-data dropouts?
- **Method:** Combines Generative Adversarial Imputation Nets (GAIN) with deep DSA classifiers to reconstruct missing PMU channels online.
- **Findings:** Maintains high DSA accuracy even under severe consecutive communication packet drops.
- **Limits:** Higher model complexity; focuses on missing-data imputation rather than calibration or reserve-saturation regimes.
- **Role in `pmu_fsa`:** Cited in Related Work and Threats to Validity (`§VIII-A`) to honestly contrast our static 13/39 sparse mask against real bursty PMU packet dropouts.

**[12] G. M. Paldino, R. Petit, S. Iuliano, A. Vaccaro, G. Bontempi (2026)** — *Topology-aware feature engineering for data-driven Dynamic Security Assessment using electricity market data* (International Journal of Electrical Power & Energy Systems; DOI: `10.1016/j.ijepes.2026.111865`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Does embedding grid topology into electricity-market-driven features improve data-driven DSA for TSOs?
- **Method:** Topology-aware feature engineering combining electricity market schedules with network connectivity for supervised DSA.
- **Findings:** Demonstrates measurable accuracy gains when physical grid structure informs feature representations.
- **Limits:** Targets pre-contingency market-dispatch screening rather than post-fault 1-second PMU waveform prediction.
- **Role in `pmu_fsa`:** Illustrates complementary topology-aware DSA feature engineering in modern 2026 literature.

**[13] W. He, X.-P. Pan, J.-P. Guo, X.-R. Sun, P. Zhou (2026)** — *Frequency stability assessment under partial observability: A mixed Gramian Angular Field and ConvNeXt approach* (Sustainable Energy, Grids and Networks; DOI: `10.1016/j.segan.2026.102272`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can frequency stability be assessed accurately when only a subset of buses have PMUs (partial observability)?
- **Method:** Encodes partial-observability PMU waveforms into mixed Gramian Angular Summation/Difference Fields (GASF/GADF) classified by ConvNeXt.
- **Findings:** Retains strong stability classification accuracy despite incomplete substation instrumentation.
- **Limits:** Heavy image-encoding + ConvNeXt pipeline relative to lightweight tabular features; official CrossRef issue month verified `Jun. 2026`.
- **Role in `pmu_fsa`:** Provides recent 2026 partial-observability context alongside our lightweight `13/39`-bus (`33.3%`) sparse-PMU ablation (`fig12`).

**[14] K. Aygul, N. Aksoy, F. Kucuktezcan, I. Genc (2026)** — *From black box to decision support: An interpretable clustering-based ensemble for dynamic security assessment in modern power systems* (Knowledge-Based Systems; DOI: `10.1016/j.knosys.2026.115490`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can ensemble DSA models move from black-box accuracy toward interpretable operator decision support?
- **Method:** Clusters contingencies by critical clearing time (CCT), trains specialized stacking ensembles, and explains predictions with multi-level SHAP on IEEE 68- and 127-bus grids.
- **Findings:** Achieves strong $F_1$ (`0.950` / `0.938`) while offering structured feature attribution to operators.
- **Limits:** Focuses on transient-angle CCT rather than pre-nadir frequency regression with finite-sample conformal bands.
- **Role in `pmu_fsa`:** Aligns with our operator-trust motivation (transparent linear weights + permutation importance hierarchy).

**[15] J. Wu, J. Li, F. Shi, L. Li, Z. Zhang (2026)** — *Data-driven integrated method for frequency security assessment and control in power systems* (International Journal of Electrical Power & Energy Systems; DOI: `10.1016/j.ijepes.2026.111687`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can data-driven frequency security assessment be coupled directly into preventive and corrective control?
- **Method:** Integrates supervised frequency-security predictors with closed-loop control action dispatch.
- **Findings:** Shows that rapid data-driven screening can guide timely control interventions to prevent UFLS.
- **Limits:** Requires validated actuator/control loops beyond open-loop screening.
- **Role in `pmu_fsa`:** Motivates the long-term closed-loop operational trajectory outlined in Chapter 8 while keeping our current scope strictly advisory screening.

**[16] M. Shamseldein (2026)** — *DSA-SafetyBench: A safety-aware benchmark for artificial-intelligence-based dynamic security assessment in energy systems* (Energy and AI; DOI: `10.1016/j.egyai.2026.100811`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How should AI-based Dynamic Security Assessment benchmarks audit safety, threshold leakage, and cost-sensitive screening?
- **Method:** `DSA-SafetyBench`: safety-aware evaluation protocol featuring leak-free splits, cost-sensitive screening, and validation-calibrated decision thresholds on IEEE 39-bus `0.5–2 s` event-triggered frequency screening (`Sep. 2026`).
- **Findings:** Exposes how test-set threshold tuning and uncalibrated F1 metrics mask hazardous missed emergencies.
- **Limits:** Focuses on classification safety benchmarking rather than reserve-adequacy regression crossovers or locally-weighted conformal UQ.
- **Role in `pmu_fsa`:** Directly anchors our **validation-only locked threshold $\tau$** protocol (we explicitly *adopt* validation-locked $\tau$ from `[16]` and pair it with Clopper–Pearson upper FNR bounds `[33]` and LW-Split Conformal `[29]`).

**[17] A. B. Kilembe, R. I. Hamilton, P. N. Papadopoulos (2025)** — *Explainable machine learning: A SHAP value-based approach to locational frequency stability* (International Journal of Electrical Power & Energy Systems; DOI: `10.1016/j.ijepes.2025.110885`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Which physical features drive locational frequency stability predictions in converter-interfaced grids?
- **Method:** SHAP explainability analysis of ML frequency-stability models on a modified IEEE 39-bus system with CIG (authors verified: A. B. Kilembe, R. I. Hamilton, P. N. Papadopoulos).
- **Findings:** Confirms that inertia-linked frequency deviation and ROCOF dynamics dominate locational stability predictions.
- **Limits:** Does not quantify reserve-saturation model-selection crossovers or distribution-free conformal intervals.
- **Role in `pmu_fsa`:** Corroborates our permutation importance hierarchy (`freq_dev_integral`, `freq_drop_end`, `freq_drop_max`, `rocof_mean` leading in `fig12`).

**[18] L. Breiman (2001)** — *Random forests* (Machine Learning; DOI: `10.1023/A:1010933404324`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How does bagging decorrelated decision trees reduce variance in nonlinear regression and classification?
- **Method:** Foundational Random Forest algorithm combining bootstrap sample aggregation with random feature subsets at each split.
- **Findings:** Achieves strong nonlinear accuracy without overfitting, naturally handling piecewise threshold kinks.
- **Limits:** Cannot extrapolate beyond training target range due to constant leaf averages.
- **Role in `pmu_fsa`:** Implemented as `RandomForestNadirRegressor` & `RandomForestSecurityClassifier`—and empirically proves our `10%` reserve-starved nonlinear crossover (`RF 36.4 mHz` #1 on ID!).

**[19] J. H. Friedman (2001)** — *Greedy function approximation: A gradient boosting machine* (The Annals of Statistics; DOI: `10.1214/aos/1013203451`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How does sequential functional gradient descent over weak regression trees approximate complex nonlinear surfaces?
- **Method:** Foundational Gradient Boosting Machine (GBM / GBDT) iteratively fitting trees to negative loss gradients.
- **Findings:** Delivers top-tier tabular accuracy on nonlinear datasets with compact inference latency.
- **Limits:** Shares tree leaf-floor extrapolation limits under severe OOD shifts (clearly exposed in our `fig05` and `fig10`).
- **Role in `pmu_fsa`:** Implemented as `GradientBoostingNadirRegressor`, `GradientBoostingSecurityClassifier`, and `CalibratedGBDTClassifier`.

**[28] X. Liu, J. Xie, X. Fang, H. Yuan, B. Wang, H. Wu, J. Tan (2022)** — *A comparison of machine learning methods for frequency nadir estimation in power systems* (Proc. IEEE Kansas Power and Energy Conference (KPEC), Manhattan, KS, USA; DOI: `10.1109/KPEC54747.2022.9814724`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Which tabular ML models perform best for frequency nadir estimation on large realistic power grids?
- **Method:** Compares 5 ML models (Linear Regression, Gradient Boosting, SVR, ANN, XGBoost) on the WECC 240-bus system (MIDAS) across unit-generation vs. inertia/headroom feature sets.
- **Findings:** Concludes that **Gradient Boosting and XGBoost clearly outperform Linear Regression, SVR, and ANN** on their full-system WECC 240-bus scheduling datasets.
- **Limits:** Uses full-system pre-disturbance dispatch inputs rather than 1-second post-fault PMU waveforms; does *not* analyze grouped CV or reserve-margin crossovers.
- **Role in `pmu_fsa`:** Provides an honest empirical contrast in our Related Work: where `[28]` finds GBDT winning on pre-fault WECC scheduling inputs, our post-fault PMU benchmark explains *when* Ridge wins (`20%` reserve) vs. when GBDT/RF win (`10%` saturated reserve).

### D. Probability Calibration, Distribution-Free Conformal UQ & Statistical Rigor

**[20] J. C. Platt (2000)** — *Probabilities for SV machines* (Advances in Large-Margin Classifiers, A. J. Smola et al., Eds., Cambridge, MA, USA: MIT Press; ISBN: `978-0-262-19448-8`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can continuous uncalibrated model scores be transformed into accurate posterior probabilities?
- **Method:** Fits a parametric 2-parameter sigmoid $\hat{p}(s) = (1 + \exp(-(As + B)))^{-1}$ via cross-validated out-of-fold scores.
- **Findings:** Produces smooth, monotone probabilities resistant to small-sample overfitting.
- **Limits:** Assumes a roughly sigmoidal score-to-probability transition (our code uses standard sklearn `LogisticRegression(C=1e3)` on `{0,1}` OOF targets rather than Platt's $t_\pm$ smoothing).
- **Role in `pmu_fsa`:** Core calibration engine inside `CalibratedRidgeClassifier` and `CalibratedGBDTClassifier`—recommended operationally over 0/1-saturated isotonic calibration.

**[21] B. Zadrozny, C. Elkan (2002)** — *Transforming classifier scores into accurate multiclass probability estimates* (Proc. 8th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, Edmonton, AB, Canada; DOI: `10.1145/775047.775151`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can classifier scores be calibrated non-parametrically without assuming a sigmoid shape?
- **Method:** Applies the Pool-Adjacent-Violators Algorithm (PAVA) isotonic regression to map sorted scores monotonically to probabilities.
- **Findings:** Eliminates parametric bias when large calibration sets ($N \gg 1,000$) are available.
- **Limits:** On small calibration sets ($N = 218$), step-function plateaus collapse to exact `0.0` and `1.0` probabilities.
- **Role in `pmu_fsa`:** Implemented directly in `_pava_isotonic()` (`calibrated_gb.py:28-72`) with tie pre-pooling and plateau collapsing (`6` knots).

**[22] A. Niculescu-Mizil, R. Caruana (2005)** — *Predicting good probabilities with supervised learning* (Proc. 22nd Int. Conf. Machine Learning (ICML), Bonn, Germany; DOI: `10.1145/1102351.1102430`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** Which supervised learning models output miscalibrated probabilities, and when does Platt scaling beat isotonic regression?
- **Method:** Large-scale empirical comparison of direct classifiers vs. Platt and isotonic calibration across diverse benchmark tasks.
- **Findings:** Proves boosted trees and SVMs are systematically miscalibrated and that Platt scaling beats isotonic regression when calibration data is scarce.
- **Limits:** General ML benchmark rather than safety-critical power-system domain shift.
- **Role in `pmu_fsa`:** Directly supports our empirical recommendation of `Calibrated Ridge (Platt)` over `0/1`-saturated `Isotonic` at $N_{\text{cal}} = 218$.

**[23] G. W. Brier (1950)** — *Verification of forecasts expressed in terms of probability* (Monthly Weather Review; DOI: `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can probabilistic forecasts be scored so that honesty (true probability reporting) is strictly optimal?
- **Method:** Introduces the mean squared probability error $\frac{1}{N}\sum (\hat{p}_i - y_i)^2$, the foundational strictly proper scoring rule.
- **Findings:** Jointly rewards discrimination (sharpness) and calibration reliability without arbitrary decision-threshold dependence.
- **Limits:** Treats false negatives and false positives symmetrically; safety-critical screening still requires cost-weighted $\tau$ selection.
- **Role in `pmu_fsa`:** Primary probabilistic selection and comparison metric (`brier_score()`, `calibration_metrics.py:39`) used for classifier hyperparameter tuning and Holm tests.

**[29] J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, L. Wasserman (2018)** — *Distribution-free predictive inference for regression* (Journal of the American Statistical Association; DOI: `10.1080/01621459.2017.1307116`) — **Access Status: `FULL-TEXT INSPECTED`**
- **Question / Focus:** How can any regression model emit finite-sample valid prediction intervals without assuming Gaussian errors?
- **Method:** Proves Theorem 2.2 (Split Conformal Prediction) and Section 5.2 / Remark 2.4 (Normalized / Locally-Weighted Split Conformal) with exact order-statistic quantile $k = \lceil (1-\alpha)(N_{\text{cal}} + 1)\rceil$.
- **Findings:** Guarantees $\ge 1 - \alpha$ marginal coverage in finite samples for *any* exchangeable distribution and *any* base estimator.
- **Limits:** Coverage guarantee relaxes under covariate shift (OOD); our implementation adapts Lei et al.'s normalized framework using a 1-parameter median-normalized 5-NN distance proxy $\hat{\sigma}(\mathbf{x}) = 1 + \gamma \bar{d}_5(\mathbf{x}) / \operatorname{median}_{\text{train}}(\bar{d}_5)$ rather than conditional MAD regression.
- **Role in `pmu_fsa`:** Exact mathematical basis of `SplitConformalPredictor` and `LocallyWeightedSplitConformalPredictor` (`models/conformal.py:137,263`).

**[30] Y. Romano, E. Patterson, E. J. Candès (2019)** — *Conformalized quantile regression* (Advances in Neural Information Processing Systems (NeurIPS); URL: `https://arxiv.org/abs/1905.03222`) — **Access Status: `FULL-TEXT INSPECTED`**
- **Question / Focus:** Can conformal prediction adapt automatically to heteroscedastic noise by conformalizing quantile regression models?
- **Method:** Conformalized Quantile Regression (CQR): fits lower/upper quantile regressors on proper training data and shifts both bounds by the finite-sample conformal quantile of signed nonconformity errors.
- **Findings:** Maintains exact finite-sample distribution-free coverage while adapting interval widths locally to conditional spread.
- **Limits:** When quantile tree estimators (`HistGradientBoostingRegressor(loss='quantile')`) are trained on small samples ($N = 148$), quantile noise produces wide intervals (`0.3441 Hz` in our benchmark)—a sample-size effect, not an intrinsic flaw in CQR.
- **Role in `pmu_fsa`:** Implemented faithfully in `ConformalizedQuantileRegressor` (`models/conformal.py:555`) as our heteroscedastic UQ benchmark against LW-Split Conformal Ridge.

**[31] S. Holm (1979)** — *A simple sequentially rejective multiple test procedure* (Scandinavian Journal of Statistics; URL: `https://www.jstor.org/stable/4615733`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How can multiple simultaneous hypothesis tests control Family-Wise Error Rate (FWER) with strictly greater power than naive Bonferroni?
- **Method:** Sequentially rejective step-down procedure multiplying sorted $p$-values $p_{(r)}$ by $(m - r + 1)$ and enforcing cumulative monotonicity.
- **Findings:** Provably controls FWER $\le \alpha$ under arbitrary dependence between test statistics while strictly dominating single-step Bonferroni.
- **Limits:** Controls FWER conservatively when many simultaneous comparisons are tested on small $N = 52$ sets.
- **Role in `pmu_fsa`:** Implemented in `holm_adjust_pvalues()` (`statistical_tests.py:102-118`) guarding every pairwise MAE and Brier significance claim across all docs.

**[33] C. J. Clopper, E. S. Pearson (1934)** — *The use of confidence or fiducial limits illustrated in the case of the binomial* (Biometrika; DOI: `10.1093/biomet/26.4.404`) — **Access Status: `ABSTRACT/METADATA ONLY`**
- **Question / Focus:** How do you compute exact finite-sample confidence bounds for a binomial failure rate when zero failures are observed?
- **Method:** Inverts the exact cumulative binomial / Beta distribution to obtain guaranteed conservative confidence limits (`Biometrika`, 1934).
- **Findings:** Shows that observing $0/n$ failures still admits a nonzero true failure rate up to $1 - \alpha^{1/n}$ at confidence $1 - \alpha$ (e.g., `2.62%` for $0/113$ at 95% confidence).
- **Limits:** Slightly conservative for discrete counts (exact coverage is $\ge 95\%$), which is desirable in grid safety.
- **Role in `pmu_fsa`:** Implemented in `clopper_pearson_upper_bound()` (`threshold_validation.py:33-57`) to prevent overstating zero-miss counts as proof of 0% risk.

# Chapter 8 — Practical Applications, Deployment Prerequisites & Prioritized Improvements

Engineering maturity means knowing *exactly* where a research prototype stops and where utility-grade real-time grid deployment begins. This chapter strictly separates **demonstrated simulation capability** from **potential future control-room deployment**, lists the **six non-negotiable prerequisites** required before touching a live power grid, and lays out a prioritized, evidence-based roadmap without implying that any unbuilt capability already exists.

---

## 8.1 Demonstrated Simulation Capability vs. Potential Advisory Use

| Dimension | What Is **Demonstrated Today** in `pmu_fsa` | What Remains **Potential / Unproven** for Real Grids |
|---|---|---|
| **Physics Domain** | `750` 50 Hz IEEE 39-bus under-frequency synchronous generation trips with classical 2nd-order machines + single-lag $T_g = 4.20\text{ s}$ governors + Approach B uniform RES derating | Real multi-regional utility grids with steam reheat (`TGOV1`/`IEEEG1`), hydro non-minimum-phase response, heterogeneous governor deadbands, explicit IBR grid-forming/grid-following controls, $N-2$ line faults, and short circuits |
| **Measurement Stream** | Synthetic 50-fps / 25-fps PMU streams with additive i.i.d. Gaussian noise (`0–20 mHz`), static `13/39` bus mask, and `0–200 ms` fixed delay shifts | Live utility PDC streams with GPS clock glitches, CT/PT saturation transients, communication latency jitter, bad-data spikes, and consecutive multi-PMU packet dropouts |
| **Algorithmic Screening** | Strictly causal `1.0 s` pre-nadir nadir prediction, 95% LW-Split Conformal intervals, Platt probabilities, and OOF-locked $\tau = 0.66$ binary alarms | Closed-loop automatic tripping of UFLS relays, battery storage discharge, or pumped-storage disconnection (never approved directly from an uncertified ML model!) |
| **Compute Budget** | `2.04 ms` pure Calibrated Ridge Platt / `4.24 ms` + LW-Conformal median in user-space Python on `Intel Core i7-9750H CPU @ 2.60GHz` | Deterministic hard-real-time execution (RTOS / C++ / FPGA), cybersecurity hardening, failover redundancy, and substation HIL certification |

### Realistic Near-Term Role: Advisory Control-Room Decision Support (EMS / WAMS)

Even after validation on utility models, the appropriate operational role for an early PMU nadir predictor is **advisory situational awareness and fast pre-arming support**—*not* replacing deterministic hardware UFLS protection relays! Specifically, an operator Energy Management System (EMS) dashboard could:
1. Display the continuous predicted nadir $\hat{f}_{\text{nadir}}$ and its adaptive 95% conformal band $[L_{0.95}, U_{0.95}]$ inside the first second after a major trip—giving dispatchers immediate visibility into whether frequency will settle safely above `49.50 Hz` or threaten Stage-1 UFLS (`49.40 Hz`).
2. Flag high-uncertainty domain shifts whenever the locally-weighted conformal width spikes (warning operators *"this contingency looks unlike our training archive—trust physical backup protection!"*).
3. Provide an advisory pre-arm signal for **CERC IEGC 2023 Reg. 29(12) Note 2** fast resources (such as disconnecting pumped-storage hydro pumping or battery ESS charging before Stage-1 UFR at `49.40 Hz`), gated by independent physical interlocks.

---

## 8.2 Six Non-Negotiable Real-Grid Deployment Prerequisites

Before *any* version of `pmu_fsa` could enter shadow-mode utility testing (let alone advisory control-room operation), **all six prerequisites below must be engineered and independently verified**:

1. **Validated Real-Time Disturbance Trigger (Solving the Oracle-$t_0$ Dependency):**
   - *Why required:* Our `fig17` delay study proved that an unadapted Ridge model suffers severe error (`272.4 mHz`) at just `200 ms` delay, and even delay-augmented Ridge (`4.2 mHz`) requires a reliable upstream trigger firing within `0–200 ms` without false-triggering on ambient $49.90\text{–}50.05\text{ Hz}$ noise or local switching glitches.
   - *Verification gate:* Multi-month historical PMU replay measuring false-trigger rate per year and trigger-latency CDF across real generation trips.
2. **PMU Bad-Data Rejection, Missing-Data Imputation & Dynamic Observability:**
   - *Why required:* Real PDC streams experience packet drops, frozen timestamps, GPS unlock flags (`STAT` bits in IEEE C37.118.2 `[5]`), and bus-level outliers. Our `13/39` sparse test used a static clean subset on GBDT, not bursty missing frames `[11]`.
   - *Verification gate:* Stress-test `Calibrated Ridge` + LW-Conformal under random/bursty multi-PMU dropouts, stuck-sensor faults, and automated quality-flag masking.
3. **High-Fidelity EMT / RMS Power-System Validation (Reheat Turbines & Explicit IBRs):**
   - *Why required:* Reheat steam turbines (`TGOV1`/`IEEEG1` `[34]`), hydro water-hammer effects, governor deadbands (`[7]`), AVR/PSS voltage-frequency coupling, and explicit converter-interfaced wind/solar plants with virtual inertia & fault ride-through limits fundamentally change both nadir timing and nonlinearity!
   - *Verification gate:* Re-run our grouped CV and reserve-adequacy crossover benchmark in commercial RMS/EMT simulators (e.g., PSS/E, DIgSILENT PowerFactory, PSCAD) with heterogeneous dispatch and randomized Monte Carlo contingencies.
4. **Hardware-in-the-Loop (HIL) & Deterministic RTOS Profiling:**
   - *Why required:* Desktop Python (`2.04–4.24 ms`) has garbage collection, OS scheduling jitter, and no industrial C37.118.2 socket stack. Real-time deployment requires a compiled deterministic runtime (C++/Rust/embedded RTOS) profiled end-to-end *including* PDC alignment delay, network transport latency, feature computation, inference, and UI/interlock emission (comparable to HIL setups such as `[10]`).
5. **Continuous Model Calibration, Drift Monitoring & Safety Governance:**
   - *Why required:* Grid topology, seasonal load composition, and newly commissioned solar/wind parks drift every month. A Platt calibrator and conformal quantile $\hat{q}$ calibrated in January can lose coverage by July!
   - *Verification gate:* Rolling online conformal recalibration (adaptive conformal inference), periodic offline shadow re-validation against real EMS recordings, and strict human-in-the-loop authority.
6. **Multi-Event Generalization (Beyond Generation Trips):**
   - *Why required:* Live grids experience $N-2$ line outages, bus faults, HVDC bipole trips, load rejections (over-frequency $> 50.05\text{ Hz}$), and islanding splits. A model trained *only* on under-frequency generation trips must either include an upstream event classifier or expand its training/validation domain to cover all contingency families.

---

## 8.3 Prioritized Evidence-Based R&D Roadmap (`P0`–`P3`)

Every proposed improvement below is grounded directly in a quantified gap measured in Chapter 6—none of these items are claimed to be implemented today:

| Priority | Improvement Item | Empirical Gap in Current Repo That Motivates It | Concrete Deliverable & Success Criterion |
|---|---|---|---|
| **`P0` (Immediate)** | **Extend Sparse `13/39` PMU & `25 fps` Ablations to `Calibrated Ridge` + Delay-Augmented Training** | Currently `sparse_pmu` and `25 fps` (`fig12`) only benchmark `train`-only GBDT, while `Calibrated Ridge` is our recommended model; and delay-augmented Ridge (`4.2 mHz`) should be evaluated jointly with `5–20 mHz` matched noise! | Joint `(delay x noise x sparse-PMU x 25-fps)` benchmark for `Calibrated Ridge (Platt)` + LW-Conformal verifying `< 10 mHz` MAE and `>= 92%` coverage. |
| **`P1` (Next Paper)** | **Multi-Stage Reheat Turbines (`TGOV1` / `IEEEG1`) + Deadbands + MVA Capability $\sqrt{S^2 - Q_0^2}$** | Single-lag `T_g = 4.20 s` compresses nadirs to `1.94–3.07 s`, and strict MW capability creates `17` non-arresting runs at `1.10x` load (`rating_basis_sensitivity.csv`). | Re-simulate IEEE 39-bus with `TGOV1`/`IEEEG1` `[34]`, governor deadbands `[7]`, and `capability` limits; re-measure the linear-vs.-nonlinear crossover boundary! |
| **`P1` (Next Paper)** | **Randomized Sampling + Explicit IBR Modelling & AC Power-Flow Redispatch** | Deterministic Cartesian grid causes `80.8%` ID neighbor overlap, and Approach B uniform scaling freezes dispatch & leaves aggregate $(\omega_n, \zeta)$ invariant within `< 0.3%`. | Latin-hypercube / Monte Carlo operating points with spatially placed GFL/GFM inverters, AC redispatch, and heterogeneous $(H_i, R_i, T_{g,i})$. |
| **`P2` (Robustness)** | **Bad-Data / Bursty Dropout Resilience + Real-Time Event Detector** | Additive Gaussian noise and fixed delays do not cover real PDC packet drops `[11]` or false-trigger risk during normal `49.90–50.05 Hz` operation. | Lightweight median/Huber pre-filter + C37.118 `STAT` masking + causal ROCOF-energy event detector validated on synthetic ambient noise + contingencies. |
| **`P3` (Deployment)** | **Compiled Runtime + Typhoon/RTDS Hardware-in-the-Loop (HIL) Shadow Prototype** | Desktop Python timing (`2.04–4.24 ms`) is not deterministic RTOS/HIL evidence. | C++/ONNX port of `Calibrated Ridge (Platt)` + LW-Conformal streaming live C37.118.2 frames over Ethernet in HIL shadow mode (zero closed-loop tripping). |

> **[Quick Self-Check]** Why is a `2.04 ms` median execution time on an `Intel Core i7-9750H` laptop *necessary* encouragement, yet *insufficient* to certify a real-time substation screening system? *(Answer: User-space Python timing excludes wide-area PDC communication and time-alignment latency, lacks deterministic hard-real-time OS worst-case execution bounds under load, omits live bad-data/dropout handling, and has not been validated in hardware-in-the-loop against real field waveforms.)*

# Chapter 9 — Staged Learning Roadmap, Exercises, Debugging Tasks & Reasoning-Based Viva Prep

True mastery means being able to derive answers from first principles, diagnose silent bugs in code, spot methodological flaws in an experiment, and answer tough examiner questions honestly without memorizing scripts. Use this chapter as an active workbook!

---

## 9.1 Four-Stage Staged Study Plan

| Stage | Target Reader | Core Chapters & Labs | Mastery Milestone (How You Know You Are Ready) |
|---|---|---|---|
| **Stage 1: Absolute Beginner** (Days 1–3) | Zero EE / ML / Python background | Ch. 1, Ch. 2, Ch. 5.1–5.2, Exercises 1–4 | Explain frequency, nadir, inertia, CERC `49.50 Hz`, `1.0 s` causality, and trace `scen_gen35_loss650_ren20_ld100_000` in plain English |
| **Stage 2: Intermediate Analyst** (Days 4–7) | Comfortable with basics; building math & ML depth | Ch. 3.1–3.8, Ch. 6.1–6.4, Exercises 5–8 | Derive initial ROCOF, explain Kron reduction + 6-iter $t_0^+$ loop, decode all 14 features, and explain why Ridge beats trees at `20%` reserve |
| **Stage 3: Code & Verification Master** (Days 8–11) | Ready to read, run, test, and debug `pmu_fsa` | Ch. 4, Ch. 5.3–5.5, Appendices B–C, Labs 1–4 | Run all `314` tests, verify `source_tree_sha256` & `make check-docs`, and debug pitfalls like unscaled MLP targets or Check 15 violations |
| **Stage 4: Research Contributor & Defense** (Days 12–15) | Preparing for viva defense or extending the study | Ch. 3.9–3.12, Ch. 6.5–6.6, Ch. 7, Ch. 8, Ch. 9.4 | Defend all 20 viva questions from first principles, state honest limits & access statuses across all 34 references, and design a leak-free `P0`/`P1` extension |

---

## 9.2 Ten Worked Exercises With Complete Step-by-Step Explained Answers

> **[Illustrative Worked Example]** *Exercises 1–10 combine synthetic teaching arithmetic with exact verification against `pmu_fsa` formulas. Try solving each problem on paper before reading the explained solution!*

1. **Exercise 1 (Physics — Initial ROCOF & Inertia Scaling):** A 50.0 Hz system has $H_{\text{tot}} = 300\text{ s}$ on $S_{\text{base}} = 100\text{ MVA}$ and loses $\Delta P = 600\text{ MW}$. Compute initial ROCOF immediately after the trip, and again after $50\%$ renewable inertia displacement ($H_{\text{eff}} = 150\text{ s}$).
   - **Solution:** $\Delta P_{\text{pu}} = 600 / 100 = 6.0\text{ pu}$. Before displacement: $\dot{f}(t_0^+) = -\frac{f_0 \Delta P_{\text{pu}}}{2 H_{\text{tot}}} = -\frac{50 \times 6.0}{2 \times 300} = -0.50\text{ Hz/s}$. After halving $H$ to $150\text{ s}$: $\dot{f}(t_0^+) = -\frac{300}{300} = -1.00\text{ Hz/s}$ (twice as steep!).
2. **Exercise 2 (Per-Unit System — Machine vs. System Droop):** Generator G10 at Bus 39 has $S = 1,200\text{ MVA}$ and $R = 0.05$ on machine base. Compute $R_{\text{sys,pu}}$ on $S_{\text{base}} = 100\text{ MVA}$, and compute its unsaturated steady-state MW contribution to a $-0.50\text{ Hz}$ drop ($\Delta\omega = -0.01\text{ pu}$).
   - **Solution:** $R_{\text{sys,pu}} = 0.05 \times (100 / 1200) = 0.004167\text{ pu}$ (`ieee39_data.py:133`). Unsaturated output boost: $\Delta P_m = -\Delta\omega / R_{\text{sys,pu}} = 0.01 / 0.004167 = 2.40\text{ pu} = 240\text{ MW}$ (which is $20\%$ of $1,200\text{ MVA}$—note that at nominal $1,000\text{ MW}$ dispatch, its $20\%$ ceiling is $P_{\max} = \min(1200, 1200) = 1,200\text{ MW}$, so $+200\text{ MW}$ headroom saturates before $+240\text{ MW}$!).
3. **Exercise 3 (Signal Processing — 5-Point Backward OLS ROCOF):** Given 5 consecutive 50-fps samples ($\Delta t = 0.02\text{ s}$): $[50.000, 49.985, 49.972, 49.961, 49.952]\text{ Hz}$, compute the 5-point causal backward OLS ROCOF and explain why its noise variance is $20\times$ lower than a 2-point finite difference.
   - **Solution:** $\widehat{\text{ROCOF}}_4 = \frac{2(49.952 - 50.000) + (49.961 - 49.985)}{10 \times 0.02} = \frac{2(-0.048) + (-0.024)}{0.20} = \frac{-0.120}{0.20} = -0.600\text{ Hz/s}$. Variance check: $\operatorname{Var}_{\text{5pt}} = \frac{12\sigma_f^2}{5(24)\Delta t^2} = \frac{0.1\sigma_f^2}{\Delta t^2}$ vs. $\operatorname{Var}_{\text{2pt}} = \frac{2\sigma_f^2}{\Delta t^2}$, ratio $= 0.1 / 2 = 1/20 = 0.05$ (**$95.00\%$ reduction**).
4. **Exercise 4 (Causality Check):** A contingency trips at $t_0 = 1.00\text{ s}$ and hits its dense nadir at $t_{\text{nadir}} = 2.94\text{ s}$. Is this contingency strictly causal at $T_{\text{obs}} = 1.0\text{ s}$, $1.5\text{ s}$, and $2.0\text{ s}$? Compute exact $t_{\text{lead}}$ for each.
   - **Solution:** $t_{\text{lead}} = t_{\text{nadir}} - (t_0 + T_{\text{obs}})$. At $1.0\text{ s}$: $2.94 - 2.00 = +0.94\text{ s}$ (CAUSAL). At $1.5\text{ s}$: $2.94 - 2.50 = +0.44\text{ s}$ (CAUSAL). At $2.0\text{ s}$: $2.94 - 3.00 = -0.06\text{ s} < 0$ (**NON-CAUSAL — EXCLUDED by Check 14!** This is literally the exact `1` excluded scenario in our dataset!).
5. **Exercise 5 (Linear Algebra — Kron Voltage Reconstruction):** Why does $\mathbf{V}_{\text{bus}} = \mathbf{K}\mathbf{E}'$ (`K = -inv(Y_NN) @ Y_NG`) reconstruct all 39 substation voltages exactly without running Newton–Raphson at every time step, and under what assumption does this break?
   - **Solution:** Because all network loads are represented as linear shunt admittances inside $\mathbf{Y}_{NN}$ (`I_N = 0`), Kirchhoff's Current Law is linear in $\mathbf{V}_{\text{bus}}$, giving $\mathbf{Y}_{NG}\mathbf{E}' + \mathbf{Y}_{NN}\mathbf{V}_{\text{bus}} = \mathbf{0} \implies \mathbf{V}_{\text{bus}} = -\mathbf{Y}_{NN}^{-1}\mathbf{Y}_{NG}\mathbf{E}'$. It ceases to be exact if loads follow nonlinear constant-power ($I = (S/V)^*$) or dynamic induction-motor behavior during $t > t_0$ (which is why our code runs 6 constant-$P$ iterations at $t_0^+$ before locking $\mathbf{Y}_{\text{red,post}}$!).
6. **Exercise 6 (ML — Ridge Extrapolation vs. Tree Leaf-Floor Clipping):** Suppose training nadirs lie in $[48.70, 49.90]\text{ Hz}$ and a new high-RES test event has true nadir $48.20\text{ Hz}$. Explain mathematically why GBDT can never predict $48.20\text{ Hz}$ while Ridge can.
   - **Solution:** Every leaf value in a regression tree is a weighted mean of training labels in that leaf, and a GBDT sum of additive step functions built on training residuals plateaus flat outside the training feature bounding box—bounding predictions near $[48.70, 49.90]\text{ Hz}$. Ridge computes $b + \mathbf{w}^\top \mathbf{z}$, which continues linearly for arbitrarily large negative `freq_dev_integral` and `freq_drop_end`, predicting $48.20\text{ Hz}$ smoothly!
7. **Exercise 7 (Calibration — Platt Sigmoid & Midpoint):** Using our live Platt parameters $A = 74.5693$, $B = -3690.9075$, compute $\hat{P}(y_{\text{sec}} = 1 \mid s)$ at $s = 49.55\text{ Hz}$, $s = 49.50\text{ Hz}$, and $s = 49.45\text{ Hz}$.
   - **Solution:** At $49.55\text{ Hz}$: $z = 74.5693(49.55) - 3690.9075 = +4.001 \implies \hat{p} = (1 + e^{-4.001})^{-1} = 0.9820$. At $49.50\text{ Hz}$: $z = +0.274 \implies \hat{p} = 0.5681$ (notice $\hat{p} = 0.568 < \tau = 0.66$, so a borderline $49.50\text{ Hz}$ prediction conservatively triggers an alarm!). At $49.45\text{ Hz}$: $z = -3.455 \implies \hat{p} = 0.0306$.
8. **Exercise 8 (Safety Statistics — Clopper–Pearson & Bayes Ratio):** Suppose a classifier misses $0$ out of $n = 113$ insecure OOF contingencies. Compute its exact one-sided 95% Clopper–Pearson upper FNR bound, and compute the Bayes-optimal threshold $\tau$ when missing an emergency is $10\times$ costlier than a false alarm.
   - **Solution:** $\text{FNR}_{\text{CP95}} = 1 - 0.05^{1/113} = 1 - 0.973837 = 0.026163$ (**`2.62%`**). Bayes cutoff for $C_{\text{FN}}/C_{\text{FP}} = 10$: $\tau = 10 / (1 + 10) = 0.9091$.
9. **Exercise 9 (Conformal Prediction — Exact Order Statistic):** With $N_{\text{cal}} = 70$ disjoint validation residuals and target confidence $1 - \alpha = 0.95$, which rank $k$ is selected, and what is the exact finite-sample marginal coverage lower bound?
   - **Solution:** $k = \lceil (1 - 0.05)(70 + 1) \rceil = \lceil 67.45 \rceil = 68$. Finite-sample marginal ID coverage guarantee: $k / (N_{\text{cal}} + 1) = 68 / 71 = 0.957746$ (**`95.77%`**).
10. **Exercise 10 (Multiple Testing — Holm Step-Down):** Three models compared against Ridge yield raw permutation $p$-values: Model X $= 0.001$, Model Y $= 0.020$, Model Z $= 0.040$. Apply Holm's adjustment at $\alpha = 0.05$. Which comparisons remain significant?
    - **Solution:** Sorted ranks $r = 1, 2, 3$ ($m = 3$): $p_{\text{Holm},X} = 3 \times 0.001 = 0.003$ (**sig**); $p_{\text{Holm},Y} = \max(0.003, 2 \times 0.020) = 0.040$ (**sig**); $p_{\text{Holm},Z} = \max(0.040, 1 \times 0.040) = 0.040$ (**sig**!). Notice naive Bonferroni ($3 \times 0.040 = 0.120$) would have missed both Y and Z!

---

## 9.3 Hands-On Code-Reading, Debugging & Experiment-Design Scenarios

### Four Code-Reading & Debugging Labs

- **Lab 1 (Audit Check 15 Mutation Guard):** Open `tests/test_validator_mutations.py` and trace how `_pm_exceeds_pmax_below_nameplate` mutates a synthetic scenario so `Pm = 300 MW > Pmax = 210 MW` while still `< S_mva = 350 MVA`. Run `PYTHONPATH=src .venv/bin/python3 -m pytest tests/test_validator_mutations.py -v` and verify Check 15 catches it!
- **Lab 2 (Verify Channel Firewall):** Inspect `src/pmu_fsa/features/extractor.py` and `tests/test_feature_causality.py`. Write a 5-line test passing a modified `metadata["ground_truth_nadir"] = 99.0` into `FeatureExtractor.extract_from_window()` and confirm all 14 extracted features change by `0.000e+00`!
- **Lab 3 (Reproduce the Unscaled-MLP Trap Safely in a Scratch Script):** In Python, fit raw `sklearn.neural_network.MLPRegressor(hidden_layer_sizes=(64,64), solver="lbfgs", random_state=42)` directly on `train` features and raw `y ~ 49.5 Hz`, then compare its LOGO error against `MLPNadirRegressor` (`TransformedTargetRegressor`). Watch with your own eyes how forgetting target scaling creates an artificial `50+ mHz` collapse!
- **Lab 4 (Check Provenance & SSOT Guards):** Run `PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py --check` and `PYTHONPATH=src .venv/bin/python3 -m pytest tests/test_provenance.py tests/test_doc_consistency.py -v`. Trace how `source_tree_sha256()` hashes the exact 42 files listed in `src/pmu_fsa/provenance.py:22-36`.

### Four Experiment-Design Anti-Pitfall Scenarios (Spot the Flaw!)

1. **Scenario A (Data Leakage in Scaling & Conformal Calibration):** *A teammate fits `StandardScaler` on all 750 scenarios before splitting `train`/`val`/`test`, and computes Split Conformal residuals on `train + val` after fitting the regressor on `train + val`. Why are both metrics invalid?*
   - **Diagnosis:** Fitting `StandardScaler` on all 750 rows leaks OOD mean/variance into training (`train` must be fit strictly on `train`!). Computing conformal residuals on the *same* data used to fit the regressor violates split-conformal exchangeability—training residuals are artificially tiny, destroying the `95.77%` coverage guarantee!
2. **Scenario B (Random Split Illusion on Cartesian Grids):** *A colleague shuffles all 750 scenarios randomly 80/20 and proudly reports GBDT got `4.5 mHz` MAE across all regimes. Why is this misleading?*
   - **Diagnosis:** Random shuffling puts $50\%$ RES and $0.70\times$ load neighbors right inside the training set, converting hard extrapolation into trivial nearest-neighbor interpolation! Only grouped CV (`LOGO`/`LOLO`/`LORO`) and disjoint OOD splits reveal true transfer error (`GBDT 22.4 mHz LOLO`, `26.8 mHz OOD-RES`).
3. **Scenario C (Test-Set Threshold Tuning):** *Someone sweeps $\tau \in [0.1, 0.9]$ on ID `test` ($N=52$), finds $\tau = 0.73$ gives `0` missed emergencies and `0` false alarms, and reports "0% FNR". What is wrong?*
   - **Diagnosis:** Two errors: (1) tuning $\tau$ on `test` is **threshold leakage** (`[16]`)—$\tau$ must be locked strictly on OOF validation data (`tau = 0.66`); (2) even `0/31` misses on `test` never proves `0%` true FNR (exact 95% Clopper–Pearson upper bound on $0/31$ is `9.2%`!).
4. **Scenario D (Clean-Noise Mismatch Confounding):** *An experiment trains Ridge on clean data ($\alpha = 10^{-4}$), evaluates it on `20 mHz` noisy PMU streams, sees `262.0 mHz` MAE, and concludes "linear models cannot tolerate PMU noise." What is the confound?*
   - **Diagnosis:** It confounds model capacity with train/test distribution mismatch! Training Ridge with matched noise (`Matched-Noise Ridge`) selects stronger L2 regularization automatically and cuts `20 mHz` MAE by **`57×`** down to **`4.6 mHz`**, beating Matched-Noise GBDT!

---

## 9.4 Twenty Realistic Viva / Technical Defense Questions With First-Principles Reasoning

<div class="viva-item"><strong>Q1. Why does simple Ridge regression beat Gradient Boosting and Random Forest across every grouped CV and OOD axis?</strong><br>
Under our primary <code>20%</code> nameplate-capped spinning reserve, most contingencies operate in the smooth linear regime where uniform Approach B RES derating leaves aggregate <code>(&omega;_n, &zeta;)</code> invariant to within <code>&lt; 0.3%</code> (exact Bus 31 drift <code>+0.26% / -0.17%</code>). Thus <code>f_nadir</code> is nearly affine in early causal features. Ridge fits that global hyperplane smoothly (<code>4.3 / 4.4 / 3.3 mHz</code> LOGO/LOLO/LORO; <code>5.6 mHz</code> OOD-All), whereas tree ensembles pay a staircase discretization penalty and clip at their minimum training leaf (<code>48.70 Hz</code>) when unseen <code>OOD-RES</code> drops to <code>48.20 Hz</code>.</div>

<div class="viva-item"><strong>Q2. Does your result mean linear models are always better than nonlinear ML for power grids?</strong><br>
<strong>No—and our Reserve-Adequacy Sweep proves exactly when linearity breaks!</strong> Tightening reserve from <code>20%</code> to <code>10%</code> (below the <code>16.1%</code> largest unit share) saturates <code>564/750</code> scenarios with <code>95</code> non-arresting (nadirs down to <code>45.3096 Hz</code>). Those hard valve kinks shatter linear superposition: Ridge ID MAE jumps to <code>108.6 mHz</code>, and nonlinear trees overtake Ridge decisively (RF <code>36.4</code>, HGB <code>37.9</code>, GBDT <code>43.2 mHz</code>; <code>2.51&times;</code> reversal).</div>

<div class="viva-item"><strong>Q3. How does your target-scaled MLP perform in nested grouped CV, and why do you still recommend Ridge over MLP?</strong><br>
Properly target-scaled <code>MLPNadirRegressor</code> (via <code>TransformedTargetRegressor</code>) generalizes very well—<code>6.8 mHz</code> LOGO, <code>11.9 mHz</code> LOLO, <code>3.3 mHz</code> LORO, beating every tree ensemble. We still recommend Ridge because Ridge beats MLP on LOGO/LOLO pooled &amp; worst-fold transfer (<code>14.4</code> vs. <code>15.7 mHz</code> on <code>gen_38</code>), beats MLP significantly on OOD-All (<code>5.6</code> vs. <code>7.0 mHz</code>, <code>p_Holm = 0.0018</code>), and is convex and OS-deterministic whereas L-BFGS MLP has mild cross-OS local-minima sensitivity.</div>

<div class="viva-item"><strong>Q4. What is the exact legal basis for your <code>49.50 Hz</code> security threshold?</strong><br>
Directly inspected primary PDFs of <strong>CERC (IEGC) Regulations, 2023</strong> (<code>L-1/265/2022/CERC</code>, Gazette No. 488, eff. Oct. 1, 2023; unchanged in 2024 Amendment): Reg. 30(1)–(2) sets <code>50.000 Hz</code> nominal (<code>49.900–50.050 Hz</code> band); Reg. 29(12) Table 2 sets Stage-1 UFLS at <code>49.40 Hz</code> (&amp; Note 2 PSP/ESS auto-disconnect prior to Stage-1); and <strong>Annexure-2, Clause 6(b)</strong> (incorporated by Reg. 30(10)(f)) verbatim mandates reference-contingency nadir <code>&ge; 49.5 Hz</code> (at least <code>0.1 Hz</code> above Stage-1 UFLS).</div>

<div class="viva-item"><strong>Q5. Explain the exact difference between pre-lag setpoint clipping and your implemented post-lag non-windup governor limit.</strong><br>
Pre-lag clipping clips the command inside the lag (<code>T_g dP_m/dt = clip(P_m0 - &Delta;&omega;/R, 0, P_max) - P_m</code>), approaching <code>P_max</code> only asymptotically. Our <code>dynamic_engine.py</code> drives the lag with the unclipped command and freezes the integrator derivative <code>dP_m/dt = 0</code> whenever <code>P_m</code> hits <code>[0, P_max]</code> pushing outward, applying <code>P_m,eff = clip(P_m, 0, P_max)</code>. This reaches <code>P_max</code> in finite time without integrator windup; Check 15 independently confirms <code>0.0 MW</code> applied excess and <code>0.0079 pu</code> max pre-clip RK45 step overshoot (<code>&lt; 0.01 pu</code> tolerance).</div>

<div class="viva-item"><strong>Q6. What happens if you enforce true MW capability <code>&radic;(S&sup2; - Q_0&sup2;)</code> instead of treating MVA nameplate as a unity-PF MW cap?</strong><br>
Our sensitivity sweep (<code>rating_basis_sensitivity.csv</code>) shows all loads <code>0.70–1.10&times;</code> remain pre-fault feasible, saturation rises from <code>272</code> to <code>351</code> scenarios, <code>17</code> contingencies become non-arresting (all at <code>1.10&times;</code> load, <code>0</code> at <code>0.70–1.00&times;</code>), and <code>6</code> security labels flip (<code>2</code> in ID). We disclose this openly in the Abstract, §VIII-A, and Chapter 3.4 rather than hiding the unity-PF assumption.</div>

<div class="viva-item"><strong>Q7. Why does your post-disturbance Kron reduction run 6 fixed-point conductance updates at <code>t_0+</code>, and why is Bus 39's <code>1,100 MW</code> trip slightly shallower than Bus 38's <code>913 MW</code> trip?</strong><br>
Pure constant-impedance loads shed power proportional to <code>|V|&sup2;</code> during reactive voltage sag. To reduce artificial load shedding while retaining fast Kron-reduced integration, <code>_build_post_disturbance_kron()</code> runs 6 fixed-point updates <code>G_L = P_L / max(|V_post|&sup2;, 0.65)</code> (floor <code>|V| &ge; &radic;0.65 &approx; 0.8062 pu</code>) before locking <code>Y_red,post</code>. On Bus 39's severe <code>1.10&times;</code> trip, local voltages sag below <code>0.8062 pu</code> and deliver ~<code>542.6 MW</code> of instantaneous voltage-dependent load relief, explaining its slightly shallower nadir than Bus 38.</div>

<div class="viva-item"><strong>Q8. Why is held-out ID <code>test</code> (<code>N = 52</code>) only secondary evidence compared to nested grouped CV?</strong><br>
Because on a Cartesian grid, <code>42/52</code> (<code>80.8%</code>) of ID test scenarios share the exact <code>(bus, loss, RES)</code> triplet with an adjacent <code>&plusmn;0.10&times;</code> load neighbor in <code>train + val</code>! Nested grouped CV (10-fold LOGO, 3-fold LOLO, 3-fold LORO on all <code>270</code> ID runs with inner <code>GroupKFold</code> tuning) eliminates all group overlap and tests genuine structural transfer.</div>

<div class="viva-item"><strong>Q9. How do you guarantee zero data leakage between internal ODE states and observable PMU features?</strong><br>
Hard file-level channel isolation: internal rotor angles, speeds, powers, and true COI frequency live exclusively in <code>data/raw_sim/*.npz</code>. Observable bus PMU waveforms live in <code>data/raw/*.npz</code>. <code>FeatureExtractor</code> reads only top-level PMU arrays, is programmatically blocked from truth metadata, and Check 4 (<code>4_nan_inf_and_channel_separation</code>) + <code>tests/test_feature_causality.py</code> enforce zero leakage automatically.</div>

<div class="viva-item"><strong>Q10. Why does PMU-reconstructed frequency differ from true COI frequency by <code>3.17 mHz</code>, and what does that mean for model accuracy?</strong><br>
Real PMUs do not measure hidden rotor speeds or live unit inertias <code>H_i</code>; they observe substation bus frequencies. By Milano &amp; Ortega's Frequency Divider <code>[25]</code>, bus frequencies are electrical-distance-weighted mixtures of rotor speeds. Area-weighted bus averaging incurs <code>3.17 mHz</code> RMSE vs. true COI (<code>4.78 mHz</code> in <code>OOD-RES</code>), setting a natural <code>~3–5 mHz</code> structural floor that explains why Ridge saturates near <code>3.0–5.6 mHz</code>.</div>

<div class="viva-item"><strong>Q11. What is the difference between 5-point backward OLS ROCOF and 26-point window OLS ROCOF noise reduction?</strong><br>
Never conflate them! Instantaneous 5-point backward OLS (<code>compute_causal_rocof</code>) reduces white-noise ROCOF variance by exactly <strong><code>95.00%</code> (<code>20&times;</code>; <code>94.99%</code> MC)</strong> vs. 2-point finite differences. A full 26-point (<code>0.50 s</code>) window OLS slope reduces variance by <strong><code>99.97%</code></strong> (analytical &amp; MC) at the cost of wider temporal averaging.</div>

<div class="viva-item"><strong>Q12. Why do you recommend <code>Calibrated Ridge (Platt)</code> over <code>Calibrated Ridge (Isotonic)</code> even though Isotonic gets <code>0.0000</code> Brier on ID test?</strong><br>
A <code>0.0000</code> Brier score on <code>N = 52</code> means the 6-knot PAVA step function outputs extreme probabilities of exact <code>0.0</code> and <code>1.0</code> on cleanly separated points—not proof of perfect calibration! In safety-critical screening, claiming <code>100.00%</code> certainty is indefensible and breaks cost-ratio thresholding. Smooth 2-parameter Platt scaling never outputs <code>0</code> or <code>1</code>, generalizes cleanly on OOD (<code>0.0105</code> Brier), and aligns with Niculescu-Mizil &amp; Caruana <code>[22]</code> for small <code>N_cal = 218</code>.</div>

<div class="viva-item"><strong>Q13. How was the safety decision threshold <code>&tau; = 0.66</code> selected without test-set leakage, and what does <code>0/31</code> ID misses prove statistically?</strong><br>
<code>&tau; = 0.66</code> was locked strictly on <code>N_OOF = 218</code> (<code>113</code> insecure) 5-fold cross-fitted training/validation probabilities using the <code>Val_Zero_Missed_Safe</code> rule—zero exposure to <code>test</code> or <code>ood_test</code> (adopting <code>DSA-SafetyBench [16]</code>). Even <code>0/113</code> OOF misses does <em>not</em> prove 0% risk: Clopper–Pearson <code>[33]</code> proves true FNR is at most <code>2.62%</code> at 95% confidence. Evaluated once on held-out sets, <code>&tau; = 0.66</code> yields <code>0/31</code> ID and <code>1/277</code> OOD missed emergencies.</div>

<div class="viva-item"><strong>Q14. How does Locally-Weighted Split Conformal Prediction deliver finite-sample guarantees, and why does it beat GBDT CQR by &gt;14&times; in sharpness?</strong><br>
Fitting <code>split_base_model_</code> on proper <code>train</code> (<code>N = 148</code>) and taking the <code>k = 68</code>th normalized residual on disjoint <code>val</code> (<code>N_cal = 70</code>) yields Lei et al.'s finite-sample ID coverage guarantee <code>68/71 = 95.77%</code> (modulo mild <code>val</code> hyperparameter selection dependence). Scaling by <code>&sigma;(x) = 1 + &gamma; d_5(x) / median_train(d_5)</code> keeps ID width at <code>0.0208 Hz</code> (<code>96.2%</code> cov.) and automatically widens <code>+18.3%</code> to <code>0.0246 Hz</code> OOD (<code>91.5%</code> cov.). GBDT CQR (<code>0.3441 Hz</code>) is much wider because quantile histogram trees have high estimation variance on <code>N = 148</code>.</div>

<div class="viva-item"><strong>Q15. Why did clean-trained Ridge fail at <code>20 mHz</code> PMU noise, and how did Matched-Noise training solve it?</strong><br>
On clean noiseless data, hyperparameter selection picks tiny <code>&alpha; = 10^-4</code>, allowing highly correlated features (<code>freq_drop_end</code>, <code>freq_drop_max</code>) to carry large opposite-signed weights that cancel cleanly. Injecting <code>20 mHz</code> independent noise destroys that cancellation, blowing MAE up to <code>262.0 mHz</code>. Matched-noise training exposes Ridge to the target noise distribution during tuning, selecting larger <code>&alpha;</code> and cutting <code>20 mHz</code> error by <code>57&times;</code> down to <code>4.6 mHz</code> (beating Matched GBDT!).</div>

<div class="viva-item"><strong>Q16. Your baseline models assume oracle fault time <code>t_0 = 1.0 s</code>—doesn't a realistic <code>200 ms</code> event-detection delay break Ridge?</strong><br>
Yes, if you deploy a <code>0 ms</code>-trained Ridge model directly on <code>200 ms</code>-shifted windows (<code>272.4 mHz</code> MAE, missing <code>26/31</code> ID emergencies; <code>1 s</code> pre-event baseline cuts it to <code>164.1 mHz</code>, still unsafe). Our study proves this is a train/serve misalignment rather than missing information: retraining Calibrated Ridge on delay-augmented windows (<code>0–200 ms</code>) drops <code>200 ms</code> MAE to <code>4.2 mHz</code> ID / <code>5.2 mHz</code> OOD with just <code>1</code> ID / <code>5</code> OOD missed!</div>

<div class="viva-item"><strong>Q17. Why did you choose <code>T_obs = 1.0 s</code> instead of <code>0.5 s</code> or <code>2.0 s</code>?</strong><br>
Under uniform <code>train + val</code> fitting, <code>0.5 s</code> has higher error (Ridge <code>5.9 / 9.1 mHz</code> ID/OOD) while <code>2.0 s</code> violates strict pre-nadir causality on <code>1</code> heavy-load OOD event (<code>t_lead_min = -0.06 s</code>) and leaves only <code>0.29 s</code> mean lead time. <code>T_obs = 1.0 s</code> achieves <code>100%</code> strict causality (<code>750/750</code>), <code>1.29 s</code> mean (<code>0.94 s</code> min) warning lead time, and <code>3.0 / 5.6 mHz</code> Ridge MAE.</div>

<div class="viva-item"><strong>Q18. Why is <code>freq_dev_integral</code> the #1 most important feature physically?</strong><br>
In a first-order governor-swing system, cumulative frequency deviation <code>&int;(f(t) - f_0)dt</code> directly measures the integrated kinetic-energy deficit extracted from synchronous rotors and drives proportional-lag primary governor response. Permuting it degrades GBDT MAE by <code>+168.7 mHz</code> (<code>75.7%</code> impurity share)—over <code>4.9&times;</code> larger than #2 <code>freq_drop_end</code> (<code>+34.2 mHz</code>).</div>

<div class="viva-item"><strong>Q19. Does your <code>2.04 ms</code> latency prove real-time grid deployment readiness?</strong><br>
<strong>Absolutely not—and we state that candidly.</strong> <code>2.04 ms</code> pure Calibrated Ridge Platt (<code>10.2%</code> of a <code>20 ms</code> frame) and <code>4.24 ms</code> with LW-Split Conformal (<code>21.2%</code>) confirm algorithmic lightness in user-space Python on an <code>Intel Core i7-9750H CPU @ 2.60GHz</code>. Real utility deployment still requires a compiled RTOS runtime, live C37.118.2 PDC ingestion, bad-data handling, event detection, and HIL testing (Chapter 8).</div>

<div class="viva-item"><strong>Q20. How do you guarantee that every single number in your paper, slides, tables, and this textbook matches the verified code state?</strong><br>
Via three automated reproducibility layers: (1) <code>source_tree_sha256</code> fingerprints all <code>42</code> result-source files (<code>120cb5b7477b70bb...</code>), verified by <code>tests/test_provenance.py</code>; (2) <code>results/summary.json</code> serves as our Single Source of Truth rendered into all 4 docs via <code>scripts/render_docs.py</code> and guarded by <code>make check-docs</code> + <code>tests/test_doc_consistency.py</code>; and (3) this textbook's <code>build_learning_guide.py</code> pulls every number, traced scenario, tracked file, and AST API symbol live at build time—backed by all <code>314</code> passing <code>pytest</code> tests.</div>

# Appendix A — Complete Notation, Symbols & Units Reference + Plain-English Glossary

## A.1 Mathematical Symbols & Physical Units Reference

| Symbol | Units | Plain-English Meaning |
|---|---|---|
| $f_0$, $f(t)$ | $\text{Hz}$ | Nominal grid frequency ($50.000\text{ Hz}$) and instantaneous frequency at time $t$ |
| $\omega_0 = 2\pi f_0$ | $\text{rad/s}$ | Nominal synchronous electrical angular velocity ($314.159\text{ rad/s}$) |
| $\Delta\omega_i = (f_i - f_0)/f_0$ | $\text{pu}$ | Per-unit rotor speed deviation of generator $i$ ($-0.01\text{ pu} = -0.50\text{ Hz}$) |
| $\delta_i(t)$ | $\text{rad}$ | Internal synchronous rotor electrical angle of generator $i$ |
| $f_{\text{COI}}(t)$ | $\text{Hz}$ | Inertia-weighted Center-of-Inertia system frequency (ground-truth label source) |
| $f_{\text{sys,pmu}}(t)$ | $\text{Hz}$ | Bus-count area-weighted wide-area frequency reconstructed strictly from PMUs |
| $f_{\text{nadir}}, t_{\text{nadir}}$ | $\text{Hz}, \text{s}$ | Minimum post-fault COI frequency and its exact continuous arrival time (Brent refined) |
| $f_{\text{secure}}$ | $\text{Hz}$ | Regulatory security floor ($49.50\text{ Hz}$, CERC IEGC 2023 Annexure-2 Clause 6(b)) |
| $t_0, T_{\text{obs}}, t_{\text{lead}}$ | $\text{s}$ | Disturbance inception ($1.0\text{ s}$), causal observation window ($1.0\text{ s}$), warning lead time $t_{\text{nadir}} - (t_0 + T_{\text{obs}})$ |
| $S_{\text{base}}, S_i$ | $\text{MVA}$ | System power base ($100.0\text{ MVA}$) and generator $i$ apparent nameplate rating |
| $P_{m,i}, P_{e,i}, P_{\max,i}$ | $\text{pu}$ (or $\text{MW}$) | Generator mechanical power state, electrical power output, and spinning-reserve ceiling |
| $Q_0, P_{\text{cap}}$ | $\text{MVAR}, \text{MW}$ | Pre-fault reactive output and strict active capability $\sqrt{S_i^2 - Q_{0,i}^2}$ |
| $H_i, H_{\text{tot}}$ | $\text{s}$ | Unit and fleet rotational inertia constants on $100\text{ MVA}$ base ($H_{\text{tot}} = 324.7\text{ s}$) |
| $D_i, R_i, R_{\text{sys},i}, T_{g,i}$ | $\text{pu}, \text{pu}, \text{pu}, \text{s}$ | Damping ($2.0$), machine droop ($0.05$), system-base droop, 1st-order governor lag ($4.20\text{ s}$) |
| $m$ | — | Dispatch-relative spinning reserve margin ($0.20$ primary; swept $0.10, 0.15, 0.20, \text{None}$) |
| $\eta_s, p_{\text{ren}}, \lambda_s$ | — | Outage fraction $\{0.40, 0.70, 1.00\}$, target RES share $[0.10, 0.50]$, load scale $[0.70, 1.10]$ |
| $\alpha$ (RES) / $\alpha$ (Ridge / Conformal) | — | Non-slack RES derating factor / Ridge L2 penalty / conformal miscoverage rate ($0.05$) |
| $E'_i, X'_{d,i}$ | $\text{pu}$ | Classical constant internal transient EMF and $d$-axis transient reactance |
| $\mathbf{Y}_{\text{bus}}, \mathbf{Y}_{\text{red}}, \mathbf{K}$ | $\text{pu}$ | $39 \times 39$ network admittance, $10 \times 10$ Kron-reduced admittance, $39 \times 10$ voltage map |
| $\omega_n, \zeta$ | $\text{rad/s}, \text{—}$ | Aggregate 2nd-order SFR natural frequency and damping ratio |
| $\mathbf{x}_s \in \mathbb{R}^{14}, \mathbf{z}_s$ | mixed / — | Raw 14-feature causal vector and train-standardized feature vector |
| $A, B, \tau$ | $\text{Hz}^{-1}, \text{—}, \text{—}$ | Platt sigmoid slope/intercept and OOF-locked probability safety decision cutoff ($0.66$) |
| $\hat{q}, \gamma, \bar{d}_5(\mathbf{x}), \hat{\sigma}(\mathbf{x})$ | $\text{Hz}, \text{—}, \text{—}, \text{—}$ | Conformal quantile, k-NN scale weight, mean 5-NN distance, local difficulty multiplier |
| $p_{\text{Holm}}, \text{FNR}_{\text{CP95}}$ | — | Holm-adjusted two-sided permutation $p$-value and Clopper–Pearson 95% FNR upper bound |

## A.2 Plain-English Glossary

- **Active Power ($P$, MW):** Real work-performing power whose imbalance directly speeds up or slows down grid frequency.
- **Anti-Windup (Post-Lag Non-Windup Limit):** Control rule freezing $\dot{P}_m = 0$ when a turbine valve hits $[0, P_{\max}]$ so the internal state cannot drift endlessly past physical limits.
- **Approach B (Uniform RES Derating):** Modeling converter-interfaced renewables by uniformly scaling non-slack synchronous $(H, D, R^{-1})$ by $(1-\alpha)$ at fixed pre-fault dispatch.
- **Brier Score:** Mean squared error between predicted security probability and binary truth $\frac{1}{N}\sum(\hat{p}_i - y_i)^2$ (lower is better).
- **Center of Inertia (COI):** Inertia-weighted average speed of all online synchronous generators; the physical gold standard for grid-wide frequency.
- **Channel Firewall:** Strict separation keeping internal rotor ODE states (`data/raw_sim/`) isolated from observable bus PMU waveforms (`data/raw/`).
- **Clopper–Pearson Bound:** Exact conservative binomial confidence limit quantifying worst-case true miss rate even when zero misses occur in finite samples.
- **Conformalized Quantile Regression (CQR):** Distribution-free conformal calibration applied to lower/upper quantile regression predictions.
- **Contingency ($N-1$):** Sudden loss of a single major grid component (here, a synchronous generator tripping off-line).
- **Droop ($R$):** Proportional speed-governor slope dictating how much extra mechanical power a generator supplies per unit drop in frequency.
- **Expected Calibration Error (ECE):** Weighted average mismatch between predicted probabilities and observed event frequencies across 10 bins.
- **Frequency Divider:** Physical law (`[25]`) showing bus frequencies are electrical-distance-weighted averages of generator speeds, causing the $3.17\text{ mHz}$ PMU-vs.-COI gap.
- **Frequency Nadir ($f_{\text{nadir}}$):** Lowest frequency reached after a power loss before governor response arrests the fall.
- **Grouped Cross-Validation (`LOGO`/`LOLO`/`LORO`):** Holding out entire generators, outage fractions, or RES levels per fold to test genuine structural generalization.
- **Holm–Bonferroni Adjustment:** Step-down multiple-testing correction preventing false discoveries when comparing many models simultaneously.
- **Inertia ($H$):** Kinetic energy stored in spinning steel generator rotors that cushions sudden power deficits.
- **Isotonic Regression (PAVA):** Non-parametric monotonic step-function calibration via Pool-Adjacent-Violators; saturates to 0/1 on small calibration sets.
- **Kron Reduction:** Algebraic elimination (Schur complement) reducing a 39-bus network to a $10 \times 10$ generator-only admittance matrix.
- **Leaf-Floor Clipping:** Failure of tree models (CART/RF/GBDT/HGB) to extrapolate below the lowest nadir observed in their training leaves.
- **Locally-Weighted Split Conformal Prediction:** Distribution-free 95% prediction interval whose width scales adaptively with 5-NN distance from training data.
- **Matched-Noise Training:** Training a model on synthetic noisy PMU streams matching the test noise level to prevent collinearity amplification.
- **Out-of-Distribution (OOD):** Evaluation scenarios outside the training operating envelope (here $40\text{–}50\%$ RES and $0.70\text{–}0.80\times$ light load).
- **Out-of-Fold (OOF) Predictions:** Honest predictions made on each training fold by a model that never saw that fold—used for leak-free Platt/PAVA calibration and $\tau$ locking.
- **Per-Unit (`pu`):** Dimensionless normalization dividing all powers by $S_{\text{base}} = 100\text{ MVA}$ and voltages by bus nominal kV.
- **Phasor Measurement Unit (PMU):** GPS-synchronized substation sensor streaming voltage phasors and frequency at $50\text{ fps}$ ($20\text{ ms}$/frame).
- **Platt Scaling:** Smooth 2-parameter logistic sigmoid converting continuous nadir predictions into well-behaved probabilities.
- **ROCOF:** Rate of Change of Frequency ($df/dt$, $\text{Hz/s}$), estimated here via noise-suppressing causal 5-point backward OLS and window OLS.
- **Single Source of Truth (SSOT):** Architectural rule that all rendered docs pull metrics deterministically from `results/summary.json`.
- **`source_tree_sha256`:** Content-based cryptographic fingerprint across all 42 result-source files verifying artifact provenance.
- **Spinning Reserve:** Synchronized online turbine headroom immediately available to arrest a frequency drop before valve saturation.
- **Strict Pre-Nadir Causality:** Requirement that $t_0 + T_{\text{obs}} < t_{\text{nadir}} - 10^{-6}\text{ s}$ so zero future information enters the prediction.
- **Under-Frequency Load Shedding (UFLS / UFR):** Automated emergency disconnection of consumer feeders (CERC Stage-1 at $49.40\text{ Hz}$) to stop total grid collapse.


---

# Appendix B — Complete Tracked-File Inventory (Live from `git ls-files`)

Generated live at commit **`91f097c`** (`286` tracked files total; `42` files included in `source_tree_sha256`). Repetitive generated binary/table outputs are grouped cleanly in Section B.3 to keep the main listing readable while preserving 100% file-level accounting.

## B.1 Tracked-File Summary by Category

| Category | Tracked Files |
|---|---:|
| Root metadata, config & docs | 16 |
| Core library (`src/pmu_fsa/`) | 32 |
| CLI scripts (`scripts/`) | 11 |
| Automated tests (`tests/`) | 25 |
| Documentation, templates & vendor (`docs/`) | 13 |
| Audit & verification reports (`reports/`) | 11 |
| Data manifest & processed matrices (`data/`) | 12 |
| Trained serialized models (`models/`) | 25 |
| Result tables (`results/tables/`) | 107 |
| Publication figures (`results/figures/`) | 34 |
| Result top-level summaries (`results/*.{json,md}`) | 3 |
| **Total Git-Tracked Files (`git ls-files`)** | **286** |

## B.2 Individual Listing of Canonical Source, Config, Script, Test, Doc, Report & Manifest Files

| Tracked File Path | In `source_tree_sha256`? | Role |
|---|---:|---|
| `.gitattributes` | No | Root project metadata, packaging, build or deliverable file |
| `.gitignore` | No | Root project metadata, packaging, build or deliverable file |
| `BTP_Complete_Project_Guide.pdf` | No | Root project metadata, packaging, build or deliverable file |
| `CITATION.cff` | No | Root project metadata, packaging, build or deliverable file |
| `CONTRIBUTIONS.md` | No | Root project metadata, packaging, build or deliverable file |
| `LICENSE` | No | Root project metadata, packaging, build or deliverable file |
| `Makefile` | No | Root project metadata, packaging, build or deliverable file |
| `README.md` | No | Root project metadata, packaging, build or deliverable file |
| `pyproject.toml` | No | Root project metadata, packaging, build or deliverable file |
| `requirements.lock` | Yes | Root project metadata, packaging, build or deliverable file |
| `requirements.txt` | No | Root project metadata, packaging, build or deliverable file |
| `results/dataset_quality_report.md` | No | Root project metadata, packaging, build or deliverable file |
| `results/evaluation_report.md` | No | Root project metadata, packaging, build or deliverable file |
| `results/summary.json` | No | Root project metadata, packaging, build or deliverable file |
| `setup.py` | No | Root project metadata, packaging, build or deliverable file |
| `configs/default_50hz.yaml` | Yes | Canonical 50 Hz benchmark configuration |
| `src/pmu_fsa/__init__.py` | Yes | Root project metadata, packaging, build or deliverable file |
| `src/pmu_fsa/evaluation/__init__.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/coi_gap.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/detection_delay.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/grouped_cv.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/interpretability.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/latency.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/noise_stress.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/ood_generalization.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/sensitivity.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/statistical_tests.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/evaluation/threshold_validation.py` | Yes | Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency |
| `src/pmu_fsa/features/__init__.py` | Yes | Strict pre-nadir causal windowing & 14-feature extraction |
| `src/pmu_fsa/features/extractor.py` | Yes | Strict pre-nadir causal windowing & 14-feature extraction |
| `src/pmu_fsa/features/window_slicer.py` | Yes | Strict pre-nadir causal windowing & 14-feature extraction |
| `src/pmu_fsa/models/__init__.py` | Yes | Regressors, classifiers, Platt/PAVA calibration & conformal UQ |
| `src/pmu_fsa/models/calibrated_gb.py` | Yes | Regressors, classifiers, Platt/PAVA calibration & conformal UQ |
| `src/pmu_fsa/models/calibration_metrics.py` | Yes | Regressors, classifiers, Platt/PAVA calibration & conformal UQ |
| `src/pmu_fsa/models/classifiers.py` | Yes | Regressors, classifiers, Platt/PAVA calibration & conformal UQ |
| `src/pmu_fsa/models/conformal.py` | Yes | Regressors, classifiers, Platt/PAVA calibration & conformal UQ |
| `src/pmu_fsa/models/regressors.py` | Yes | Regressors, classifiers, Platt/PAVA calibration & conformal UQ |
| `src/pmu_fsa/pipeline/__init__.py` | Yes | ExperimentConfig & ExperimentPipeline orchestration |
| `src/pmu_fsa/pipeline/run_experiments.py` | Yes | ExperimentConfig & ExperimentPipeline orchestration |
| `src/pmu_fsa/provenance.py` | Yes | Content-based source_tree_sha256 provenance |
| `src/pmu_fsa/quantize.py` | Yes | Cross-OS deterministic feature/target quantization |
| `src/pmu_fsa/simulation/__init__.py` | Yes | Physics simulation, IEEE 39-bus, RES, PMU & 15-check validator |
| `src/pmu_fsa/simulation/dataset_validator.py` | Yes | Physics simulation, IEEE 39-bus, RES, PMU & 15-check validator |
| `src/pmu_fsa/simulation/dynamic_engine.py` | Yes | Physics simulation, IEEE 39-bus, RES, PMU & 15-check validator |
| `src/pmu_fsa/simulation/ieee39_data.py` | Yes | Physics simulation, IEEE 39-bus, RES, PMU & 15-check validator |
| `src/pmu_fsa/simulation/pmu_recorder.py` | Yes | Physics simulation, IEEE 39-bus, RES, PMU & 15-check validator |
| `src/pmu_fsa/simulation/renewables.py` | Yes | Physics simulation, IEEE 39-bus, RES, PMU & 15-check validator |
| `src/pmu_fsa/simulation/scenario_generator.py` | Yes | Physics simulation, IEEE 39-bus, RES, PMU & 15-check validator |
| `scripts/build_pdfs.py` | No | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/build_summary.py` | Yes | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/evaluate_all.py` | Yes | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/extract_features.py` | Yes | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/generate_figures.py` | Yes | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/generate_project_guide.py` | No | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/render_docs.py` | No | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/run_all.py` | Yes | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/run_reserve_study.py` | Yes | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/run_simulations.py` | Yes | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `scripts/train_models.py` | Yes | CLI pipeline, training, evaluation, summary, figure & PDF script |
| `tests/__init__.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/e2e/__init__.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/conftest.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/run_e2e.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier1_r1_simulation.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier1_r2_features.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier1_r3_models.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier1_r4_benchmarks.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier2_boundaries.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier3_combinations.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier4_scenarios.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier5_adversarial_models_eval.py` | No | Five-tier end-to-end verification test suite |
| `tests/e2e/test_tier5_adversarial_sim_features.py` | No | Five-tier end-to-end verification test suite |
| `tests/test_adversarial_sim_features.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_benchmarks.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_doc_consistency.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_feature_causality.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_methodology_fixes.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_models.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_objective1_fixes.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_pmu_recorder.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_provenance.py` | No | Content-based source_tree_sha256 provenance |
| `tests/test_quantize.py` | No | Cross-OS deterministic feature/target quantization |
| `tests/test_simulation.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `tests/test_validator_mutations.py` | No | Unit, causality, methodology, provenance & SSOT tests |
| `docs/BTP_Final_Presentation.html` | No | Rendered manuscript or presentation deliverable |
| `docs/BTP_Final_Presentation.pdf` | No | Rendered manuscript or presentation deliverable |
| `docs/IEEE_BTP_Research_Paper.md` | No | Rendered manuscript or presentation deliverable |
| `docs/IEEE_BTP_Research_Paper.pdf` | No | Rendered manuscript or presentation deliverable |
| `docs/references_verified.json` | No | 34-entry CrossRef/DOI/primary-PDF verified bibliography |
| `docs/references_verified.md` | No | 34-entry CrossRef/DOI/primary-PDF verified bibliography |
| `docs/templates/BTP_Final_Presentation.html.tmpl` | No | SSOT document template rendered by render_docs.py |
| `docs/templates/IEEE_BTP_Research_Paper.md.tmpl` | No | SSOT document template rendered by render_docs.py |
| `docs/templates/README.md.tmpl` | No | SSOT document template rendered by render_docs.py |
| `docs/templates/generate_project_guide.py.tmpl` | No | SSOT document template rendered by render_docs.py |
| `docs/vendor/README.md` | No | Vendored offline JS library (marked.js / MathJax) |
| `docs/vendor/marked.min.js` | No | Vendored offline JS library (marked.js / MathJax) |
| `docs/vendor/tex-svg.js` | No | Vendored offline JS library (marked.js / MathJax) |
| `reports/final_verification.md` | No | Historical / master-audit verification record |
| `reports/independent_audit.md` | No | Historical / master-audit verification record |
| `reports/master_audit/objective1_fixes_and_claim_evidence_map.md` | No | Historical / master-audit verification record |
| `reports/master_audit/progress.md` | No | Historical / master-audit verification record |
| `reports/master_audit/stage_a_baseline_inventory.md` | No | Historical / master-audit verification record |
| `reports/master_audit/stage_b1_b2_physics_pmu_audit.md` | No | Historical / master-audit verification record |
| `reports/master_audit/stage_b3_b4_ml_eval_audit.md` | No | Historical / master-audit verification record |
| `reports/master_audit/stage_b5_literature_matrix.md` | No | Historical / master-audit verification record |
| `reports/master_audit/stage_b7_baseline_reproduction.md` | No | Historical / master-audit verification record |
| `reports/master_audit/stage_c_cleanup_record.md` | No | Historical / master-audit verification record |
| `reports/stage0_verification.md` | No | Historical / master-audit verification record |
| `data/manifest.json` | No | SHA-256 checksums for all 1,510 data files & 15/15 checks |
| `results/dataset_quality_report.md` | No | Root project metadata, packaging, build or deliverable file |
| `results/evaluation_report.md` | No | Root project metadata, packaging, build or deliverable file |
| `results/summary.json` | No | Root project metadata, packaging, build or deliverable file |

## B.3 Grouped Listing of Repetitive Generated Artifacts

- **`data/processed/` (11 files):** `extraction_report.json`, `features.csv`, `features.npz`, `features_t0.5s.csv`, `features_t0.5s.npz`, `features_t1.0s.csv`, `features_t1.0s.npz`, `features_t1.5s.csv`, `features_t1.5s.npz`, `features_t2.0s.csv`, `features_t2.0s.npz`.
- **`models/` (25 files):** `analytical.joblib`, `best_classifier.joblib`, `best_regressor.joblib`, `calibrated_gb.joblib`, `calibrated_gb_iso.joblib`, `calibrated_gb_platt.joblib`, `calibrated_ridge.joblib`, `calibrated_ridge_iso.joblib`, `calibrated_ridge_platt.joblib`, `conformal_diagnostics.json`, `dt.joblib`, `dt_clf.joblib`, `gbdt.joblib`, `gbdt_clf.joblib`, `lgbm.joblib`, `lgbm_clf.joblib`, `linear.joblib`, `logistic_clf.joblib`, `mean.joblib`, `mlp.joblib`, `physics_sfr.joblib`, `rf.joblib`, `rf_clf.joblib`, `svr.joblib`, `training_metrics.json`.
- **`results/figures/` (34 files = 17 dual PNG/PDF pairs):** `fig01_system_and_architecture.{png,pdf}`, `fig02_generation_loss_response.{png,pdf}`, `fig03_causal_window_illustration.{png,pdf}`, `fig04_pmu_and_feature_distributions.{png,pdf}`, `fig05_nadir_parity_and_residuals.{png,pdf}`, `fig06_regression_model_comparison.{png,pdf}`, `fig07_classification_and_safety.{png,pdf}`, `fig08_calibration_reliability.{png,pdf}`, `fig09_window_sensitivity.{png,pdf}`, `fig10_ood_generalization.{png,pdf}`, `fig11_pmu_noise_robustness.{png,pdf}`, `fig12_feature_importance_and_ablation.{png,pdf}`, `fig13_latency_and_learning_curve.{png,pdf}`, `fig14_statistical_and_latency_distributions.{png,pdf}`, `fig15_reserve_adequacy_sweep.{png,pdf}`, `fig16_grouped_cv_generalization.{png,pdf}`, `fig17_detection_delay_sweep.{png,pdf}`.
- **`results/tables/` (107 files = 55 CSV + 52 Markdown mirrors):** `calibration_comparison.csv`, `canonical_features.csv`, `coi_vs_pmu_gap.csv`, `dataset_composition.csv`, `detection_delay_sweep.csv`, `feature_ablations.csv`, `feature_correlations_pearson.csv`, `feature_correlations_spearman.csv`, `feature_importance.csv`, `frequency_threshold_sensitivity.csv`, `grouped_cv_folds.csv`, `grouped_cv_summary.csv`, `hyperparameter_tuning.csv`, `latency_model_comparison.csv`, `latency_profile.csv`, `latency_stages.csv`, `latency_trials.csv`, `learning_curve.csv`, `limitations_and_assumptions.csv`, `measurement_noise.csv`, `measurement_noise_matched.csv`, `measurement_noise_ridge.csv`, `measurement_noise_stress.csv`, `model_configurations.csv`, `multiseed_rank_stability.csv`, `multiseed_stability.csv`, `nadir_regression.csv`, `ood_generalization.csv`, `ood_generalization_ridge.csv`, `ood_model_comparison.csv`, `ood_regime_breakdown.csv`, `partition_summary.csv`, `rating_basis_sensitivity.csv`, `reliability_bins.csv`, `reserve_adequacy_models.csv`, `reserve_adequacy_sweep.csv`, `scenario_partitioning.csv`, `security_classification.csv`, `statistical_tests_classification.csv`, `statistical_tests_regression.csv`, `statistical_tests_regression_ood.csv`, `statistical_tests_regression_ridge.csv`, `subgroup_feature_shifts.csv`, `subgroup_performance.csv`, `system_configuration.csv`, `threshold_selection_validation.csv`, `threshold_sweep.csv`, `threshold_sweep_safety.csv`, `uncertainty_coverage.csv`, `window_feature_importance.csv`, `window_sensitivity.csv`, `window_sensitivity_ood.csv`, `window_sensitivity_ood_common.csv`, `window_sensitivity_ridge.csv`, `window_sensitivity_ridge_ood.csv`.
- **Gitignored Local Simulation Waveforms (reproducible via `scripts/run_simulations.py`):** `data/raw/*.npz` (`750` observable PMU files) and `data/raw_sim/*.npz` (`750` internal rotor-state ODE files), all SHA-256 verified inside `data/manifest.json`.


---

# Appendix C — Complete Project API Reference (Live Python AST Extraction)

Every project-defined class, method, and top-level function across `src/pmu_fsa/` and `scripts/` is extracted live via Python's `ast` module at commit **`91f097c`**—covering **43 modules**, **46 classes**, **249 methods**, and **246 top-level functions** (**541 total symbols**).

### `src/pmu_fsa/evaluation/coi_gap.py` (199 lines)
*Quantify PMU bus-count system frequency vs. inertia-weighted COI frequency gap & dense nadir delta.* **Internal connections:** `pmu_fsa.simulation.pmu_recorder`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _load_npz_dict` (L22) | `(path: Union[str, Path]) -> Dict[str, Any]` | Internal helper (no docstring). | reads files |
| `def compute_scenario_coi_pmu_metrics` (L30) | `(raw_pmu: Dict[str, Any], raw_sim: Dict[str, Any], t_obs: float = 1.0) -> Dict[str, Any]` | Compute exact COI-vs-PMU discrepancy and 50-fps vs dense-integrator nadir delta for one scenario. | pure / returns value |
| `def _aggregate_regime_row` (L108) | `(regime_label: str, df_sub: pd.DataFrame) -> Dict[str, Any]` | Internal helper (no docstring). | pure / returns value |
| **`class COIPMugapAnalyzer`** (L134) | — | Evaluates PMU vs. COI system-frequency discrepancy and 50-fps vs. dense nadir delta. | stateful class (3 methods) |
| &nbsp;&nbsp;`COIPMugapAnalyzer.__init__` (L137) | `(self, t_obs: float = 1.0) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`COIPMugapAnalyzer.evaluate_pairs` (L140) | `(self, paired_scenarios: Sequence[Tuple[Dict[str, Any], Di...) -> Dict[str, Any]` | Compute per-scenario and regime-aggregated COI-vs-PMU & dense-nadir metrics. | pure / returns value |
| &nbsp;&nbsp;`COIPMugapAnalyzer.evaluate_directories` (L175) | `(self, raw_pmu_dir: Union[str, Path], raw_sim_dir: Union[str, Path]) -> Dict[str, Any]` | Load matched ``.npz`` pairs from ``raw_pmu_dir`` and ``raw_sim_dir`` and analyze them. | pure / returns value |

### `src/pmu_fsa/evaluation/detection_delay.py` (421 lines)
*Detection-delay sensitivity sweep & pre-event 1 s baseline evaluation.* **Internal connections:** `pmu_fsa.evaluation.noise_stress`, `pmu_fsa.evaluation.sensitivity`, `pmu_fsa.features.extractor`, `pmu_fsa.features.window_slicer`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.simulation.pmu_recorder`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def compute_pre_event_baseline_hz` (L31) | `(scenario: Dict[str, Any], pre_window_s: float = 1.0, fallback_f_nominal: float = 50....` | Compute strictly pre-event mean PMU system frequency over ``[t_event - pre_window_s, t_event)``. | pure / returns value |
| `def extract_delayed_features_batch` (L57) | `(scenarios: Sequence[Dict[str, Any]], delay_ms: float, t_obs: float = 1.0, baseline_m...` | Extract canonical 14 features from ``[t_event + delay, t_event + delay + t_obs]``. | pure / returns value |
| **`class DetectionDelayBenchmark`** (L135) | — | Evaluates deployed PMU-FSA models under event-detection trigger delays and pre-event baselines. | stateful class (4 methods) |
| &nbsp;&nbsp;`DetectionDelayBenchmark.__init__` (L138) | `(self, delays_ms: Sequence[int] = DEFAULT_DELAY_MS, t_obs: float = 1.0, threshold_hz:...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`DetectionDelayBenchmark._resolve_or_fit_models` (L159) | `(self, train_scens: List[Dict[str, Any]], val_scens: List[Dict[str, Any]], models: Op...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`DetectionDelayBenchmark._fit_delay_augmented_ridge` (L224) | `(self, train_scens: List[Dict[str, Any]], val_scens: List[Dict[str, Any]], baseline_m...` | Calibrated Ridge (Platt) trained on windows at EVERY swept delay, not only delay 0. | pure / returns value |
| &nbsp;&nbsp;`DetectionDelayBenchmark.run` (L266) | `(self, scenarios: List[Dict[str, Any]], models: Optional[Dict[str, Any]] = None, base...` | Run full detection-delay and pre-event baseline sweep across ID Test and OOD-All. | pure / returns value |

### `src/pmu_fsa/evaluation/grouped_cv.py` (776 lines)
*Strict zero-group-leakage Grouped Cross-Validation (LOGO, LOLO, LORO) & Reliability Bins.* **Internal connections:** `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.regressors`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _fold_mean_t_ci95` (L98) | `(values: Sequence[float], lower_clip: Optional[float] = 0.0) -> Dict[str, float]` | Internal helper (no docstring). | pure / returns value |
| `def nested_tune_ridge_alpha` (L128) | `(X_train: np.ndarray, y_train: np.ndarray, train_groups: np.ndarray, alpha_grid: Sequ...` | Tune Ridge alpha strictly inside a fold's training set via nested inner grouped split. | pure / returns value |
| `def _format_fold_id` (L173) | `(scheme: str, group_val: Any) -> str` | Internal helper (no docstring). | pure / returns value |
| `def _extract_group_vector` (L183) | `(meta_df: pd.DataFrame, scheme: str) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| `def build_reliability_bins_table` (L194) | `(y_true: np.ndarray, model_probs: Dict[str, Tuple[str, np.ndarray]], split_label: str...` | Build reliability curve bin table with explicit per-bin sample counts. | pure / returns value |
| **`class GroupedCVEvaluator`** (L236) | — | Zero-group-leakage LOGO, LOLO, and LORO cross-validation across all core models. | stateful class (8 methods) |
| &nbsp;&nbsp;`GroupedCVEvaluator.__init__` (L239) | `(self, threshold_hz: float = 49.5, schemes: Sequence[str] = ('LOGO', 'LOLO', 'LORO'),...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`GroupedCVEvaluator._build_inner_group_splits` (L256) | `(n_train: int, train_groups: np.ndarray, seed: int, max_splits: int = 3) -> List[Tupl...` | Build zero-group-leakage inner CV splits strictly inside an outer fold's training pool. | pure / returns value |
| &nbsp;&nbsp;`GroupedCVEvaluator._build_single_regressor` (L280) | `(self, key: str, hp: Dict[str, Any], fold_seed: int) -> Any` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`GroupedCVEvaluator._build_single_classifier` (L333) | `(self, key: str, hp: Dict[str, Any], fold_seed: int) -> Any` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`GroupedCVEvaluator._nested_tune_fold_hyperparams` (L361) | `(self, X_train: np.ndarray, y_train: np.ndarray, y_sec_train: np.ndarray, train_group...` | Tune model hyperparameters strictly inside an outer fold's training groups. | pure / returns value |
| &nbsp;&nbsp;`GroupedCVEvaluator._make_regressors` (L415) | `(self, ridge_alpha: float, fold_seed: int, fold_hyperparams: Optional[Dict[str, Dict[...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`GroupedCVEvaluator._make_classifiers` (L442) | `(self, ridge_alpha: float, fold_seed: int, fold_hyperparams: Optional[Dict[str, Dict[...` | Return list of (key, display_name, estimator, needs_continuous_y_nadir). | pure / returns value |
| &nbsp;&nbsp;`GroupedCVEvaluator.run` (L532) | `(self, X_id: Any, y_nadir_id: np.ndarray, meta_id: pd.DataFrame) -> Dict[str, Any]` | Run LOGO, LOLO, and LORO grouped cross-validation on all ID scenarios. | pure / returns value |

### `src/pmu_fsa/evaluation/interpretability.py` (657 lines)
*Physical interpretability, permutation/impurity importance, correlations, and ablations.* **Internal connections:** `pmu_fsa.evaluation.sensitivity`, `pmu_fsa.features.extractor`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.regressors`, `pmu_fsa.simulation.pmu_recorder`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _resolve_feature_names` (L58) | `(X: Any, feature_names: Optional[Sequence[str]] = None) -> List[str]` | Internal helper (no docstring). | pure / returns value |
| **`class InterpretabilityAnalyzer`** (L70) | — | Computes feature importance, collinearity diagnostics, subgroup shifts, and ablations. | stateful class (11 methods) |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.__init__` (L73) | `(self, t_obs: float = 1.0, threshold: float = 49.5, f_nominal: float = 50.0, seed: in...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.compute_permutation_importance` (L86) | `(model: Any, X: Any, y: Any, feature_names: Optional[Sequence[str]] = None, task: str...` | Compute permutation importance (mean & std increase in MAE or Brier loss across repeats). | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.compute_impurity_importance` (L140) | `(model: Any, feature_names: Optional[Sequence[str]] = None) -> pd.DataFrame` | Extract normalized tree impurity (or standardized coefficient) feature importances. | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.compute_correlation_matrix` (L174) | `(X: Any, feature_names: Optional[Sequence[str]] = None) -> Dict[str, Any]` | Compute 14x14 Pearson and Spearman correlation matrices plus rank/condition diagnostics. | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer._mask_partial_pmu_scenarios` (L210) | `(scenarios: List[Dict[str, Any]], observed_buses_1based: Sequence[int] = CANONICAL_13...` | Mask unobserved buses to NaN and recompute wide-area PMU frequency strictly from observed buses. | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer._downsample_scenarios_to_25fps` (L248) | `(scenarios: List[Dict[str, Any]]) -> List[Dict[str, Any]]` | Downsample 50 fps PMU streams to 25 fps (stride=2) and recompute causal 25-fps ROCOF. | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.run_feature_group_ablations` (L282) | `(self, scenarios: List[Dict[str, Any]], regressor_type: str = 'gbdt', classifier_type...` | Evaluate feature-group & observability ablations with strict pre-nadir and partition isolation. | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.compute_multiseed_rank_stability` (L464) | `(X_train: Any, y_train: Any, X_eval: Any, y_eval: Any, feature_names: Optional[Sequen...` | Evaluate feature-importance rank stability across random seeds. | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.compute_importance_across_windows` (L534) | `(self, scenarios: List[Dict[str, Any]], windows: Sequence[float] = (0.5, 1.0, 1.5, 2....` | Track permutation and impurity importance evolution across observation windows T_obs. | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.compute_subgroup_feature_shifts` (L580) | `(X: Any, y_nadir: Any, y_secure: Any, meta: Any, feature_names: Optional[Sequence[str...` | Quantify physical feature distribution shifts across RES %, outage MW, and security status. | pure / returns value |
| &nbsp;&nbsp;`InterpretabilityAnalyzer.dataframe_to_markdown` (L642) | `(df: pd.DataFrame) -> str` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/evaluation/latency.py` (657 lines)
*Hardware-measured 6-stage online latency profiler and real ODE simulation benchmark.* **Internal connections:** `pmu_fsa.features.extractor`, `pmu_fsa.features.window_slicer`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.regressors`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _summarize_timings_ms` (L23) | `(samples_ms: List[float]) -> Dict[str, float]` | Internal helper (no docstring). | pure / returns value |
| `def detect_cpu_brand` (L46) | `() -> str` | Detect a non-empty human-readable CPU brand string across macOS, Windows, and Linux. | writes files, spawns subprocess |
| `def collect_hardware_software_info` (L94) | `() -> Dict[str, Any]` | Collect CPU, OS, and scientific Python library versions for benchmark provenance. | pure / returns value |
| **`class LatencyBenchmark`** (L112) | — | Profiles 6-stage online prediction latency against real DynamicSimulator ODE execution. | stateful class (7 methods) |
| &nbsp;&nbsp;`LatencyBenchmark.__init__` (L115) | `(self, budget_total_ms: float = 10.0, budget_feat_ms: float = 5.0, budget_infer_ms: f...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`LatencyBenchmark._generate_synthetic_sample` (L128) | `(self, n_samples: int = 501, fps: int = 50) -> Dict[str, Any]` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`LatencyBenchmark.measure_ode_simulation` (L165) | `(self, scenarios: Optional[List[Dict[str, Any]]] = None, n_sim_runs: int = 6, warmup_...` | Measure actual DynamicSimulator.simulate() runtime across representative contingencies. | pure / returns value |
| &nbsp;&nbsp;`LatencyBenchmark.profile` (L247) | `(self, extractor_fn: Optional[Callable] = None, model: Optional[Any] = None, regresso...` | Profile all 6 online assessment stages (>=100 reps, 10 warmups) and ODE simulation. | pure / returns value |
| &nbsp;&nbsp;`LatencyBenchmark.profile_batch_scaling` (L548) | `(self, model: Optional[Any] = None, batch_sizes: Optional[List[int]] = None, n_featur...` | Measure batch inference latency and throughput across batch sizes. | pure / returns value |
| &nbsp;&nbsp;`LatencyBenchmark.to_stages_dataframe` (L596) | `(self, profile_result: Dict[str, Any]) -> pd.DataFrame` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`LatencyBenchmark.to_markdown` (L621) | `(self, profile_result: Dict[str, Any]) -> str` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/evaluation/noise_stress.py` (976 lines)
*PMU measurement noise stress benchmark: matched-noise vs clean-trained mismatch (multi-trial MC).* **Internal connections:** `pmu_fsa.evaluation.sensitivity`, `pmu_fsa.features.extractor`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.regressors`, `pmu_fsa.simulation.pmu_recorder`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _tune_ridge_alpha_on_val` (L201) | `(X_train: np.ndarray, y_train: np.ndarray, X_val: Optional[np.ndarray], y_val: Option...` | Tune Ridge alpha strictly on train -> val (min val MAE); zero test/OOD exposure. | pure / returns value |
| `def _eval_regression_and_classification` (L225) | `(y_hat: np.ndarray, p_sec: np.ndarray, y_true: np.ndarray, ys_true: np.ndarray, thres...` | Internal helper (no docstring). | pure / returns value |
| `def _mean_std` (L266) | `(vals: Sequence[float]) -> Tuple[float, float]` | Internal helper (no docstring). | pure / returns value |
| **`class _ScenarioGroupedCalibratedModel`** (L41) | — | Leak-free calibrated continuous-nadir model fitted with scenario-grouped OOF CV. | stateful class (6 methods) |
| &nbsp;&nbsp;`_ScenarioGroupedCalibratedModel.__init__` (L48) | `(self, family: str, method: str, threshold: float = 49.5, alpha: float = 0.1, gbdt_pa...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`_ScenarioGroupedCalibratedModel._make_base` (L73) | `(self) -> Any` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`_ScenarioGroupedCalibratedModel.fit_grouped` (L86) | `(self, X_aug_blocks: List[np.ndarray], y_nadir: np.ndarray) -> '_ScenarioGroupedCalib...` | Fit using K-fold scenario-grouped OOF calibration and refit on all augmented blocks. | mutates `self` |
| &nbsp;&nbsp;`_ScenarioGroupedCalibratedModel.predict_nadir` (L161) | `(self, X: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`_ScenarioGroupedCalibratedModel._calibrate_single` (L164) | `(self, score: float) -> float` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`_ScenarioGroupedCalibratedModel.predict_proba` (L191) | `(self, X: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| **`class MeasurementNoiseBenchmark`** (L275) | — | Evaluates prediction and calibration degradation under additive Gaussian PMU noise. | stateful class (9 methods) |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark.__init__` (L285) | `(self, noise_levels: Optional[List[float]] = None, rocof_noise_levels: Optional[List[...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark._inject_noise_into_scenarios` (L314) | `(self, scenarios: List[Dict[str, Any]], noise_std: float, seed: int) -> List[Dict[str...` | Inject reproducible Gaussian noise into PMU bus frequencies, magnitudes, and angles, then recompute causal ROCOF and PMU system frequency through production PMURe... | pure / returns value |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark._extract_noisy_features` (L367) | `(self, scenarios: List[Dict[str, Any]], extractor: FeatureExtractor, noise_std: float...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark.run` (L382) | `(self, scenarios: List[Dict[str, Any]], regressor_type: str = 'gbdt', classifier_type...` | Train on clean train (+ val) and evaluate across PMU noise levels on held-out test. | pure / returns value |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark.run_matched_vs_mismatched` (L560) | `(self, scenarios: List[Dict[str, Any]], noise_levels: Optional[Sequence[float]] = Non...` | Run unconfounded matched-noise vs. clean-trained mismatch Monte Carlo study. | pure / returns value |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark.matched_to_dataframe` (L881) | `(results: Dict[str, Any]) -> pd.DataFrame` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark.compare_ols_vs_endpoint_rocof` (L886) | `(scenarios: Optional[List[Dict[str, Any]]] = None, noise_std: float = 0.03, n_trials:...` | Compare Monte Carlo slope variance of windowed OLS vs 2-point finite difference. | pure / returns value |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark.to_dataframe` (L951) | `(self, results: Dict[str, Any]) -> pd.DataFrame` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`MeasurementNoiseBenchmark.to_markdown` (L959) | `(self, results: Dict[str, Any]) -> str` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/evaluation/ood_generalization.py` (452 lines)
*Out-of-distribution generalization benchmark across RES, load, and combined regimes.* **Internal connections:** `pmu_fsa.evaluation.sensitivity`, `pmu_fsa.features.extractor`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.regressors`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| **`class OODGeneralizationBenchmark`** (L22) | — | Evaluates held-out ID test vs OOD-RES, OOD-Load, and OOD-Combined regimes without clamping. | stateful class (7 methods) |
| &nbsp;&nbsp;`OODGeneralizationBenchmark.__init__` (L25) | `(self, id_range: Tuple[float, float] = (0.1, 0.3), ood_range: Tuple[float, float] = (...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`OODGeneralizationBenchmark._classify_scenario_regime` (L53) | `(self, scen: Dict[str, Any]) -> str` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`OODGeneralizationBenchmark._evaluate_subset` (L77) | `(self, label: str, X_sub: np.ndarray, y_sub: np.ndarray, ys_sub: np.ndarray, reg: Any...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`OODGeneralizationBenchmark.run` (L173) | `(self, scenarios: List[Dict[str, Any]], regressor_type: str = 'gbdt', classifier_type...` | Train on ID train (+ calibrate on ID val) and evaluate strictly on held-out ID test vs OOD. | pure / returns value |
| &nbsp;&nbsp;`OODGeneralizationBenchmark.to_regime_dataframe` (L373) | `(self, report: Dict[str, Any]) -> pd.DataFrame` | Export multi-regime table (Held-Out ID Test, OOD-RES, OOD-Load, OOD-Combined, OOD-All). | pure / returns value |
| &nbsp;&nbsp;`OODGeneralizationBenchmark.to_dataframe` (L399) | `(self, report: Dict[str, Any]) -> pd.DataFrame` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`OODGeneralizationBenchmark.to_markdown` (L418) | `(self, report: Dict[str, Any]) -> str` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/evaluation/sensitivity.py` (609 lines)
*Observation window sensitivity benchmark across T_obs lengths (strictly leak-free & unsmoothed).* **Internal connections:** `pmu_fsa.features.extractor`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.regressors`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def split_scenarios_by_partition` (L23) | `(scenarios: List[Dict[str, Any]], random_state: int = 42) -> Tuple[List[Dict[str, Any...` | Partition scenarios into (train, val, test, ood_test, protocol_name) without data leakage. | pure / returns value |
| **`class WindowSensitivityBenchmark`** (L83) | — | Evaluates leak-free regression, classification, calibration, and lead time across T_obs. | stateful class (8 methods) |
| &nbsp;&nbsp;`WindowSensitivityBenchmark.__init__` (L86) | `(self, window_lengths: Optional[List[float]] = None, regressor_type: str = 'gbdt', cl...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`WindowSensitivityBenchmark.filter_causal_scenarios` (L117) | `(cls, scenarios: List[Dict[str, Any]], t_obs: float) -> Tuple[List[Dict[str, Any]], L...` | Filter scenarios strictly to those satisfying t_0 + t_obs < t_nadir (lead_time > 0). | pure / returns value |
| &nbsp;&nbsp;`WindowSensitivityBenchmark._extract_lead_times` (L137) | `(scenarios: List[Dict[str, Any]], t_obs: float) -> List[float]` | Compute remaining lead time t_nadir - (t_disturb + t_obs) per scenario. | pure / returns value |
| &nbsp;&nbsp;`WindowSensitivityBenchmark._evaluate_split_at_window` (L160) | `(self, eval_scens: List[Dict[str, Any]], X_eval: np.ndarray, y_eval: np.ndarray, y_se...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`WindowSensitivityBenchmark.run` (L268) | `(self, scenarios: List[Dict[str, Any]], split_ratio: float = 0.7, default_window_mode...` | Run leak-free, strictly pre-nadir window sensitivity sweep across configured window lengths. | pure / returns value |
| &nbsp;&nbsp;`WindowSensitivityBenchmark.run_multi_model_sweep` (L542) | `(self, scenarios: List[Dict[str, Any]], regressor_types: Optional[List[str]] = None, ...` | Run window sensitivity sweep across multiple regressors and classifiers. | spawns subprocess |
| &nbsp;&nbsp;`WindowSensitivityBenchmark.to_dataframe` (L577) | `(self, results: Dict[str, Any], split: str = 'id_test') -> pd.DataFrame` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`WindowSensitivityBenchmark.to_markdown` (L592) | `(self, results: Dict[str, Any], split: str = 'id_test') -> str` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/evaluation/statistical_tests.py` (644 lines)
*Statistical significance tests, paired bootstrap CIs, learning curves, and multi-seed stability.* **Internal connections:** `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.regressors`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _resolve_metric_fn` (L19) | `(metric: str \| Callable[[np.ndarray, np.nd...) -> Callable[[np.ndarray, np.ndarray],...` | Internal helper (no docstring). | pure / returns value |
| `def paired_bootstrap_ci` (L46) | `(y_true: Any, y_pred: Any, metric: str \| Callable[[np.ndarray, np.nd... = 'mae', n_b...` | Compute scenario-level bootstrap confidence interval for a metric. | pure / returns value |
| `def holm_adjust_pvalues` (L102) | `(p_values: Sequence[float]) -> List[float]` | Apply Holm (1979) step-down FWER adjustment to a family of raw p-values. | pure / returns value |
| `def _sign_flip_permutation_pvalue` (L121) | `(diff_per_scen: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float` | Two-sided paired sign-flip permutation p-value under H0: E[d_i] = 0 (symmetric d_i). | pure / returns value |
| `def paired_model_comparison_test` (L151) | `(y_true: Any, pred_a: Any, pred_b: Any, task: str = 'regression', n_boot: int = 1000,...` | Compare Model A vs Model B on identical held-out scenarios via paired sign-flip permutation, null-centered paired bootstrap, and separate Wilcoxon signed-rank dia... | pure / returns value |
| `def compare_all_models_statistical` (L292) | `(y_true: Any, predictions: Dict[str, np.ndarray], reference_model: str, task: str = '...` | Compare a reference model against every baseline model on identical held-out targets with Holm step-down multiple-comparison adjustment across the comparison family. | pure / returns value |
| **`class LearningCurveEvaluator`** (L389) | — | Evaluates held-out test performance across training set fractions [20%, 40%, 60%, 80%, 100%]. | stateful class (4 methods) |
| &nbsp;&nbsp;`LearningCurveEvaluator.__init__` (L392) | `(self, train_fractions: Optional[Sequence[float]] = None, regressor_type: str = 'gbdt...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`LearningCurveEvaluator.run` (L412) | `(self, X_train: np.ndarray, y_train_nadir: np.ndarray, y_train_sec: np.ndarray, X_tes...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`LearningCurveEvaluator.to_dataframe` (L498) | `(self, report: Dict[str, Any]) -> pd.DataFrame` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`LearningCurveEvaluator.to_markdown` (L501) | `(self, report: Dict[str, Any]) -> str` | Internal helper (no docstring). | pure / returns value |
| **`class MultiSeedStabilityEvaluator`** (L513) | — | Evaluates multi-seed training stability across seeds [42, 43, 44, 45, 46] on held-out test. | stateful class (4 methods) |
| &nbsp;&nbsp;`MultiSeedStabilityEvaluator.__init__` (L516) | `(self, seeds: Optional[Sequence[int]] = None, threshold: float = 49.5) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`MultiSeedStabilityEvaluator.run` (L524) | `(self, X_train: np.ndarray, y_train_nadir: np.ndarray, y_train_sec: np.ndarray, X_tes...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`MultiSeedStabilityEvaluator.to_dataframe` (L627) | `(self, report: Dict[str, Any]) -> pd.DataFrame` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`MultiSeedStabilityEvaluator.to_markdown` (L630) | `(self, report: Dict[str, Any]) -> str` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/evaluation/threshold_validation.py` (490 lines)
*Validation-selected probability decision thresholds & cost-sensitive Bayes framing.* **Internal connections:** `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.classifiers`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def clopper_pearson_upper_bound` (L33) | `(k_events: int, n_trials: int, alpha: float = 0.05, one_sided: bool = True) -> float` | Exact Clopper-Pearson upper confidence bound for a binomial proportion k / n. | pure / returns value |
| `def bayes_optimal_threshold` (L60) | `(cost_ratio_fn_to_fp: float) -> float` | Theoretical Bayes threshold tau* = C_FN / (C_FN + C_FP) for predicting Secure (y=1). | pure / returns value |
| `def _evaluate_at_threshold` (L74) | `(y_true: np.ndarray, p_sec: np.ndarray, tau: float, cost_ratio: float = 1.0, alpha_ci...` | Internal helper (no docstring). | pure / returns value |
| `def select_validation_thresholds` (L120) | `(y_oof: np.ndarray, p_oof: np.ndarray, cost_ratios: Sequence[float] = DEFAULT_COST_RA...` | Select Bayes, empirical cost-minimizing, and zero-missed safety thresholds strictly on OOF data. | pure / returns value |
| `def _compute_outer_oof_probabilities` (L190) | `(model_factory: Any, X_pool: np.ndarray, y_nadir_pool: np.ndarray, y_sec_pool: np.nda...` | Compute strictly out-of-fold calibrated probabilities across train+val (N=218). | pure / returns value |
| **`class ValidationThresholdSelector`** (L218) | — | Zero-leakage OOF validation threshold selector and single-shot test/OOD evaluator. | stateful class (3 methods) |
| &nbsp;&nbsp;`ValidationThresholdSelector.__init__` (L221) | `(self, threshold_hz: float = 49.5, cost_ratios: Sequence[float] = DEFAULT_COST_RATIOS...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`ValidationThresholdSelector._build_model_specs` (L237) | `(self, ridge_alpha: float = 0.1, gbdt_params: Optional[Dict[str, Any]] = None) -> Lis...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`ValidationThresholdSelector.run` (L302) | `(self, X_train: np.ndarray, y_train_nadir: np.ndarray, X_val: Optional[np.ndarray], y...` | Run OOF train+val sweep, select locked thresholds, and evaluate ONCE on ID Test & OOD-All. | pure / returns value |

### `src/pmu_fsa/features/extractor.py` (1047 lines)
*Canonical 14-feature PMU-only causal feature extraction pipeline.* **Internal connections:** `pmu_fsa.features.window_slicer`, `pmu_fsa.quantize`, `pmu_fsa.simulation.pmu_recorder`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def wrap_to_pi` (L189) | `(angle: Union[float, np.ndarray]) -> Union[float, np.ndarray]` | Wrap angle(s) in radians to [-pi, pi). | pure / returns value |
| `def _wrap_deg_180` (L197) | `(angle_deg: Union[float, np.ndarray]) -> Union[float, np.ndarray]` | Wrap angle(s) in degrees to [-180.0, 180.0). | pure / returns value |
| `def _ols_slope` (L205) | `(x: np.ndarray, y: np.ndarray) -> float` | Closed-form OLS linear slope cov(x, y) / var(x). | pure / returns value |
| `def _get_physics_default` (L217) | `(name: str, f_nominal: float = 50.0) -> float` | Fallback channel value when all samples in an array are NaN/Inf. | pure / returns value |
| `def _ffill_1d` (L229) | `(col: np.ndarray, default_val: float) -> np.ndarray` | Causally forward-fill 1D array, backfilling leading NaN/Inf from first valid sample. | pure / returns value |
| `def _validate_and_clean_nans` (L247) | `(arr: np.ndarray, name: str, policy: str = 'raise', f_nominal: float = 50.0) -> np.nd...` | Validate or clean NaN/Inf values according to policy ('raise', 'ignore_unobserved', 'ffill', 'impute'). | pure / returns value |
| `def _prepare_pmu_bus_channel` (L299) | `(arr: np.ndarray, name: str, policy: str, f_nominal: float, observed_buses: Optional[...` | Return (cleaned_2d_array, observed_col_mask) preserving NaN on unobserved PMU columns. | pure / returns value |
| `def _resolve_f_sys_from_traj` (L354) | `(windowed_traj: Dict[str, Any], bus_idx: Optional[int] = None, area_partition: Option...` | Resolve PMU frequency series strictly from observable PMU channels. | pure / returns value |
| `def _infer_fps` (L378) | `(ts: np.ndarray, meta: Dict[str, Any]) -> float` | Internal helper (no docstring). | pure / returns value |
| `def _compute_curvature_ols` (L388) | `(ts: np.ndarray, rocof_sys: np.ndarray, idx_end: int, window_length: int = 5) -> float` | Closed-form OLS slope of causal rocof_sys over [t0, ts[idx_end-1]] in Hz/s^2. | pure / returns value |
| `def calc_initial_rocof` (L404) | `(windowed_traj: Dict[str, Any], delta_t_init: float = 0.1, bus_idx: Optional[int] = N...` | Estimate initial ROCOF over [t_0, min(t_0 + delta_t_init, t_end)] via OLS slope (Hz/s). | pure / returns value |
| `def calc_rocof_metrics` (L421) | `(windowed_traj: Dict[str, Any], bus_idx: Optional[int] = None) -> Tuple[float, float,...` | Return (rocof_peak_neg, rocof_end, rocof_mean) in Hz/s from causal 5-point ROCOF and OLS. | pure / returns value |
| `def calc_max_rocof` (L440) | `(windowed_traj: Dict[str, Any], bus_idx: Optional[int] = None) -> Tuple[float, float]` | Internal helper (no docstring). | pure / returns value |
| `def calc_mean_rocof` (L448) | `(windowed_traj: Dict[str, Any], bus_idx: Optional[int] = None) -> float` | Internal helper (no docstring). | pure / returns value |
| `def calc_delta_f` (L456) | `(windowed_traj: Dict[str, Any], f_nominal: float = 50.0, bus_idx: Optional[int] = Non...` | Return (freq_drop_end, freq_drop_max) in Hz. | pure / returns value |
| `def calc_freq_integral` (L475) | `(windowed_traj: Dict[str, Any], f_nominal: float = 50.0, bus_idx: Optional[int] = Non...` | Return (freq_dev_integral, abs_freq_dev_integral) in Hz*s. | pure / returns value |
| `def calc_interarea_dispersion` (L497) | `(windowed_traj: Dict[str, Any], area_partition: Optional[Dict[int, List[int]]] = None...` | Return (area_freq_spread_max, bus_freq_std_mean) in Hz across the full window. | pure / returns value |
| `def calc_angle_divergence` (L557) | `(windowed_traj: Dict[str, Any], tie_buses: Tuple[int, int] = (4, 5), angle_unit: str ...` | Return (angle_divergence_max, tie_line_angle_excursion) in degrees across the window. | pure / returns value |
| `def calc_coi_acceleration` (L645) | `(windowed_traj: Dict[str, Any], delta_t_init: float = 0.2) -> Tuple[float, float]` | Return (freq_curvature_init, freq_curvature_mean) true d^2f/dt^2 in Hz/s^2. | pure / returns value |
| `def extract_feature_vector` (L665) | `(windowed_traj: Dict[str, Any], f_nominal: float = 50.0, area_partition: Optional[Dic...` | Return the 14 canonical features ordered according to CANONICAL_FEATURE_NAMES. | pure / returns value |
| `def extract_features` (L679) | `(scenario_or_window: Union[Dict[str, Any], CausalWindo..., t_obs: Optional[float] = N...` | Extract the 14 canonical PMU-only causal features from a scenario or CausalWindow. | pure / returns value |
| `def _quantize_features` (L848) | `(feats: Dict[str, float]) -> Dict[str, float]` | Internal helper (no docstring). | pure / returns value |
| `def extract_features_from_scenario` (L852) | `(scenario: Union[Dict[str, Any], str, Path], t_obs: float = 1.0, **kwargs: Any) -> Di...` | Internal helper (no docstring). | pure / returns value |
| `def extract_feature_dataset` (L1033) | `(scenarios: List[Union[Dict[str, Any], str, P..., t_obs: float = 1.0, as_dataframe: b...` | Extract (X, y_nadir, y_secure, scenario_ids) across a list of scenarios. | pure / returns value |
| **`class FeatureExtractor`** (L860) | — | Stateful wrapper around extract_features for single scenarios and dataset batches. | stateful class (5 methods) |
| &nbsp;&nbsp;`FeatureExtractor.__init__` (L863) | `(self, t_obs: float = 1.0, f_nominal: float = 50.0, delta_t_init: float = 0.1, area_p...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`FeatureExtractor.extract_features_dict` (L884) | `(self, scenario: Union[Dict[str, Any], CausalWindo..., t_obs: Optional[float] = None,...` | Extract 14-feature dictionary using configured window and PMU parameters. | pure / returns value |
| &nbsp;&nbsp;`FeatureExtractor.transform_single` (L920) | `(self, scenario: Union[Dict[str, Any], CausalWindo..., t_obs: Optional[float] = None)...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`FeatureExtractor.extract_scenario` (L927) | `(self, scenario: Union[Dict[str, Any], CausalWindo..., t_obs: Optional[float] = None)...` | Extract single-row 14-column feature DataFrame (or dict if pandas is unavailable). | pure / returns value |
| &nbsp;&nbsp;`FeatureExtractor.transform_batch` (L938) | `(self, scenarios: List[Union[Dict[str, Any], Causal..., t_obs: Optional[float] = None...` | Extract (X, y_nadir, y_secure, metadata) of shape (N, 14) across scenarios. | pure / returns value |

### `src/pmu_fsa/features/window_slicer.py` (351 lines)
*Post-disturbance PMU observation window slicing and anti-leakage guardrails.* **Internal connections:** `pmu_fsa.simulation.pmu_recorder`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _load_scenario_data` (L159) | `(scenario_data: Union[Dict[str, Any], str, Path, ...) -> Dict[str, Any]` | Normalize scenario input from a dict, .npz path, or open NpzFile. | reads files |
| `def extract_causal_window` (L185) | `(scenario_data: Union[Dict[str, Any], str, Path, ..., t_obs: float, t_0: Optional[flo...` | Slice scenario PMU channels strictly to the causal window [t_0, t_0 + t_obs]. | pure / returns value |
| `def slice_scenario_batch` (L333) | `(scenarios: List[Union[Dict[str, Any], str, P..., t_obs: float, strict_nadir: bool = ...` | Slice a list of scenarios to a uniform observation window duration t_obs. | pure / returns value |
| **`class CausalWindow(dict)`** (L34) | — | Dict-compatible container for a sliced [t_0, t_0 + t_obs] PMU observation window. | stateful class (19 methods) |
| &nbsp;&nbsp;`CausalWindow.__init__` (L37) | `(self, timestamps: np.ndarray, bus_frequencies: np.ndarray, bus_rocof: np.ndarray, vo...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.timestamps` (L84) | `(self) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.bus_frequencies` (L88) | `(self) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.bus_rocof` (L92) | `(self) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.voltage_magnitudes` (L96) | `(self) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.voltage_angles` (L100) | `(self) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.pmu_sys_frequency` (L104) | `(self) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.coi_frequency` (L108) | `(self) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.metadata` (L112) | `(self) -> Dict[str, Any]` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.n_samples` (L116) | `(self) -> int` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.n_buses` (L120) | `(self) -> int` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.duration` (L125) | `(self) -> float` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.fps` (L130) | `(self) -> float` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.t_0` (L134) | `(self) -> float` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.t_obs` (L138) | `(self) -> float` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.is_prior_to_nadir` (L142) | `(self) -> bool` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.lead_time_s` (L146) | `(self) -> float` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.to_dict` (L149) | `(self) -> Dict[str, Any]` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CausalWindow.__repr__` (L152) | `(self) -> str` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/models/calibrated_gb.py` (928 lines)
*Calibrated nadir regression classifiers (GBDT & Ridge) with split conformal prediction.* **Internal connections:** `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.conformal`, `pmu_fsa.models.regressors`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _pava_isotonic` (L28) | `(scores: List[float], targets: List[float]) -> Tuple[List[float], List[float]]` | Pool Adjacent Violators Algorithm (PAVA) for monotonic step calibration. | pure / returns value |
| **`class CalibratedGBDTClassifier(BaseEstimator, ClassifierMixin)`** (L75) | — | GBDT nadir regressor with leak-free Platt/PAVA probability calibration and Split Conformal intervals. | stateful class (19 methods) |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.__init__` (L94) | `(self, method: str = 'platt', threshold: float = 49.5, n_estimators: int = 100, learn...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`CalibratedGBDTClassifier._make_gbr` (L164) | `(self, loss: str = 'squared_error', alpha: float = 0.5, n_est: Optional[int] = None) ...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier._make_base_regressor` (L177) | `(self) -> Any` | Instantiate a fresh base continuous nadir regressor. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier._supports_cqr` (L181) | `(self) -> bool` | Whether this model family fits auxiliary quantile GBDT CQR intervals. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier._compute_oof_predictions` (L185) | `(self, X_pool: np.ndarray, y_reg_pool: np.ndarray, y_sec_pool: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier._fit_conformal_predictors` (L210) | `(self, X_train_split: np.ndarray, y_train_split: np.ndarray, X_cal_split: Optional[np...` | Fit unweighted, locally-weighted, and (for GBDT) CQR split conformal predictors. | mutates `self` |
| &nbsp;&nbsp;`CalibratedGBDTClassifier._calibrate_single` (L333) | `(self, score: float) -> float` | Map a scalar nadir prediction to calibrated P(secure). | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.fit` (L373) | `(self, X: Any, y_nadir: Any, y_secure: Optional[Any] = None, X_cal: Optional[Any] = N...` | Fit the base regressor, finite-sample split conformal predictors, and probability calibrator. | mutates `self` |
| &nbsp;&nbsp;`CalibratedGBDTClassifier._prepare_eval_X` (L657) | `(self, X: Any) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.predict_nadir` (L670) | `(self, X: Any) -> np.ndarray` | Return continuous nadir predictions in Hz. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.calibrate_scores` (L679) | `(self, raw_scores: np.ndarray) -> np.ndarray` | Map 1D raw nadir predictions to [P(insecure), P(secure)] probabilities. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.predict_proba` (L691) | `(self, X: Any) -> np.ndarray` | Predict [P(insecure), P(secure)] class probabilities. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.predict` (L699) | `(self, X: Any, threshold: float = 0.5, proba_thresh: Optional[float] = None) -> np.nd...` | Predict binary security labels (1 = secure, 0 = insecure). | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.predict_nadir_intervals` (L713) | `(self, X: Any, confidence_level: float = 0.95, alpha: Optional[float] = None, method:...` | Return ``(y_hat_hz, y_low_hz, y_high_hz)`` genuine Split Conformal prediction intervals. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.predict_with_intervals` (L757) | `(self, X: Any, confidence_level: float = 0.95, alpha: Optional[float] = None, method:...` | Return ``(p_secure, low_bounds, high_bounds)`` monotonically mapped from Split Conformal nadir intervals. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.predict_confidence` (L781) | `(self, X: Any, confidence_level: float = 0.95, alpha: Optional[float] = None, method:...` | Return ``(p_secure, confidence_score, interval_width)``. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.evaluate` (L796) | `(self, X: Any, y: Any, proba_thresh: float = 0.5, threshold: Optional[float] = None) ...` | Evaluate classification and calibration metrics on (X, y). | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.evaluate_threshold_sweep` (L823) | `(self, X: Any, y: Any, thresholds: Optional[List[float]] = None) -> List[Dict[str, Any]]` | Evaluate confusion counts and FNR_insecure across probability thresholds. | pure / returns value |
| &nbsp;&nbsp;`CalibratedGBDTClassifier.compute_calibration_metrics` (L837) | `(self, y_true: Any, y_prob: Any, n_bins: int = 10) -> Dict[str, Any]` | Internal helper (no docstring). | pure / returns value |
| **`class CalibratedRidgeClassifier(CalibratedGBDTClassifier)`** (L842) | — | Ridge nadir regressor with leak-free Platt/PAVA calibration and Split Conformal intervals. | stateful class (3 methods) |
| &nbsp;&nbsp;`CalibratedRidgeClassifier.__init__` (L852) | `(self, method: str = 'platt', threshold: float = 49.5, alpha: float = 0.01, scale_fea...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`CalibratedRidgeClassifier._make_base_regressor` (L916) | `(self) -> LinearNadirRegressor` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`CalibratedRidgeClassifier._supports_cqr` (L923) | `(self) -> bool` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/models/calibration_metrics.py` (185 lines)
*Probability calibration metrics and reliability diagram binning.* **Internal connections:** Standard library / scientific stack only.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _prepare_prob_array` (L9) | `(y: Any, name: str = 'y_prob') -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| `def _prepare_true_array` (L24) | `(y: Any, name: str = 'y_true', threshold: float = 49.5) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| `def brier_score` (L39) | `(y_true: Any, y_prob: Any, threshold: float = 49.5) -> float` | Compute mean squared probability error (Brier score). | pure / returns value |
| `def expected_calibration_error` (L49) | `(y_true: Any, y_prob: Any, n_bins: int = 10, threshold: float = 49.5) -> float` | Compute Expected Calibration Error (ECE) across equal-width bins. | pure / returns value |
| `def maximum_calibration_error` (L84) | `(y_true: Any, y_prob: Any, n_bins: int = 10, threshold: float = 49.5) -> float` | Compute Maximum Calibration Error (MCE) across non-empty bins. | pure / returns value |
| `def reliability_diagram` (L119) | `(y_true: Any, y_prob: Any, n_bins: int = 10, threshold: float = 49.5) -> Dict[str, Any]` | Bin predicted probabilities and empirical accuracies for reliability plots. | pure / returns value |
| `def compute_calibration_metrics` (L164) | `(y_true: Any, y_prob: Any, n_bins: int = 10, threshold: float = 49.5) -> Dict[str, Any]` | Compute Brier score, ECE, MCE, and reliability diagram bins (standardized n_bins=10). | pure / returns value |

### `src/pmu_fsa/models/classifiers.py` (761 lines)
*Binary classifiers for post-disturbance frequency security assessment (50.0 Hz standard).* **Internal connections:** `pmu_fsa.models.regressors`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def compute_binary_security_metrics` (L32) | `(y_true: np.ndarray, y_pred: np.ndarray, p_secure: Optional[np.ndarray] = None) -> Di...` | Compute confusion counts, F1, PR-AUC, ROC-AUC, missed-insecure rate, and false-alarm rate. | pure / returns value |
| `def evaluate_probability_threshold_sweep` (L108) | `(y_true: np.ndarray, p_secure: np.ndarray, thresholds: Optional[List[float]] = None) ...` | Evaluate classification & safety metrics across decision probability thresholds. | pure / returns value |
| `def get_security_classifier` (L708) | `(name: str = 'binary', **kwargs: Any) -> BaseSecurityClassifier` | Instantiate a security classifier by name. | pure / returns value |
| **`class BaseSecurityClassifier(BaseEstimator, ClassifierMixin)`** (L143) | — | Base estimator for binary frequency security classifiers. | stateful class (9 methods) |
| &nbsp;&nbsp;`BaseSecurityClassifier.__init__` (L146) | `(self, threshold: float = 49.5, scale_features: bool = False, class_weight: Optional[...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`BaseSecurityClassifier._prepare_X` (L163) | `(self, X: Any, is_fit: bool = False) -> np.ndarray` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`BaseSecurityClassifier._prepare_y` (L210) | `(self, y: Any) -> np.ndarray` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`BaseSecurityClassifier.fit` (L231) | `(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> BaseSecurityCla...` | Fit classifier on training data. | mutates `self` |
| &nbsp;&nbsp;`BaseSecurityClassifier._fit_underlying_model` (L256) | `(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> None` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`BaseSecurityClassifier.predict_proba` (L264) | `(self, X: Any) -> np.ndarray` | Predict [P(insecure), P(secure)] class probabilities. | pure / returns value |
| &nbsp;&nbsp;`BaseSecurityClassifier.predict` (L294) | `(self, X: Any, proba_thresh: float = 0.5, threshold: Optional[float] = None) -> np.nd...` | Predict binary security labels (1 = secure, 0 = insecure). | pure / returns value |
| &nbsp;&nbsp;`BaseSecurityClassifier.evaluate` (L308) | `(self, X: Any, y: Any, proba_thresh: float = 0.5, threshold: Optional[float] = None) ...` | Compute classification metrics including missed-insecurity rate (fnr_insecure). | pure / returns value |
| &nbsp;&nbsp;`BaseSecurityClassifier.evaluate_threshold_sweep` (L323) | `(self, X: Any, y: Any, thresholds: Optional[List[float]] = None) -> List[Dict[str, Any]]` | Evaluate confusion counts and FNR_insecure across probability thresholds. | pure / returns value |
| **`class BinarySecurityClassifier(BaseSecurityClassifier)`** (L336) | — | Classifier mapping continuous nadir predictions through a sigmoid around the threshold. | stateful class (3 methods) |
| &nbsp;&nbsp;`BinarySecurityClassifier.__init__` (L339) | `(self, threshold: float = 49.5, alpha: float = 0.001, proba_scale: float = 8.0, backe...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`BinarySecurityClassifier.fit` (L353) | `(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> BinarySecurityC...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`BinarySecurityClassifier.predict_proba` (L416) | `(self, X: Any) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| **`class LogisticSecurityClassifier(BaseSecurityClassifier)`** (L447) | — | L2-regularized logistic regression security classifier. | stateful class (2 methods) |
| &nbsp;&nbsp;`LogisticSecurityClassifier.__init__` (L450) | `(self, threshold: float = 49.5, C: float = 1.0, class_weight: Optional[Union[str, Dic...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`LogisticSecurityClassifier._fit_underlying_model` (L469) | `(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> None` | Internal helper (no docstring). | mutates `self` |
| **`class DecisionTreeSecurityClassifier(BaseSecurityClassifier)`** (L486) | — | CART decision tree security classifier. | stateful class (2 methods) |
| &nbsp;&nbsp;`DecisionTreeSecurityClassifier.__init__` (L489) | `(self, threshold: float = 49.5, max_depth: Optional[int] = 6, min_samples_split: int ...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`DecisionTreeSecurityClassifier._fit_underlying_model` (L510) | `(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> None` | Internal helper (no docstring). | mutates `self` |
| **`class RandomForestSecurityClassifier(BaseSecurityClassifier)`** (L526) | — | Random forest security classifier. | stateful class (2 methods) |
| &nbsp;&nbsp;`RandomForestSecurityClassifier.__init__` (L529) | `(self, threshold: float = 49.5, n_estimators: int = 100, max_depth: Optional[int] = 1...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`RandomForestSecurityClassifier._fit_underlying_model` (L554) | `(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> None` | Internal helper (no docstring). | mutates `self` |
| **`class GradientBoostingSecurityClassifier(BaseSecurityClassifier)`** (L572) | — | Gradient boosted decision tree security classifier. | stateful class (2 methods) |
| &nbsp;&nbsp;`GradientBoostingSecurityClassifier.__init__` (L575) | `(self, threshold: float = 49.5, n_estimators: int = 100, learning_rate: float = 0.08,...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`GradientBoostingSecurityClassifier._fit_underlying_model` (L602) | `(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> None` | Internal helper (no docstring). | mutates `self` |
| **`class HistGradientBoostingSecurityClassifier(BaseSecurityClassifier)`** (L623) | — | Histogram-based gradient boosting security classifier backed deterministically by scikit-learn. | stateful class (2 methods) |
| &nbsp;&nbsp;`HistGradientBoostingSecurityClassifier.__init__` (L631) | `(self, threshold: float = 49.5, n_estimators: int = 100, learning_rate: float = 0.08,...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`HistGradientBoostingSecurityClassifier._fit_underlying_model` (L659) | `(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> None` | Internal helper (no docstring). | mutates `self` |
| **`class SecurityClassifier`** (L718) | — | Wrapper around registered security classifiers. | stateful class (6 methods) |
| &nbsp;&nbsp;`SecurityClassifier.__init__` (L721) | `(self, model_type: str = 'binary', threshold: float = 49.5, **kwargs: Any) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`SecurityClassifier.fit` (L731) | `(self, X: Any, y: Any, sample_weight: Optional[np.ndarray] = None) -> SecurityClassifier` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`SecurityClassifier.predict` (L735) | `(self, X: Any, proba_thresh: float = 0.5, threshold: Optional[float] = None) -> np.nd...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`SecurityClassifier.predict_proba` (L743) | `(self, X: Any) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`SecurityClassifier.evaluate` (L746) | `(self, X: Any, y: Any, proba_thresh: float = 0.5, threshold: Optional[float] = None) ...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`SecurityClassifier.evaluate_threshold_sweep` (L755) | `(self, X: Any, y: Any, thresholds: Optional[List[float]] = None) -> List[Dict[str, Any]]` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/models/conformal.py` (734 lines)
*Finite-sample distribution-free Split Conformal Prediction for nadir regression.* **Internal connections:** Standard library / scientific stack only.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _as_2d_float` (L33) | `(X: Any) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| `def _as_1d_float` (L40) | `(y: Any) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| `def finite_sample_conformal_level` (L45) | `(n_cal: int, alpha: float = 0.05) -> Tuple[int, float, bool]` | Return ``(k_order_stat, q_level, finite_sample_valid)`` for exact split conformal. | pure / returns value |
| `def finite_sample_conformal_quantile` (L64) | `(scores: np.ndarray, alpha: float = 0.05) -> float` | Exact finite-sample split conformal quantile ``s_(k)``, ``k = ceil((n+1)(1-alpha))``. | pure / returns value |
| `def compute_interval_coverage_metrics` (L77) | `(y_true: np.ndarray, y_low: np.ndarray, y_high: np.ndarray, *, alpha: float = 0.05, t...` | Compute marginal and near-threshold conditional coverage & interval width metrics. | pure / returns value |
| `def _safe_predict` (L132) | `(estimator: Any, X: np.ndarray) -> np.ndarray` | Invoke estimator.predict safely whether fitted on ndarray or DataFrame. | pure / returns value |
| **`class SplitConformalPredictor`** (L137) | — | Unweighted Split Conformal Prediction (Lei et al., 2018, JASA, Theorem 2.2). | stateful class (6 methods) |
| &nbsp;&nbsp;`SplitConformalPredictor.__init__` (L145) | `(self, base_estimator: Optional[Any] = None, alpha: float = 0.05) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`SplitConformalPredictor.fit` (L162) | `(self, X_train: Any, y_train: Any, X_cal: Any, y_cal: Any) -> SplitConformalPredictor` | Fit ``base_estimator`` strictly on ``(X_train, y_train)``, then calibrate on ``(X_cal, y_cal)``. | mutates `self` |
| &nbsp;&nbsp;`SplitConformalPredictor.calibrate` (L179) | `(self, X_cal: Any, y_cal: Any, y_pred_cal: Optional[Any] = None) -> SplitConformalPre...` | Calibrate nonconformity scores strictly on disjoint calibration data. | mutates `self` |
| &nbsp;&nbsp;`SplitConformalPredictor.quantile` (L217) | `(self, alpha: Optional[float] = None) -> float` | Return exact finite-sample conformal half-width ``q_{1-alpha}``. | pure / returns value |
| &nbsp;&nbsp;`SplitConformalPredictor.predict_interval` (L224) | `(self, X: Any, alpha: Optional[float] = None, y_pred: Optional[Any] = None) -> Tuple[...` | Return ``(y_hat, y_low, y_high)`` conformal prediction intervals. | pure / returns value |
| &nbsp;&nbsp;`SplitConformalPredictor.evaluate_coverage` (L244) | `(self, X: Any, y: Any, alpha: Optional[float] = None, threshold_hz: float = 49.5, bou...` | Internal helper (no docstring). | pure / returns value |
| **`class LocallyWeightedSplitConformalPredictor`** (L263) | — | Locally-Weighted (Normalized) Split Conformal Prediction (Lei et al., 2018, Sec. 5.2). | stateful class (10 methods) |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor.__init__` (L279) | `(self, base_estimator: Optional[Any] = None, alpha: float = 0.05, gamma: Optional[flo...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor._raw_distance` (L322) | `(self, Z: np.ndarray, is_train_loo: bool = False) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor.fit_scale` (L331) | `(self, X_train: Any, oof_abs_residuals: Optional[np.ndarray] = None) -> LocallyWeight...` | Fit ``StandardScaler``, distance reference, and ``gamma`` strictly on ``X_train``. | mutates `self` |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor.predict_scale` (L397) | `(self, X: Any) -> np.ndarray` | Evaluate smooth feature-space shift scale ``sigma_hat(x) = 1 + gamma * d_std(x) >= 1``. | pure / returns value |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor._compute_train_oof_abs_residuals` (L410) | `(self, X_tr: np.ndarray, y_tr: np.ndarray, estimator_factory: Callable[[], Any]) -> O...` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor.fit` (L428) | `(self, X_train: Any, y_train: Any, X_cal: Any, y_cal: Any, estimator_factory: Optiona...` | Fit base regressor and local scale strictly on ``train``, then calibrate on ``val``. | mutates `self` |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor.calibrate` (L463) | `(self, X_cal: Any, y_cal: Any, y_pred_cal: Optional[Any] = None) -> LocallyWeightedSp...` | Compute normalized nonconformity scores ``\|y - y_hat\| / sigma_hat(x)`` on ``X_cal``. | mutates `self` |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor.quantile` (L505) | `(self, alpha: Optional[float] = None) -> float` | Return exact finite-sample normalized conformal quantile ``q_{norm, 1-alpha}``. | pure / returns value |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor.predict_interval` (L512) | `(self, X: Any, alpha: Optional[float] = None, y_pred: Optional[Any] = None) -> Tuple[...` | Return ``(y_hat, y_low, y_high)`` with locally-weighted half-widths ``q_norm * sigma_hat(x)``. | pure / returns value |
| &nbsp;&nbsp;`LocallyWeightedSplitConformalPredictor.evaluate_coverage` (L533) | `(self, X: Any, y: Any, alpha: Optional[float] = None, threshold_hz: float = 49.5, bou...` | Internal helper (no docstring). | pure / returns value |
| **`class ConformalizedQuantileRegressor`** (L555) | — | Conformalized Quantile Regression (Romano, Patterson & Candes, 2019, NeurIPS). | stateful class (8 methods) |
| &nbsp;&nbsp;`ConformalizedQuantileRegressor.__init__` (L568) | `(self, alpha: float = 0.05, max_iter: int = 200, learning_rate: float = 0.08, max_dep...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`ConformalizedQuantileRegressor._make_quantile_estimator` (L599) | `(self, quantile: float, n_train: int) -> Any` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`ConformalizedQuantileRegressor._raw_quantiles` (L624) | `(self, X_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`ConformalizedQuantileRegressor.fit` (L631) | `(self, X_train: Any, y_train: Any, X_cal: Any, y_cal: Any) -> ConformalizedQuantileRe...` | Fit lower/upper quantile GBDT regressors on ``train`` and calibrate CQR on ``val``. | mutates `self` |
| &nbsp;&nbsp;`ConformalizedQuantileRegressor.calibrate` (L654) | `(self, X_cal: Any, y_cal: Any) -> ConformalizedQuantileRegressor` | Compute signed CQR conformity scores ``E_i = max(q_lo(x_i) - y_i, y_i - q_hi(x_i))``. | mutates `self` |
| &nbsp;&nbsp;`ConformalizedQuantileRegressor.quantile` (L675) | `(self, alpha: Optional[float] = None) -> float` | Return exact finite-sample CQR conformal shift ``Q_{1-alpha}``. | pure / returns value |
| &nbsp;&nbsp;`ConformalizedQuantileRegressor.predict_interval` (L682) | `(self, X: Any, alpha: Optional[float] = None, y_pred: Optional[Any] = None) -> Tuple[...` | Return ``(y_hat, y_low, y_high)`` CQR intervals ``[q_lo(x) - Q, q_hi(x) + Q]``. | pure / returns value |
| &nbsp;&nbsp;`ConformalizedQuantileRegressor.evaluate_coverage` (L706) | `(self, X: Any, y: Any, alpha: Optional[float] = None, threshold_hz: float = 49.5, bou...` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/models/regressors.py` (830 lines)
*Continuous frequency nadir regression models (50.0 Hz system standard).* **Internal connections:** `pmu_fsa.simulation.ieee39_data`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def get_nadir_regressor` (L795) | `(name: str = 'gradient_boosting', **kwargs: Any) -> BaseNadirRegressor` | Instantiate a nadir regressor by name. | pure / returns value |
| **`class BaseNadirRegressor(BaseEstimator, RegressorMixin)`** (L46) | — | Base estimator for frequency nadir regressors. | stateful class (9 methods) |
| &nbsp;&nbsp;`BaseNadirRegressor.__init__` (L49) | `(self, clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5), scale_features: boo...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`BaseNadirRegressor._prepare_X` (L62) | `(self, X: Any, is_fit: bool = False) -> np.ndarray` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`BaseNadirRegressor._prepare_y` (L109) | `(self, y: Any) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`BaseNadirRegressor.fit` (L122) | `(self, X: Any, y: Any) -> BaseNadirRegressor` | Fit regressor on training data. | mutates `self` |
| &nbsp;&nbsp;`BaseNadirRegressor._fit_underlying_model` (L141) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`BaseNadirRegressor._predict_raw` (L144) | `(self, X_proc: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`BaseNadirRegressor.predict` (L147) | `(self, X: Any) -> np.ndarray` | Predict frequency nadir in Hz, clipped to physical bounds if configured. | pure / returns value |
| &nbsp;&nbsp;`BaseNadirRegressor.feature_importances_` (L169) | `(self) -> Optional[np.ndarray]` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`BaseNadirRegressor.evaluate` (L180) | `(self, X: Any, y: Any) -> Dict[str, float]` | Compute MAE, RMSE, R2, bias, median_ae, and p95_ae on (X, y). | pure / returns value |
| **`class MeanNadirRegressor(BaseNadirRegressor)`** (L214) | — | Constant training-mean nadir baseline. | stateful class (3 methods) |
| &nbsp;&nbsp;`MeanNadirRegressor.__init__` (L217) | `(self, clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5)) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`MeanNadirRegressor._fit_underlying_model` (L225) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`MeanNadirRegressor._predict_raw` (L229) | `(self, X_proc: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| **`class PhysicsSFRNadirRegressor(BaseNadirRegressor)`** (L233) | — | Zero-fit closed-form aggregated System Frequency Response (SFR) physics baseline. | stateful class (8 methods) |
| &nbsp;&nbsp;`PhysicsSFRNadirRegressor.__init__` (L260) | `(self, H_nom: Optional[float] = None, D_nom: Optional[float] = None, inv_R_nom: Optio...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`PhysicsSFRNadirRegressor._solve_unit_rocof_nadir` (L318) | `(self) -> Tuple[float, float]` | Compute exact closed-form (t_nadir_s, df(t_nadir)/r_0) for the linear SFR ODE. | pure / returns value |
| &nbsp;&nbsp;`PhysicsSFRNadirRegressor.estimate_power_imbalance_pu` (L359) | `(self, rocof_hz_s: Any) -> np.ndarray` | Estimate active power deficit dP_L_est (pu on 100 MVA base) from initial ROCOF. | pure / returns value |
| &nbsp;&nbsp;`PhysicsSFRNadirRegressor.solve_sfr_nadir` (L364) | `(self, rocof_hz_s: Any) -> Tuple[np.ndarray, np.ndarray]` | Return unclipped closed-form (f_nadir_hz, t_nadir_s) for initial ROCOF array. | pure / returns value |
| &nbsp;&nbsp;`PhysicsSFRNadirRegressor._resolve_rocof_index` (L374) | `(self, n_cols: int, columns: Optional[List[str]] = None) -> int` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`PhysicsSFRNadirRegressor._fit_underlying_model` (L381) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`PhysicsSFRNadirRegressor.predict` (L386) | `(self, X: Any) -> np.ndarray` | Predict frequency nadir in Hz directly from causal initial ROCOF (zero training fit). | pure / returns value |
| &nbsp;&nbsp;`PhysicsSFRNadirRegressor._predict_raw` (L401) | `(self, X_proc: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| **`class AnalyticalSwingNadirRegressor(BaseNadirRegressor)`** (L407) | — | Fitted polynomial swing surrogate on [rocof_init, freq_drop_end, freq_curvature_mean]. | stateful class (5 methods) |
| &nbsp;&nbsp;`AnalyticalSwingNadirRegressor.__init__` (L416) | `(self, alpha: float = 0.01, clip_bounds: Optional[Tuple[float, float]] = (45.0, 50.5)...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`AnalyticalSwingNadirRegressor._select_indices` (L428) | `(self, n_cols: int) -> Tuple[int, ...]` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`AnalyticalSwingNadirRegressor._build_swing_basis` (L437) | `(self, X: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`AnalyticalSwingNadirRegressor._fit_underlying_model` (L451) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`AnalyticalSwingNadirRegressor._predict_raw` (L464) | `(self, X_proc: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| **`class LinearNadirRegressor(BaseNadirRegressor)`** (L473) | — | Ridge regression baseline with feature scaling for nadir prediction. | stateful class (4 methods) |
| &nbsp;&nbsp;`LinearNadirRegressor.__init__` (L476) | `(self, alpha: float = 0.001, fit_intercept: bool = True, clip_bounds: Optional[Tuple[...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`LinearNadirRegressor._fit_underlying_model` (L488) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`LinearNadirRegressor.weights` (L497) | `(self) -> Optional[np.ndarray]` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`LinearNadirRegressor.intercept` (L501) | `(self) -> Optional[float]` | Internal helper (no docstring). | pure / returns value |
| **`class DecisionTreeNadirRegressor(BaseNadirRegressor)`** (L505) | — | CART decision tree regressor for nadir prediction. | stateful class (2 methods) |
| &nbsp;&nbsp;`DecisionTreeNadirRegressor.__init__` (L508) | `(self, max_depth: Optional[int] = 6, min_samples_split: int = 2, min_samples_leaf: in...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`DecisionTreeNadirRegressor._fit_underlying_model` (L524) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| **`class RandomForestNadirRegressor(BaseNadirRegressor)`** (L534) | — | Random forest regressor for nadir prediction. | stateful class (2 methods) |
| &nbsp;&nbsp;`RandomForestNadirRegressor.__init__` (L537) | `(self, n_estimators: int = 100, max_depth: Optional[int] = 10, min_samples_split: int...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`RandomForestNadirRegressor._fit_underlying_model` (L557) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| **`class GradientBoostingNadirRegressor(BaseNadirRegressor)`** (L569) | — | Gradient boosted decision tree regressor for nadir prediction. | stateful class (2 methods) |
| &nbsp;&nbsp;`GradientBoostingNadirRegressor.__init__` (L572) | `(self, n_estimators: int = 100, learning_rate: float = 0.08, max_depth: int = 4, min_...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`GradientBoostingNadirRegressor._fit_underlying_model` (L594) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| **`class HistGradientBoostingNadirRegressor(BaseNadirRegressor)`** (L607) | — | Histogram-based gradient boosting regressor backed deterministically by scikit-learn. | stateful class (3 methods) |
| &nbsp;&nbsp;`HistGradientBoostingNadirRegressor.__init__` (L615) | `(self, n_estimators: int = 100, learning_rate: float = 0.08, num_leaves: int = 15, ma...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`HistGradientBoostingNadirRegressor._fit_underlying_model` (L641) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`HistGradientBoostingNadirRegressor._predict_raw` (L661) | `(self, X_proc: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| **`class MLPNadirRegressor(BaseNadirRegressor)`** (L671) | — | Multi-layer perceptron regressor with fold-internal feature and target scaling. | stateful class (3 methods) |
| &nbsp;&nbsp;`MLPNadirRegressor.__init__` (L674) | `(self, hidden_layer_sizes: Tuple[int, ...] = (64, 32), alpha: float = 0.01, activatio...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`MLPNadirRegressor._fit_underlying_model` (L695) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`MLPNadirRegressor._predict_raw` (L715) | `(self, X_proc: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| **`class SVRNadirRegressor(BaseNadirRegressor)`** (L721) | — | Support vector regressor (RBF kernel by default) with fold-internal feature scaling. | stateful class (3 methods) |
| &nbsp;&nbsp;`SVRNadirRegressor.__init__` (L724) | `(self, kernel: str = 'rbf', C: float = 10.0, epsilon: float = 0.005, gamma: Union[str...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`SVRNadirRegressor._fit_underlying_model` (L741) | `(self, X: np.ndarray, y: np.ndarray) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`SVRNadirRegressor._predict_raw` (L755) | `(self, X_proc: np.ndarray) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| **`class NadirRegressor`** (L805) | — | Wrapper around registered nadir regression models. | stateful class (4 methods) |
| &nbsp;&nbsp;`NadirRegressor.__init__` (L808) | `(self, model_type: str = 'gradient_boosting', clip_bounds: Optional[Tuple[float, floa...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`NadirRegressor.fit` (L822) | `(self, X: Any, y: Any) -> NadirRegressor` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`NadirRegressor.predict` (L826) | `(self, X: Any) -> np.ndarray` | Internal helper (no docstring). | pure / returns value |
| &nbsp;&nbsp;`NadirRegressor.evaluate` (L829) | `(self, X: Any, y: Any) -> Dict[str, float]` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/pipeline/run_experiments.py` (608 lines)
*End-to-end leak-free runner for 50 Hz simulation, feature extraction, training, and benchmarks.* **Internal connections:** `pmu_fsa.evaluation.latency`, `pmu_fsa.evaluation.noise_stress`, `pmu_fsa.evaluation.ood_generalization`, `pmu_fsa.evaluation.sensitivity`, `pmu_fsa.features.extractor`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.regressors`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.pmu_recorder`, `pmu_fsa.simulation.scenario_generator`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _parse_simple_yaml` (L67) | `(path: Path) -> Dict[str, Any]` | Minimal dependency-free YAML parser for flat key-value and inline list configs. | writes files |
| `def parse_args` (L541) | `(args = None)` | Internal helper (no docstring). | pure / returns value |
| `def run_experiments` (L566) | `(config: Optional[ExperimentConfig] = None) -> Dict[str, Any]` | Internal helper (no docstring). | pure / returns value |
| `def main` (L571) | `(args = None) -> int` | Internal helper (no docstring). | pure / returns value |
| **`class ExperimentConfig`** (L103) | — | Configuration for a reproducible 50.0 Hz PMU-FSA experiment run. | stateful class (2 methods) |
| &nbsp;&nbsp;`ExperimentConfig.__post_init__` (L145) | `(self) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`ExperimentConfig.from_file` (L149) | `(cls, path: Union[str, Path]) -> ExperimentConfig` | Load configuration from a YAML or JSON file. | writes files, reads files |
| **`class ExperimentPipeline`** (L194) | — | Executes simulation, 14-feature extraction, disjoint training, and honest benchmarks. | stateful class (7 methods) |
| &nbsp;&nbsp;`ExperimentPipeline.__init__` (L197) | `(self, config: Optional[ExperimentConfig] = None) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`ExperimentPipeline._isolate_temp_workspace_paths` (L208) | `(self) -> None` | Prevent callers using a temporary raw_data_dir from clobbering live workspace directories. | pure / returns value |
| &nbsp;&nbsp;`ExperimentPipeline.run_simulate` (L233) | `(self) -> List[Dict[str, Any]]` | Generate scenarios across the 50 Hz IEEE 39-bus grid or load existing raw .npz files. | modifies filesystem, mutates `self` |
| &nbsp;&nbsp;`ExperimentPipeline.run_extract_features` (L281) | `(self) -> Dict[float, Any]` | Extract canonical 14 causal PMU features across configured observation windows. | writes files, modifies filesystem, mutates `self` |
| &nbsp;&nbsp;`ExperimentPipeline.run_train_models` (L333) | `(self) -> Dict[str, Any]` | Train regressors and calibrated GBDT classifiers strictly on disjoint splits. | writes files, modifies filesystem |
| &nbsp;&nbsp;`ExperimentPipeline.run_evaluate_all` (L449) | `(self) -> Dict[str, Any]` | Run leak-free evaluation benchmarks and export tables and report. | writes files, spawns subprocess, modifies filesystem, mutates `self` |
| &nbsp;&nbsp;`ExperimentPipeline.execute_full_pipeline` (L525) | `(self) -> Dict[str, Any]` | Run all enabled pipeline stages in order. | pure / returns value |

### `src/pmu_fsa/provenance.py` (81 lines)
*Content-based provenance for generated artifacts.* **Internal connections:** Standard library / scientific stack only.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def result_source_files` (L39) | `(root: Union[str, Path]) -> List[Path]` | Internal helper (no docstring). | pure / returns value |
| `def source_tree_sha256` (L49) | `(root: Union[str, Path]) -> str` | SHA-256 over (relative POSIX path, LF-normalised content) of every result-source file. | reads files |
| `def git_state` (L61) | `(root: Union[str, Path]) -> Dict[str, object]` | HEAD commit and whether result-source files differ from it. | spawns subprocess |

### `src/pmu_fsa/quantize.py` (34 lines)
*Rounding that makes generated numbers identical across operating systems.* **Internal connections:** Standard library / scientific stack only.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def quantize_feature` (L22) | `(x: float) -> float` | Internal helper (no docstring). | pure / returns value |
| `def quantize_target` (L32) | `(x: float, decimals: int) -> float` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/simulation/dataset_validator.py` (1103 lines)
*Dataset quality validation, causality audit, and SHA-256 manifest generation.* **Internal connections:** `pmu_fsa.provenance`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.scenario_generator`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _to_portable_path` (L26) | `(p: Optional[Union[str, Path]]) -> Optional[str]` | Convert paths inside REPO_ROOT to portable POSIX repo-relative strings. | pure / returns value |
| `def _get_git_commit` (L38) | `() -> str` | Internal helper (no docstring). | spawns subprocess |
| `def compute_file_sha256` (L86) | `(filepath: Union[str, Path]) -> str` | Compute hex SHA-256 digest of a file on disk. | writes files |
| `def _to_json_safe` (L98) | `(obj: Any) -> Any` | Recursively convert NumPy scalars/arrays and Paths to native JSON-serializable types. | pure / returns value |
| `def _expected_window_samples` (L118) | `(t_obs: float, fps: float) -> int` | Internal helper (no docstring). | pure / returns value |
| `def validate_dataset` (L125) | `(raw_pmu_dir: Union[str, Path], processed_dir: Optional[Union[str, Path]] = None, win...` | Run all 15 dataset quality, leakage, unit, causality, and physics-limit checks. | reads files |
| `def write_dataset_quality_report` (L936) | `(report: Dict[str, Any], md_path: Union[str, Path], manifest_path: Union[str, Path]) ...` | Export JSON manifest (with SHA-256 digests) and Markdown dataset quality report. | writes files, modifies filesystem |

### `src/pmu_fsa/simulation/dynamic_engine.py` (1325 lines)
*AC power-flow-initialized Kron-reduced dynamic simulator for the IEEE 39-bus system.* **Internal connections:** `pmu_fsa.quantize`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.renewables`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def build_ybus` (L37) | `(branches: List[Dict[str, Any]], n_buses: int = N_BUSES) -> np.ndarray` | Build the nodal admittance matrix Y_bus (1-based branch bus IDs -> 0-based indices). | pure / returns value |
| `def solve_power_flow` (L65) | `(load_scaling: float = 1.0, gen_data: Optional[List[Dict[str, Any]]] = None, branches...` | Solve Newton-Raphson AC power flow on the 39-bus Y_bus. | pure / returns value |
| `def _kron_reduce_from_admittances` (L204) | `(Y_NN_no_gen: np.ndarray, gen_bus_indices: List[int], y_g: np.ndarray) -> Tuple[np.nd...` | Compute Schur-complement Kron matrices (Y_red, K) for generator admittances y_g. | pure / returns value |
| `def compute_kron_reduction` (L229) | `(load_scaling: float = 1.0, gen_data: Optional[List[Dict[str, Any]]] = None, branches...` | Compute AC-power-flow-initialized Kron-reduced Y_red (and K, E_mag0, delta0, Pm0). | pure / returns value |
| **`class DynamicSimulator`** (L291) | — | 10-machine Kron-reduced dynamic simulator with AC power flow initialization. | stateful class (10 methods) |
| &nbsp;&nbsp;`DynamicSimulator.__init__` (L301) | `(self, load_scaling: float = 1.0, renewable_config: Optional[RenewablePenetrationConf...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`DynamicSimulator._build_post_disturbance_kron` (L457) | `(self, trip_gen_idx: int, rem: float) -> Tuple[np.ndarray, np.ndarray]` | Precompute post-contingency (Y_red_post, K_post) with t0+ voltage-compensated active load. | pure / returns value |
| &nbsp;&nbsp;`DynamicSimulator.compute_electrical_power` (L507) | `(self, delta: np.ndarray, E_mag: np.ndarray, Y_red: Optional[np.ndarray] = None, disc...` | Return electrical air-gap power Pe = Re(E' * conj(Y_red * E')) for each machine. | pure / returns value |
| &nbsp;&nbsp;`DynamicSimulator._compute_current_inv_r` (L526) | `(self) -> np.ndarray` | Compute current system-base droop gain 1/R_sys_pu honoring any runtime self.R edits. | pure / returns value |
| &nbsp;&nbsp;`DynamicSimulator._rhs_segment` (L534) | `(self, state: np.ndarray, Y_red_seg: np.ndarray, H_seg: np.ndarray, D_seg: np.ndarray...` | Evaluate ODE right-hand side for a fixed topology segment. | pure / returns value |
| &nbsp;&nbsp;`DynamicSimulator.rhs` (L602) | `(self, t: float, state: np.ndarray, t_disturb: float, p_loss_mw: float, trip_gen_idx:...` | Evaluate ODE derivatives for state [delta (m), domega (m), Pm (m)]. | pure / returns value |
| &nbsp;&nbsp;`DynamicSimulator.reconstruct_bus_states` (L705) | `(self, delta_traj: np.ndarray, domega_traj: np.ndarray, dt: float = 1.0 / 50.0, K_pre...` | Reconstruct 39-bus voltage magnitudes, angles (deg), frequencies (Hz), and ROCOF (Hz/s). | pure / returns value |
| &nbsp;&nbsp;`DynamicSimulator.compute_coi_metrics` (L758) | `(self, domega_traj: np.ndarray, bus_freq: np.ndarray, dt: float = 1.0 / 50.0, H_post:...` | Compute system COI frequency (Hz), COI ROCOF (Hz/s), and per-area COI frequencies. | pure / returns value |
| &nbsp;&nbsp;`DynamicSimulator._refine_dense_coi_nadir` (L836) | `(self, sol_dense: Any, H_post: np.ndarray, sampled_nadir: float, sampled_t_nadir: flo...` | Refine post-disturbance COI nadir on continuous RK dense output around sampled_t_nadir. | pure / returns value |
| &nbsp;&nbsp;`DynamicSimulator.simulate` (L901) | `(self, t_span: Tuple[float, float] = (0.0, 10.0), t_disturb: float = 1.0, tripped_bus...` | Integrate pre- and post-contingency segments exactly across t_disturb. | mutates `self` |

### `src/pmu_fsa/simulation/ieee39_data.py` (267 lines)
*IEEE 39-bus (New England 10-machine) 50 Hz benchmark data.* **Internal connections:** Standard library / scientific stack only.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def compute_system_droop_pu` (L42) | `(r_machine_pu: float, s_mva: float, base_mva: float = BASE_MVA) -> float` | Convert machine-base droop R into system-base droop R_sys_pu = R * (S_base / S_mva). | pure / returns value |
| `def get_ieee39_bus_data` (L212) | `() -> List[Dict[str, Any]]` | Return bus data records for all 39 buses. | pure / returns value |
| `def get_ieee39_branch_data` (L249) | `() -> List[Dict[str, Any]]` | Return all 46 branches (lines and transformers). | pure / returns value |
| `def get_ieee39_gen_data` (L254) | `(macro_intertie: bool = False) -> List[Dict[str, Any]]` | Return dynamic parameter dicts for the 10 generators. | pure / returns value |
| `def get_total_system_inertia` (L265) | `(macro_intertie: bool = False) -> float` | Return total synchronous inertia H_tot = sum(H_i) on 100 MVA base. | pure / returns value |

### `src/pmu_fsa/simulation/pmu_recorder.py` (502 lines)
*Simplified IEEE C37.118 synchrophasor resampling, causal ROCOF, noise injection, and framing.* **Internal connections:** `pmu_fsa.simulation.ieee39_data`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def compute_crc_ccitt` (L16) | `(data: bytes) -> int` | Compute CRC-CCITT checksum (poly 0x1021, init 0xFFFF) over input bytes. | pure / returns value |
| `def _wrap_deg_180` (L73) | `(angles_deg: np.ndarray) -> np.ndarray` | Wrap angles in degrees to [-180.0, 180.0). | pure / returns value |
| `def compute_causal_rocof` (L78) | `(frequencies: np.ndarray, fps: float = 50.0, window_length: int = 5) -> np.ndarray` | Estimate ROCOF causally via closed-form OLS linear slope over past/present samples only. | pure / returns value |
| `def compute_fir_rocof` (L144) | `(frequencies: np.ndarray, fps: float = 50.0, window_length: int = 5) -> np.ndarray` | Causal FIR OLS differentiator alias (zero future lookahead). | pure / returns value |
| `def _safe_nanmean_axis1` (L153) | `(sub: np.ndarray) -> np.ndarray` | Warning-free row-wise mean ignoring NaNs (returns NaN on all-NaN rows). | pure / returns value |
| `def estimate_pmu_system_frequency` (L163) | `(bus_frequencies: np.ndarray, observed_bus_indices: Optional[np.ndarray] = None, area...` | Reconstruct wide-area system frequency strictly from measured PMU bus frequencies. | pure / returns value |
| `def apply_pmu_measurement_noise` (L217) | `(bus_frequencies: np.ndarray, bus_rocof: np.ndarray, voltage_magnitudes: np.ndarray, ...` | Add zero-mean Gaussian noise to PMU bus frequency, ROCOF, voltage magnitude, and angle arrays. | pure / returns value |
| `def compute_tve` (L255) | `(v_mag_true: np.ndarray, v_ang_deg_true: np.ndarray, v_mag_meas: np.ndarray, v_ang_de...` | Compute IEEE C37.118.1 Total Vector Error \|V_meas - V_true\| / \|V_true\| as a fraction. | pure / returns value |
| **`class PMUNoiseConfig`** (L30) | — | Gaussian noise standard deviations for synthetic PMU measurement channels. | stateful class (2 methods) |
| &nbsp;&nbsp;`PMUNoiseConfig.__post_init__` (L46) | `(self) -> None` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`PMUNoiseConfig.to_dict` (L63) | `(self) -> Dict[str, Any]` | Internal helper (no docstring). | pure / returns value |
| **`class PMURecorder`** (L273) | — | Resamples dynamic trajectories into synchrophasor streams and simplified C37.118.2 data frames. | stateful class (4 methods) |
| &nbsp;&nbsp;`PMURecorder.__init__` (L276) | `(self, fps: int = 50, noise_config: Optional[PMUNoiseConfig] = None, base_epoch_secon...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`PMURecorder.record_trajectory` (L294) | `(self, raw_trajectory: Dict[str, Any], inject_noise: bool = False, seed_offset: int =...` | Resample bus channels onto uniform fps timestamps, optionally add noise and PMU bus masking. | pure / returns value |
| &nbsp;&nbsp;`PMURecorder.serialize_frame` (L389) | `(self, frame_idx: int, pmu_stream: Dict[str, Any], id_code: Optional[int] = None) -> ...` | Pack one timestamp into a simplified single-station IEEE C37.118.2-inspired emulation frame. | pure / returns value |
| &nbsp;&nbsp;`PMURecorder.parse_frame` (L453) | `(frame_bytes: bytes, f_nominal: float = 50.0) -> Dict[str, Any]` | Unpack and CRC-verify a simplified single-station IEEE C37.118.2-style binary data frame. | pure / returns value |

### `src/pmu_fsa/simulation/renewables.py` (187 lines)
*Co-located effective-response derating model for converter-interfaced renewables (Approach B).* **Internal connections:** `pmu_fsa.simulation.ieee39_data`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _compute_displacement_factors` (L47) | `(gen_data: List[Dict[str, Any]], config: Optional[RenewablePenetrationConfig], load_s...` | Compute alpha and realized renewable share for the requested operating point. | pure / returns value |
| `def compute_effective_inertias` (L86) | `(gen_data: List[Dict[str, Any]], config: Optional[RenewablePenetrationConfig] = None,...` | Compute effective inertia H_eff = (1 - alpha)*H + alpha*H_vir per generator bus. | pure / returns value |
| `def apply_renewable_displacement` (L115) | `(gen_data: List[Dict[str, Any]], config: Optional[RenewablePenetrationConfig] = None,...` | Return a copy of gen_data with inertia and optional fast IBR droop scaled for displacement. | pure / returns value |
| `def summarize_renewable_dispatch` (L155) | `(modified_gens: List[Dict[str, Any]], load_scaling: float = 1.0) -> Dict[str, float]` | Summarize requested vs realized renewable penetration, displaced MW, and total inertia. | pure / returns value |
| **`class RenewablePenetrationConfig`** (L29) | — | Configuration for co-located effective inertia/damping/droop derating (Approach B). | stateful class (1 methods) |
| &nbsp;&nbsp;`RenewablePenetrationConfig.__post_init__` (L38) | `(self) -> None` | Internal helper (no docstring). | pure / returns value |

### `src/pmu_fsa/simulation/scenario_generator.py` (828 lines)
*Contingency scenario generation, stratified partitioning, and raw/PMU NPZ serialization.* **Internal connections:** `pmu_fsa.quantize`, `pmu_fsa.simulation.dynamic_engine`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.pmu_recorder`, `pmu_fsa.simulation.renewables`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def parse_reserve_margin` (L40) | `(value: Union[None, float, int, str]) -> Optional[float]` | Parse reserve margin into a non-negative float or None (unlimited). | pure / returns value |
| `def _init_sim_worker` (L56) | `() -> None` | Prevent BLAS thread oversubscription inside parallel ODE worker processes. | pure / returns value |
| `def _generate_single_scenario_worker` (L65) | `(payload: Tuple[Dict[str, Any], Dict[str, A...) -> Any` | Top-level picklable worker executing one deterministic scenario. | pure / returns value |
| `def get_software_versions` (L74) | `() -> Dict[str, str]` | Collect runtime versions of core scientific libraries for provenance metadata. | pure / returns value |
| `def _estimate_pmu_sys_frequency` (L93) | `(bus_frequencies: np.ndarray) -> np.ndarray` | Compute wide-area PMU system frequency strictly from observed bus frequencies. | pure / returns value |
| `def classify_ood_regime` (L141) | `(renewable_penetration: float, load_scale: float) -> str` | Classify operating point into 'id', 'ood_res', 'ood_load', or 'ood_combined'. | pure / returns value |
| `def assign_scenario_partition` (L157) | `(renewable_penetration: float, load_scale: float, scenario_id: str, train_ratio: floa...` | Assign scenario deterministically to 'train', 'val', 'test', or 'ood_test'. | pure / returns value |
| `def create_scenario_id` (L190) | `(gen_bus: int, loss_mw: float, p_ren: float, load_scale: float, rep_idx: int = 0) -> str` | Format deterministic scenario ID independent of observation window T_obs. | pure / returns value |
| `def _scenario_seed_offset` (L214) | `(scenario_id: str) -> int` | Internal helper (no docstring). | pure / returns value |
| `def _order_by_distinct_buses` (L219) | `(items: List[Tuple[Any, ...]], rng: np.random.Generator) -> List[Tuple[Any, ...]]` | Deterministically shuffle items while round-robin interleaving generator buses. | pure / returns value |
| `def _stratified_subsample_combinations` (L246) | `(combos: List[Tuple[int, float, float, flo..., max_scenarios: int, seed: int) -> List...` | Subsample grid combinations stratified across partitions, OOD regimes, loss fractions, and buses. | pure / returns value |
| `def export_raw_and_pmu_scenario` (L699) | `(raw_traj: Dict[str, Any], pmu_traj: Dict[str, Any], raw_sim_dir: Union[str, Path], r...` | Save internal ODE simulator states and observable PMU measurements to separate .npz directories. | writes files, modifies filesystem |
| `def export_scenario_to_npz` (L769) | `(scenario: Dict[str, Any], filepath: str) -> None` | Save observable PMU scenario trajectory to compressed .npz archive (backward-compatible). | writes files |
| `def load_scenario_from_npz` (L798) | `(filepath: str) -> Dict[str, Any]` | Load PMU scenario trajectory from .npz file without leaking internal simulator states. | reads files |
| **`class ScenarioGenerator`** (L323) | — | Generates post-contingency trajectories across generator outages and operating points. | stateful class (3 methods) |
| &nbsp;&nbsp;`ScenarioGenerator.__init__` (L326) | `(self, fps: int = 50, t_span: Tuple[float, float] = (0.0, 10.0), t_disturb: float = 1...` | Internal helper (no docstring). | mutates `self` |
| &nbsp;&nbsp;`ScenarioGenerator.generate_single_scenario` (L354) | `(self, tripped_bus: int, p_loss_mw: Optional[float] = None, renewable_penetration: fl...` | Simulate one generator outage scenario and return PMU trajectory (or (raw, pmu) if return_raw). | pure / returns value |
| &nbsp;&nbsp;`ScenarioGenerator.generate_scenario_batch` (L569) | `(self, gen_buses: Optional[List[int]] = None, load_scales: Optional[List[float]] = No...` | Generate scenarios over the combinatorial grid, stratifying when max_scenarios < grid size. | pure / returns value |

### `scripts/build_pdfs.py` (172 lines)
*Build the three committed PDFs from their rendered sources with headless Chrome/Chromium.* **Internal connections:** Standard library / scientific stack only.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def find_chrome` (L30) | `() -> str` | Internal helper (no docstring). | pure / returns value |
| `def print_to_pdf` (L61) | `(chrome: str, html_path: Path, pdf_path: Path, budget_ms: int = 30000) -> None` | Internal helper (no docstring). | spawns subprocess |
| `def build_paper` (L134) | `(chrome: str) -> None` | Internal helper (no docstring). | writes files, reads files, modifies filesystem |
| `def build_presentation` (L146) | `(chrome: str) -> None` | Internal helper (no docstring). | pure / returns value |
| `def build_guide` (L151) | `(chrome: str) -> None` | Internal helper (no docstring). | spawns subprocess |
| `def main` (L158) | `(argv = None) -> int` | Internal helper (no docstring). | pure / returns value |

### `scripts/build_summary.py` (2179 lines)
*Build canonical results/summary.json single source of truth from pipeline artifacts.* **Internal connections:** `pmu_fsa.evaluation.latency`, `pmu_fsa.evaluation.noise_stress`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.pipeline.run_experiments`, `pmu_fsa.provenance`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.renewables`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _check_finite` (L200) | `(val: float, context: str) -> float` | Internal helper (no docstring). | pure / returns value |
| `def _read_checked_csv` (L207) | `(tables_dir: Path, filename: str) -> pd.DataFrame` | Internal helper (no docstring). | reads files |
| `def _reject_json_constant` (L234) | `(token: str) -> Any` | Internal helper (no docstring). | pure / returns value |
| `def _read_checked_json` (L238) | `(path: Path) -> Dict[str, Any]` | Internal helper (no docstring). | reads files |
| `def _git_output` (L248) | `(project_root: Path, args: List[str], default: str = 'unknown') -> str` | Internal helper (no docstring). | spawns subprocess |
| `def _clean_cpu_label` (L265) | `(raw: str) -> str` | Internal helper (no docstring). | pure / returns value |
| `def _detect_cpu_brand` (L269) | `(project_root: Path) -> str` | Internal helper (no docstring). | reads files |
| `def _collect_test_counts` (L283) | `(project_root: Path, test_count_override: Optional[int] = None, unit_test_count_overr...` | Internal helper (no docstring). | spawns subprocess |
| `def _rating_envelope` (L343) | `(load_scale: float, reserve_margin: Optional[float]) -> Dict[str, Any]` | Pre-fault dispatch vs. nameplate at one load scale (no simulation: power flow only). | pure / returns value |
| `def _scan_raw_sim_saturation` (L374) | `(raw_sim_dir: Path, manifest: Dict[str, Any]) -> Tuple[int, float]` | Internal helper (no docstring). | reads files |
| `def _parse_ci_pair` (L416) | `(ci_str: str, context: str) -> Tuple[float, float]` | Internal helper (no docstring). | pure / returns value |
| `def _window_key` (L423) | `(w: float) -> str` | Internal helper (no docstring). | pure / returns value |
| `def _parse_window_table` (L427) | `(df: pd.DataFrame, table_label: str) -> Dict[str, Dict[str, Any]]` | Internal helper (no docstring). | pure / returns value |
| `def _parse_stat_table` (L463) | `(df: pd.DataFrame, table_label: str) -> Dict[str, Dict[str, Any]]` | Internal helper (no docstring). | pure / returns value |
| `def _parse_noise_table` (L502) | `(df: pd.DataFrame, table_label: str) -> Dict[str, Dict[str, Any]]` | Internal helper (no docstring). | pure / returns value |
| `def _compute_model_diagnostics` (L531) | `(features_npz_path: Path, models_dir: Path, threshold_hz: float) -> Dict[str, Any]` | Compute exact P99/max regression error, confusion matrices, interval coverage, and 532 held-out calibration. | reads files |
| `def _parse_multiseed_rank_spearman` (L681) | `(project_root: Path) -> float` | Internal helper (no docstring). | reads files |
| `def validate_summary` (L692) | `(obj: Any, path: str = 'summary') -> None` | Recursively verify summary contains no NaN, Inf, or None values. | pure / returns value |
| `def build_summary` (L719) | `(project_root: Path = PROJECT_ROOT, config_path: Optional[Path] = None, test_count: O...` | Aggregate all generated manifests, CSV tables, and live artifact counts into one dict. | pure / returns value |
| `def write_summary` (L2133) | `(summary: Dict[str, Any], output_path: Path = PROJECT_ROOT / 'resul...) -> Path` | Internal helper (no docstring). | writes files, modifies filesystem |
| `def parse_args` (L2142) | `(args: Optional[List[str]] = None) -> argparse.Namespace` | Internal helper (no docstring). | pure / returns value |
| `def main` (L2156) | `(args: Optional[List[str]] = None) -> int` | Internal helper (no docstring). | pure / returns value |

### `scripts/evaluate_all.py` (1484 lines)
*Run leak-free sensitivity, OOD, noise, latency, statistical, and interpretability benchmarks.* **Internal connections:** `pmu_fsa.evaluation.coi_gap`, `pmu_fsa.evaluation.detection_delay`, `pmu_fsa.evaluation.grouped_cv`, `pmu_fsa.evaluation.interpretability`, `pmu_fsa.evaluation.latency`, `pmu_fsa.evaluation.noise_stress`, `pmu_fsa.evaluation.ood_generalization`, `pmu_fsa.evaluation.sensitivity`, `pmu_fsa.evaluation.statistical_tests`, `pmu_fsa.evaluation.threshold_validation`, `pmu_fsa.features.extractor`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.scenario_generator`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _df_to_markdown` (L70) | `(df: pd.DataFrame) -> str` | Internal helper (no docstring). | pure / returns value |
| `def _save_table` (L90) | `(df: pd.DataFrame, tables_dir: Path, stem: str) -> str` | Internal helper (no docstring). | writes files |
| `def _generate_fallback_50hz_scenarios` (L97) | `(seed: int = 42) -> List[Dict[str, Any]]` | Generate fast synthetic 50 Hz partitioned scenarios ONLY when --data-dir has zero .npz files. | pure / returns value |
| `def _load_saved_models` (L156) | `(models_dir: Path) -> Dict[str, Any]` | Internal helper (no docstring). | reads files |
| `def _export_limitations_table` (L196) | `(tables_dir: Path) -> None` | Export limitations_and_assumptions.{csv,md} with accurate physics/PMU specs and dynamic MAE values. | reads files |
| `def _export_reference_tables` (L329) | `(tables_dir: Path, scenarios: List[Dict[str, Any]], threshold: float) -> None` | Export reference specification tables as machine-readable CSV & Markdown. | pure / returns value |
| `def _run_frequency_threshold_sensitivity` (L395) | `(X_train: np.ndarray, y_train_nadir: np.ndarray, X_val: Optional[np.ndarray], y_val_n...` | Evaluate classification & calibration sensitivity across physical nadir security thresholds. | pure / returns value |
| `def parse_args` (L460) | `(args = None)` | Internal helper (no docstring). | pure / returns value |
| `def main` (L486) | `(args = None) -> int` | Internal helper (no docstring). | writes files, reads files, spawns subprocess, modifies filesystem |

### `scripts/extract_features.py` (464 lines)
*Extract canonical 14 causal PMU features and full metadata from scenario .npz files.* **Internal connections:** `pmu_fsa.features`, `pmu_fsa.features.extractor`, `pmu_fsa.simulation.dataset_validator`, `pmu_fsa.simulation.scenario_generator`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def parse_args` (L63) | `(args = None)` | Internal helper (no docstring). | pure / returns value |
| `def _apply_partial_pmu_mask` (L98) | `(scenarios: List[Dict[str, Any]], observed_buses: Sequence[int]) -> List[Dict[str, Any]]` | Mask unobserved bus columns to NaN and recompute wide-area PMU system frequency. | pure / returns value |
| `def _build_extractor` (L130) | `(f_nominal: float, has_partial_pmu: bool, observed_buses: Optional[Sequence[int]] = N...` | Internal helper (no docstring). | pure / returns value |
| `def _to_portable_path` (L150) | `(p: Optional[Path]) -> Optional[str]` | Internal helper (no docstring). | pure / returns value |
| `def _canonical_feature_columns` (L159) | `(X_df: pd.DataFrame) -> List[str]` | Internal helper (no docstring). | pure / returns value |
| `def extract_for_window` (L167) | `(extractor: FeatureExtractor, scenarios: List[Dict[str, Any]], t_obs: float, output_p...` | Extract 14 canonical features + 14 metadata columns for window t_obs and save .npz/.csv. | writes files, modifies filesystem |
| `def main` (L349) | `(args = None) -> int` | Internal helper (no docstring). | writes files, modifies filesystem |

### `scripts/generate_figures.py` (2986 lines)
*Generate all 17 publication figures (PNG + PDF) from real experimental outputs.* **Internal connections:** `pmu_fsa.models.calibration_metrics`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.pmu_recorder`, `pmu_fsa.simulation.scenario_generator`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def save_dual` (L183) | `(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | writes files |
| `def _load_raw_sim_npz` (L192) | `(fp: Path) -> Dict[str, Any]` | Internal helper (no docstring). | reads files |
| `def _index_scenarios` (L206) | `(raw_dir: Path, raw_sim_dir: Path) -> List[Dict[str, Any]]` | Internal helper (no docstring). | reads files |
| `def _compute_area_frequencies` (L232) | `(bus_freqs: np.ndarray) -> Dict[int, np.ndarray]` | Internal helper (no docstring). | pure / returns value |
| `def _parse_ci_string` (L240) | `(val: Any) -> Tuple[float, float]` | Internal helper (no docstring). | pure / returns value |
| `def plot_fig01_system_and_architecture` (L248) | `(out_dir: Path, feat_path: Path, models_dir: Path, tables_dir: Path, dpi: int = 240) ...` | Internal helper (no docstring). | reads files |
| `def plot_fig02_generation_loss_response` (L530) | `(out_dir: Path, raw_dir: Path, raw_sim_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | pure / returns value |
| `def plot_fig03_causal_window_illustration` (L714) | `(out_dir: Path, raw_dir: Path, raw_sim_dir: Path, proc_dir: Path, dpi: int = 240) -> ...` | Internal helper (no docstring). | reads files |
| `def plot_fig04_pmu_and_feature_distributions` (L894) | `(out_dir: Path, proc_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig05_nadir_parity_and_residuals` (L983) | `(out_dir: Path, feat_path: Path, models_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig06_regression_model_comparison` (L1138) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig07_classification_and_safety` (L1246) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig08_calibration_reliability` (L1430) | `(out_dir: Path, feat_path: Path, models_dir: Path, tables_dir: Path, dpi: int = 240) ...` | Internal helper (no docstring). | reads files |
| `def plot_fig09_window_sensitivity` (L1621) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig10_ood_generalization` (L1748) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig11_pmu_noise_robustness` (L1937) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig12_feature_importance_and_ablation` (L2064) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig13_latency_and_learning_curve` (L2173) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig14_statistical_and_latency_distributions` (L2295) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig15_reserve_adequacy_sweep` (L2462) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig16_grouped_cv_generalization` (L2651) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def plot_fig17_detection_delay_sweep` (L2809) | `(out_dir: Path, tables_dir: Path, dpi: int = 240) -> Tuple[Path, Path]` | Internal helper (no docstring). | reads files |
| `def parse_args` (L2932) | `(args = None)` | Internal helper (no docstring). | pure / returns value |
| `def main` (L2945) | `(args = None) -> int` | Internal helper (no docstring). | modifies filesystem |

### `scripts/generate_project_guide.py` (830 lines)
*Generate BTP_Complete_Project_Guide.pdf from verified 750-scenario 50.0 Hz results.* **Internal connections:** Standard library / scientific stack only.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _find_chrome` (L19) | `() -> str` | CHROME_BIN if set, else the same cross-platform search scripts/build_pdfs.py uses. | pure / returns value |
| `def _img_uri` (L30) | `(filename: str) -> str` | Internal helper (no docstring). | reads files |
| `def build_html` (L38) | `() -> str` | Internal helper (no docstring). | pure / returns value |
| `def main` (L807) | `() -> int` | Internal helper (no docstring). | writes files, spawns subprocess |

### `scripts/render_docs.py` (275 lines)
*Render project documentation from docs/templates/*.tmpl and results/summary.json.* **Internal connections:** Standard library / scientific stack only.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _reject_json_constant` (L32) | `(token: str) -> Any` | Internal helper (no docstring). | pure / returns value |
| `def load_summary` (L36) | `(summary_path: Path) -> Dict[str, Any]` | Internal helper (no docstring). | reads files |
| `def resolve_key` (L46) | `(summary: Dict[str, Any], key_path: str) -> Any` | Resolve a dot-separated key path inside summary, failing loudly on missing/invalid values. | pure / returns value |
| `def _format_value` (L74) | `(val: Any, fmt_spec: Optional[str], key_path: str) -> str` | Internal helper (no docstring). | pure / returns value |
| `def render_template_text` (L90) | `(template_text: str, summary: Dict[str, Any], source_name: str = '<template>') -> Tup...` | Render template_text against summary, returning (rendered_text, placeholder_count). | pure / returns value |
| `def _validate_rendered_target` (L123) | `(target_rel: str, rendered_text: str, target_path: Optional[Path] = None) -> None` | Internal helper (no docstring). | pure / returns value |
| `def render_all_docs` (L128) | `(project_root: Path = PROJECT_ROOT, summary_path: Optional[Path] = None, templates_ro...` | Render all configured templates to disk and validate Python outputs via py_compile. | writes files, reads files, modifies filesystem |
| `def check_all_docs` (L169) | `(project_root: Path = PROJECT_ROOT, summary_path: Optional[Path] = None, templates_ro...` | Verify all rendered targets on disk match templates + summary.json byte-for-byte. | reads files |
| `def parse_args` (L220) | `(args: Optional[List[str]] = None) -> argparse.Namespace` | Internal helper (no docstring). | pure / returns value |
| `def main` (L237) | `(args: Optional[List[str]] = None) -> int` | Internal helper (no docstring). | pure / returns value |

### `scripts/run_all.py` (401 lines)
*Master end-to-end runner for the 50.0 Hz IEEE 39-bus PMU-FSA research pipeline.* **Internal connections:** `pmu_fsa.pipeline.run_experiments`, `pmu_fsa.simulation.dataset_validator`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.scenario_generator`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _df_to_markdown` (L45) | `(df: pd.DataFrame) -> str` | Internal helper (no docstring). | pure / returns value |
| `def export_dataset_and_calibration_tables` (L63) | `(features_csv_path: Path, manifest_path: Path, training_metrics_path: Path, tables_di...` | Export dataset_composition, partition_summary, scenario_partitioning, and calibration_comparison tables. | writes files, reads files, modifies filesystem |
| `def parse_args` (L205) | `(args = None)` | Internal helper (no docstring). | pure / returns value |
| `def _run_cmd` (L234) | `(cmd: List[str]) -> None` | Internal helper (no docstring). | spawns subprocess |
| `def main` (L241) | `(args = None) -> int` | Internal helper (no docstring). | pure / returns value |

### `scripts/run_reserve_study.py` (906 lines)
*Reserve-adequacy sweep across governor headroom limits (10%, 15%, 20%, nameplate only).* **Internal connections:** `pmu_fsa.features.extractor`, `pmu_fsa.models.regressors`, `pmu_fsa.pipeline.run_experiments`, `pmu_fsa.simulation.dynamic_engine`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.renewables`, `pmu_fsa.simulation.scenario_generator`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _get_study_tuning_grids` (L71) | `() -> Dict[str, Dict[str, Any]]` | Matched train->val hyperparameter grids aligned identically with scripts/train_models.py. | pure / returns value |
| `def _make_study_estimator` (L142) | `(m_key: str, hp: Dict[str, Any], clip_bounds: Tuple[float, float], seed: int) -> Any` | Internal helper (no docstring). | pure / returns value |
| `def _df_to_markdown` (L204) | `(df: pd.DataFrame) -> str` | Internal helper (no docstring). | pure / returns value |
| `def _margin_label` (L224) | `(rm: Optional[float]) -> str` | Internal helper (no docstring). | pure / returns value |
| `def _margin_key` (L228) | `(rm: Optional[float]) -> str` | Internal helper (no docstring). | pure / returns value |
| `def _build_grid_combos` (L232) | `(cfg: ExperimentConfig) -> List[Tuple[int, float, float, float, ...` | Internal helper (no docstring). | pure / returns value |
| `def _simulate_and_extract_worker` (L270) | `(payload: Tuple[Dict[str, Any], Dict[str, A...) -> Dict[str, Any]` | Simulate one scenario and return compact causal features + saturation metadata. | pure / returns value |
| `def _rating_basis_worker` (L314) | `(payload: Tuple[str, Optional[float], Dict[...) -> Dict[str, Any]` | One scenario under a given active-power rating basis: nadir, arrest and security only. | pure / returns value |
| `def _rating_basis_sensitivity` (L356) | `(cfg: ExperimentConfig, combos: List[Tuple], workers: int) -> pd.DataFrame` | Shipped MVA-nameplate limit vs. MW capability sqrt(S^2 - Q0^2) at the design reserve margin. | pure / returns value |
| `def _try_load_existing_margin_dataset` (L404) | `(rm: Optional[float], cfg: ExperimentConfig, expected_n: int, project_root: Path) -> ...` | Reuse data/processed/features.npz + data/raw_sim/*.npz when verified to match rm. | reads files |
| `def _simulate_margin_dataset` (L506) | `(rm: Optional[float], cfg: ExperimentConfig, combos: List[Tuple[int, float, float, fl...` | Internal helper (no docstring). | pure / returns value |
| `def _eval_reg_metrics` (L571) | `(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]` | Internal helper (no docstring). | pure / returns value |
| `def _build_study_regressors` (L585) | `(selected_alpha: float, clip_bounds: Tuple[float, float], seed: int) -> List[Tuple[st...` | Internal helper (no docstring). | pure / returns value |
| `def _evaluate_margin` (L620) | `(rm: Optional[float], ds: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], List[Di...` | Internal helper (no docstring). | pure / returns value |
| `def parse_args` (L796) | `(args: Optional[List[str]] = None) -> argparse.Namespace` | Internal helper (no docstring). | pure / returns value |
| `def main` (L822) | `(args: Optional[List[str]] = None) -> int` | Internal helper (no docstring). | writes files, modifies filesystem |

### `scripts/run_simulations.py` (347 lines)
*Generate IEEE 39-bus raw simulation and observable PMU trajectory .npz files.* **Internal connections:** `pmu_fsa.simulation.dataset_validator`, `pmu_fsa.simulation.ieee39_data`, `pmu_fsa.simulation.pmu_recorder`, `pmu_fsa.simulation.scenario_generator`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def parse_args` (L39) | `(args = None)` | Internal helper (no docstring). | pure / returns value |
| `def _resolve_sim_and_report_paths` (L107) | `(output_dir_arg: str, raw_sim_arg: Optional[str], manifest_arg: Optional[str], report...` | Internal helper (no docstring). | pure / returns value |
| `def main` (L141) | `(args = None) -> int` | Internal helper (no docstring). | modifies filesystem |

### `scripts/train_models.py` (1714 lines)
*Train leak-free nadir regressors and calibrated security classifiers (50.0 Hz standard).* **Internal connections:** `pmu_fsa.evaluation.interpretability`, `pmu_fsa.evaluation.statistical_tests`, `pmu_fsa.models.calibrated_gb`, `pmu_fsa.models.calibration_metrics`, `pmu_fsa.models.classifiers`, `pmu_fsa.models.conformal`, `pmu_fsa.models.regressors`.

| Symbol & Line | Signature | Purpose | Side Effects |
|---|---|---|---|
| `def _get_git_commit` (L27) | `() -> str` | Internal helper (no docstring). | spawns subprocess |
| `def _json_safe_hp` (L40) | `(hp: Dict[str, Any]) -> Dict[str, Any]` | Internal helper (no docstring). | pure / returns value |
| `def _attach_artifact_metadata` (L54) | `(estimator: Any, model_key: str, selection_role: str, feature_names: List[str], seed:...` | Internal helper (no docstring). | pure / returns value |
| `def bootstrap_mae_ci` (L136) | `(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple...` | Compute 95% scenario-level bootstrap confidence interval for MAE. | pure / returns value |
| `def _df_to_markdown` (L147) | `(df: pd.DataFrame) -> str` | Internal helper (no docstring). | pure / returns value |
| `def _compute_subgroup_breakdown` (L165) | `(y_true_nadir: np.ndarray, y_pred_nadir: np.ndarray, y_true_sec: np.ndarray, p_pred_s...` | Compute held-out test regression & classification metrics across physical subgroups. | pure / returns value |
| `def get_regressor_tuning_grids` (L223) | `() -> Dict[str, Dict[str, Any]]` | Return matched, transparent validation tuning grids (~6-12 candidates per tunable regressor). | pure / returns value |
| `def get_classifier_tuning_grids` (L314) | `() -> Dict[str, Dict[str, Any]]` | Return matched validation tuning grids (~8 candidates per tunable classifier). | pure / returns value |
| `def _instantiate_regressor` (L383) | `(key: str, hp: Dict[str, Any], seed: int) -> Any` | Internal helper (no docstring). | pure / returns value |
| `def _instantiate_classifier` (L439) | `(key: str, hp: Dict[str, Any], threshold: float, seed: int) -> Any` | Internal helper (no docstring). | pure / returns value |
| `def _tune_regressor_on_val` (L483) | `(key: str, grid_spec: Dict[str, Any], X_train_df: pd.DataFrame, y_train: np.ndarray, ...` | Evaluate all candidate hyperparameters strictly on ``train -> val`` (min val MAE). | pure / returns value |
| `def _tune_classifier_on_val` (L552) | `(key: str, grid_spec: Dict[str, Any], X_train_df: pd.DataFrame, y_train_sec: np.ndarr...` | Evaluate all candidate hyperparameters strictly on ``train -> val`` (min val Brier). | pure / returns value |
| `def _export_conformal_diagnostics` (L625) | `(out_path: Path, trained_clf_objects: Dict[str, Any], X: np.ndarray, y_nadir: np.ndar...` | Evaluate frozen split conformal predictors across ID/OOD regimes and write diagnostics JSON. | writes files |
| `def parse_args` (L776) | `(args = None)` | Internal helper (no docstring). | pure / returns value |
| `def main` (L825) | `(args = None) -> int` | Internal helper (no docstring). | writes files, reads files, modifies filesystem |



---

# Appendix D — Complete 34-Entry IEEE Verified Bibliography With Access Status

Pulled live from `docs/references_verified.json` (1:1 aligned with `docs/IEEE_BTP_Research_Paper.md`): **34 active verified entries** (**28 CrossRef/DOI-resolved** + **6 ISBN/arXiv/JSTOR/official-regulatory**; **0 fabricated papers**). Honest audit access breakdown: **`3` `FULL-TEXT INSPECTED`**, **`25` `ABSTRACT/METADATA ONLY`**, **`6` `SECONDARY/STANDARD SUMMARY`**.
- **Dropped Legacy Entry:** Legacy `[17]` (P. Sarajčev, A. Kunac, G. Petrović, M. Despalatović, 2021, DOI `10.5281/zenodo.4521886`) was verified real (short-circuit TSA dataset) and cleanly dropped from the active paper bibliography because it is never individually cited in the manuscript.

| Ref | Complete IEEE Citation | Verified Identifier | Honest Access Status |
|---|---|---|---|
| **[1]** | P. Kundur, *Power System Stability and Control*. New York, NY, USA: McGraw-Hill, 1994, ISBN 978-0-07-035958-1. | ISBN `978-0-07-035958-1` | `SECONDARY/STANDARD SUMMARY` |
| **[2]** | M. A. Pai, *Energy Function Analysis for Power System Stability*. Boston, MA, USA: Kluwer Academic Publishers, 1989, ISBN 978-0-7923-9035-3. | ISBN `978-0-7923-9035-3` | `SECONDARY/STANDARD SUMMARY` |
| **[3]** | T. Athay, R. Podmore, and S. Virmani, "A practical method for the direct analysis of transient stability," *IEEE Trans. Power App. Syst.*, vol. PAS-98, no. 2, pp. 573-584, Mar./Apr. 1979, doi: 10.1109/TPAS.1979.319407. | `10.1109/TPAS.1979.319407` | `ABSTRACT/METADATA ONLY` |
| **[4]** | *IEEE Standard for Synchrophasor Measurements for Power Systems*, IEEE Std C37.118.1-2011, Dec. 2011, doi: 10.1109/IEEESTD.2011.6111219. | `10.1109/IEEESTD.2011.6111219` | `SECONDARY/STANDARD SUMMARY` |
| **[5]** | *IEEE Standard for Synchrophasor Data Transfer for Power Systems*, IEEE Std C37.118.2-2024, Dec. 2024, doi: 10.1109/IEEESTD.2024.10794635. | `10.1109/IEEESTD.2024.10794635` | `SECONDARY/STANDARD SUMMARY` |
| **[6]** | Central Electricity Regulatory Commission (CERC), *Central Electricity Regulatory Commission (Indian Electricity Grid Code) Regulations, 2023*, Notification No. L-1/265/2022/CERC, New Delhi, India, May 29, 2023 (Gazette No. 488, Jul. 11, 2023; effective Oct. 1, 2023). [Online]. Available: https://cercind.gov.in/Regulations/180-Regulations.pdf | `https://cercind.gov.in/Regulations/180-Regulations.pdf` | `FULL-TEXT INSPECTED` |
| **[7]** | Y. Zhang, Q. Guo, Y. Zhou, and H. Sun, "Online frequency security assessment based on analytical model considering limiting modules," *CSEE J. Power Energy Syst.*, vol. 8, no. 5, pp. 1363-1372, Sep. 2022, doi: 10.17775/CSEEJPES.2020.05350. | `10.17775/CSEEJPES.2020.05350` | `ABSTRACT/METADATA ONLY` |
| **[8]** | H. Li, C. Li, and Y. Liu, "Machine learning-based frequency security early warning considering uncertainty of renewable generation," *Int. J. Electr. Power Energy Syst.*, vol. 134, Art. no. 107403, Jan. 2022, doi: 10.1016/j.ijepes.2021.107403. | `10.1016/j.ijepes.2021.107403` | `ABSTRACT/METADATA ONLY` |
| **[9]** | C. Wang, B. Li, C. Liu, and P. Li, "Convolutional neural network-based power system frequency security assessment," *IET Energy Syst. Integr.*, vol. 3, no. 3, pp. 250-262, Sep. 2021, doi: 10.1049/esi2.12021. | `10.1049/esi2.12021` | `ABSTRACT/METADATA ONLY` |
| **[10]** | M. J. Jiménez-Navarro, J. M. Riquelme-Domínguez, M. Carranza-García, and F. M. González-Longatt, "A real-time machine learning-based methodology for short-term frequency nadir prediction in low-inertia power systems," *Neurocomputing*, vol. 626, Art. no. 129583, Apr. 2025, doi: 10.1016/j.neucom.2025.129583. | `10.1016/j.neucom.2025.129583` | `ABSTRACT/METADATA ONLY` |
| **[11]** | F. Boronuosi, S. Azad, M.-T. Ameli, and M. R. Shadi, "Dynamic security assessment of power systems using a deep learning and GAIN-based approach for addressing missing data," *Results Eng.*, vol. 27, Art. no. 106585, Sep. 2025, doi: 10.1016/j.rineng.2025.106585. | `10.1016/j.rineng.2025.106585` | `ABSTRACT/METADATA ONLY` |
| **[12]** | G. M. Paldino, R. Petit, S. Iuliano, A. Vaccaro, and G. Bontempi, "Topology-aware feature engineering for data-driven Dynamic Security Assessment using electricity market data," *Int. J. Electr. Power Energy Syst.*, vol. 177, Art. no. 111865, Apr. 2026, doi: 10.1016/j.ijepes.2026.111865. | `10.1016/j.ijepes.2026.111865` | `ABSTRACT/METADATA ONLY` |
| **[13]** | W. He, X.-P. Pan, J.-P. Guo, X.-R. Sun, and P. Zhou, "Frequency stability assessment under partial observability: A mixed Gramian Angular Field and ConvNeXt approach," *Sustain. Energy Grids Netw.*, vol. 46, Art. no. 102272, Jun. 2026, doi: 10.1016/j.segan.2026.102272. | `10.1016/j.segan.2026.102272` | `ABSTRACT/METADATA ONLY` |
| **[14]** | K. Aygul, N. Aksoy, F. Kucuktezcan, and I. Genc, "From black box to decision support: An interpretable clustering-based ensemble for dynamic security assessment in modern power systems," *Knowledge-Based Systems*, vol. 338, Art. no. 115490, Apr. 2026, doi: 10.1016/j.knosys.2026.115490. | `10.1016/j.knosys.2026.115490` | `ABSTRACT/METADATA ONLY` |
| **[15]** | J. Wu, J. Li, F. Shi, L. Li, and Z. Zhang, "Data-driven integrated method for frequency security assessment and control in power systems," *Int. J. Electr. Power Energy Syst.*, vol. 176, Art. no. 111687, Mar. 2026, doi: 10.1016/j.ijepes.2026.111687. | `10.1016/j.ijepes.2026.111687` | `ABSTRACT/METADATA ONLY` |
| **[16]** | M. Shamseldein, "DSA-SafetyBench: A safety-aware benchmark for artificial-intelligence-based dynamic security assessment in energy systems," *Energy AI*, vol. 25, Art. no. 100811, Sep. 2026, doi: 10.1016/j.egyai.2026.100811. | `10.1016/j.egyai.2026.100811` | `ABSTRACT/METADATA ONLY` |
| **[17]** | A. B. Kilembe, R. I. Hamilton, and P. N. Papadopoulos, "Explainable machine learning: A SHAP value-based approach to locational frequency stability," *Int. J. Electr. Power Energy Syst.*, vol. 170, Art. no. 110885, Sep. 2025, doi: 10.1016/j.ijepes.2025.110885. | `10.1016/j.ijepes.2025.110885` | `ABSTRACT/METADATA ONLY` |
| **[18]** | L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5-32, Oct. 2001, doi: 10.1023/A:1010933404324. | `10.1023/A:1010933404324` | `ABSTRACT/METADATA ONLY` |
| **[19]** | J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Ann. Statist.*, vol. 29, no. 5, pp. 1189-1232, Oct. 2001, doi: 10.1214/aos/1013203451. | `10.1214/aos/1013203451` | `ABSTRACT/METADATA ONLY` |
| **[20]** | J. C. Platt, "Probabilities for SV machines," in *Advances in Large-Margin Classifiers*, A. J. Smola et al., Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61-74, ISBN 978-0-262-19448-8. | ISBN `978-0-262-19448-8` | `ABSTRACT/METADATA ONLY` |
| **[21]** | B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in *Proc. 8th ACM SIGKDD Int. Conf. Knowl. Discov. Data Mining*, Edmonton, AB, Canada, Jul. 2002, pp. 694-699, doi: 10.1145/775047.775151. | `10.1145/775047.775151` | `ABSTRACT/METADATA ONLY` |
| **[22]** | A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd Int. Conf. Mach. Learn. (ICML)*, Bonn, Germany, Aug. 2005, pp. 625-632, doi: 10.1145/1102351.1102430. | `10.1145/1102351.1102430` | `ABSTRACT/METADATA ONLY` |
| **[23]** | G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1-3, Jan. 1950, doi: 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2. | `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2` | `ABSTRACT/METADATA ONLY` |
| **[24]** | P. M. Anderson and M. Mirheydar, "A low-order system frequency response model," *IEEE Trans. Power Syst.*, vol. 5, no. 3, pp. 720-729, Aug. 1990, doi: 10.1109/59.65898. | `10.1109/59.65898` | `ABSTRACT/METADATA ONLY` |
| **[25]** | F. Milano and Á. Ortega, "Frequency divider," *IEEE Trans. Power Syst.*, vol. 32, no. 2, pp. 1493-1501, Mar. 2017, doi: 10.1109/TPWRS.2016.2569563. | `10.1109/TPWRS.2016.2569563` | `ABSTRACT/METADATA ONLY` |
| **[26]** | L. Liu, W. Li, Y. Ba, J. Shen, C. Jin, and K. Wen, "An analytical model for frequency nadir prediction following a major disturbance," *IEEE Trans. Power Syst.*, vol. 35, no. 4, pp. 2527-2536, Jul. 2020, doi: 10.1109/TPWRS.2019.2963706. | `10.1109/TPWRS.2019.2963706` | `ABSTRACT/METADATA ONLY` |
| **[27]** | Dhanuja Lekshmi J., Z. H. Rather, and B. C. Pal, "Online estimation of disturbance size and frequency nadir prediction in renewable energy integrated power systems," *IEEE Trans. Power Syst.*, vol. 39, no. 1, pp. 1126-1137, Jan. 2024, doi: 10.1109/TPWRS.2023.3267744. | `10.1109/TPWRS.2023.3267744` | `ABSTRACT/METADATA ONLY` |
| **[28]** | X. Liu, J. Xie, X. Fang, H. Yuan, B. Wang, H. Wu, and J. Tan, "A comparison of machine learning methods for frequency nadir estimation in power systems," in *Proc. IEEE Kansas Power Energy Conf. (KPEC)*, Manhattan, KS, USA, Apr. 2022, pp. 1-5, doi: 10.1109/KPEC54747.2022.9814724. | `10.1109/KPEC54747.2022.9814724` | `ABSTRACT/METADATA ONLY` |
| **[29]** | J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," *J. Amer. Statist. Assoc.*, vol. 113, no. 523, pp. 1094-1111, Jul. 2018, doi: 10.1080/01621459.2017.1307116. | `10.1080/01621459.2017.1307116` | `FULL-TEXT INSPECTED` |
| **[30]** | Y. Romano, E. Patterson, and E. J. Candès, "Conformalized quantile regression," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, pp. 3543-3553, Dec. 2019. | `https://arxiv.org/abs/1905.03222` | `FULL-TEXT INSPECTED` |
| **[31]** | S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65-70, 1979. [Online]. Available: https://www.jstor.org/stable/4615733 | `https://www.jstor.org/stable/4615733` | `ABSTRACT/METADATA ONLY` |
| **[32]** | *IEEE/IEC International Standard—Measuring Relays and Protection Equipment—Part 118-1: Synchrophasor for Power Systems—Measurements*, IEC/IEEE 60255-118-1-2018, Dec. 2018, doi: 10.1109/IEEESTD.2018.8577045. | `10.1109/IEEESTD.2018.8577045` | `SECONDARY/STANDARD SUMMARY` |
| **[33]** | C. J. Clopper and E. S. Pearson, "The use of confidence or fiducial limits illustrated in the case of the binomial," *Biometrika*, vol. 26, no. 4, pp. 404-413, Dec. 1934, doi: 10.1093/biomet/26.4.404. | `10.1093/biomet/26.4.404` | `ABSTRACT/METADATA ONLY` |
| **[34]** | IEEE Committee Report, "Dynamic models for steam and hydro turbines in power system studies," *IEEE Trans. Power App. Syst.*, vol. PAS-92, no. 6, pp. 1904-1915, Nov./Dec. 1973, doi: 10.1109/TPAS.1973.293570. | `10.1109/TPAS.1973.293570` | `SECONDARY/STANDARD SUMMARY` |
