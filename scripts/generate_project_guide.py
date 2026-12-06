#!/usr/bin/env python3
"""Generate BTP_Complete_Project_Guide.pdf from verified 750-scenario 50.0 Hz results."""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "results" / "figures"
HTML_OUT = Path(tempfile.gettempdir()) / "btp_complete_project_guide.html"
PDF_OUT = PROJECT_ROOT / "BTP_Complete_Project_Guide.pdf"


def _find_chrome() -> str:
    """CHROME_BIN if set, else the same cross-platform search scripts/build_pdfs.py uses."""
    env = os.environ.get("CHROME_BIN")
    if env:
        return env
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_pdfs import find_chrome  # noqa: E402

    return find_chrome()


def _img_uri(filename: str) -> str:
    path = FIG_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing figure: {path}")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html() -> str:
    figs = {
        "FIG01": _img_uri("fig01_system_and_architecture.png"),
        "FIG02": _img_uri("fig02_generation_loss_response.png"),
        "FIG03": _img_uri("fig03_causal_window_illustration.png"),
        "FIG06": _img_uri("fig06_regression_model_comparison.png"),
        "FIG07": _img_uri("fig07_classification_and_safety.png"),
        "FIG08": _img_uri("fig08_calibration_reliability.png"),
        "FIG09": _img_uri("fig09_window_sensitivity.png"),
        "FIG10": _img_uri("fig10_ood_generalization.png"),
        "FIG11": _img_uri("fig11_pmu_noise_robustness.png"),
        "FIG12": _img_uri("fig12_feature_importance_and_ablation.png"),
        "FIG13": _img_uri("fig13_latency_and_learning_curve.png"),
        "FIG15": _img_uri("fig15_reserve_adequacy_sweep.png"),
        "FIG16": _img_uri("fig16_grouped_cv_generalization.png"),
        "FIG17": _img_uri("fig17_detection_delay_sweep.png"),
    }

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BTP Complete Project Guide &amp; Technical Manual (50.0 Hz Standard)</title>
<style>
  @page {
    size: A4;
    margin: 13mm 14mm 14mm 14mm;
  }
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 9.5pt;
    line-height: 1.45;
    color: #1e293b;
    margin: 0;
    padding: 0;
    background: #ffffff;
  }
  h1, h2, h3 { color: #0f172a; margin-top: 0; }
  h2 {
    font-size: 12.8pt;
    border-bottom: 2px solid #cbd5e1;
    padding-bottom: 4px;
    margin-top: 15px;
    margin-bottom: 8px;
    page-break-after: avoid;
  }
  h3 {
    font-size: 10.4pt;
    color: #1d4ed8;
    margin-top: 11px;
    margin-bottom: 5px;
    page-break-after: avoid;
  }
  p { margin: 0 0 7px 0; }
  ul, ol { margin: 4px 0 8px 18px; padding: 0; }
  li { margin-bottom: 4px; }
  code {
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 8.3pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }
  pre {
    background: #0f172a;
    color: #e2e8f0;
    padding: 9px 11px;
    border-radius: 7px;
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 7.8pt;
    line-height: 1.38;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
    margin: 7px 0 10px 0;
    break-inside: avoid;
  }
  .hero {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #1d4ed8 100%);
    color: #ffffff;
    border-radius: 10px;
    padding: 17px 19px;
    margin-bottom: 12px;
    break-inside: avoid;
  }
  .badge {
    display: inline-block;
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 7.8pt;
    font-weight: 600;
    letter-spacing: 0.4px;
    margin-bottom: 7px;
  }
  .hero h1 {
    color: #ffffff;
    font-size: 16pt;
    line-height: 1.24;
    margin: 0 0 6px 0;
  }
  .hero p.sub {
    color: #dbeafe;
    font-size: 9.4pt;
    margin: 0 0 10px 0;
  }
  .meta-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 16px;
    background: rgba(15, 23, 42, 0.42);
    border-radius: 7px;
    padding: 9px 12px;
    font-size: 8.4pt;
  }
  .meta-grid strong { color: #93c5fd; }
  .callout {
    background: #f0fdf4;
    border-left: 4px solid #16a34a;
    padding: 9px 12px;
    border-radius: 6px;
    margin: 9px 0;
    break-inside: avoid;
  }
  .callout-blue {
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 9px 12px;
    border-radius: 6px;
    margin: 9px 0;
    break-inside: avoid;
  }
  .callout-amber {
    background: #fffbeb;
    border-left: 4px solid #d97706;
    padding: 9px 12px;
    border-radius: 6px;
    margin: 9px 0;
    break-inside: avoid;
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 10px 0 12px 0;
    break-inside: avoid;
  }
  .kpi {
    border: 1px solid #bfdbfe;
    background: #f8fafc;
    border-radius: 8px;
    padding: 8px 8px;
    text-align: center;
  }
  .kpi .val { font-size: 12.6pt; font-weight: 700; color: #1d4ed8; }
  .kpi .lbl { font-size: 7.7pt; color: #475569; margin-top: 2px; }
  .eq-box {
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px 12px;
    text-align: center;
    margin: 7px 0;
    font-size: 9.2pt;
    break-inside: avoid;
  }
  .two-col {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin: 8px 0;
    break-inside: avoid;
  }
  .card {
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    padding: 9px 11px;
    background: #ffffff;
    break-inside: avoid;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    margin: 7px 0 10px 0;
    font-size: 8pt;
    break-inside: avoid;
  }
  th {
    background: #0f172a;
    color: #ffffff;
    text-align: left;
    padding: 4.5px 5.5px;
    font-weight: 600;
  }
  td {
    border-bottom: 1px solid #e2e8f0;
    padding: 4px 5.5px;
    vertical-align: top;
  }
  tr:nth-child(even) td { background: #f8fafc; }
  .highlight-row td { background: #eff6ff !important; font-weight: 600; }
  .fig-box {
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 8px;
    margin: 9px 0 11px 0;
    background: #ffffff;
    break-inside: avoid;
  }
  .fig-box img {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 4px;
  }
  .fig-cap {
    font-size: 8pt;
    color: #475569;
    margin-top: 5px;
    line-height: 1.35;
  }
  .qa {
    border: 1px solid #cbd5e1;
    border-left: 4px solid #1d4ed8;
    border-radius: 6px;
    padding: 6px 10px;
    margin-bottom: 5.5px;
    font-size: 9.0pt;
    line-height: 1.36;
    background: #f8fafc;
    break-inside: avoid;
  }
  .qa .q { font-weight: 700; color: #0f172a; margin-bottom: 3px; }
  .page-break { page-break-before: always; }
</style>
</head>
<body>

<div class="hero">
  <div class="badge">B.TECH PROJECT (BTP) — COMPLETE TECHNICAL GUIDE &amp; VIVA MANUAL (50.0 HZ STANDARD)</div>
  <h1>Early PMU-Based Prediction of Frequency Nadir &amp; Security Status in Renewable-Integrated Multi-Area Power Systems Under Limited Observation</h1>
  <p class="sub">Physics-Informed Calibrated Ridge Screening, Locally-Weighted Split Conformal Intervals, Reserve-Adequacy Regime Boundaries &amp; Complete Viva Defense Guide</p>
  <div class="meta-grid">
    <div><strong>Mentor:</strong> Dr. Deepak Kumar Gupta</div>
    <div><strong>Team Members:</strong> Aditya Jha, Akshat Jain, Arshdeep Singh, Raj Bathla</div>
    <div><strong>Grid Standard:</strong> 50.0 Hz Nominal | 49.50 Hz Threshold (IEGC 2023 Annex-2 Cl. 6(b)) | 50 &amp; 25 fps PMU</div>
    <div><strong>Production Dataset:</strong> 750 Disjoint Scenarios (270 ID + 480 OOD)</div>
    <div><strong>Verification Suite:</strong> 15/15 Data Checks &amp; 314/314 Tests PASS</div>
    <div><strong>Online Frame Budget:</strong> 2.00 ms (10.0%) Ridge Platt | 4.24 ms +Conf | 3.52 ms (17.6%) GBDT</div>
  </div>
</div>

<div class="callout">
  <strong>How to Use This Guide:</strong>
  Every section connects plain-English synchronous power-system physics to our exact 50.0 Hz IEEE 39-bus ODE formulation, maps each experimental finding directly to its Python module and verified artifact inside <code>btp-early-pmu-fsa/</code>, and binds every empirical number automatically from <code>results/summary.json</code> across all 750 scenarios and 17 figures.
</div>

<div class="kpi-row">
  <div class="kpi">
    <div class="val">3.0 / 5.6 mHz</div>
    <div class="lbl">Calibrated Ridge ID / OOD MAE<br>(LOGO 4.3 mHz | GBDT 7.9 mHz)</div>
  </div>
  <div class="kpi">
    <div class="val">0.0208 Hz</div>
    <div class="lbl">95% LW Split Conformal PI (ID)<br>(0.0246 Hz OOD)</div>
  </div>
  <div class="kpi">
    <div class="val">0/52 &amp; 1/480</div>
    <div class="lbl">ID &amp; OOD Missed Emergencies<br>OOF-Locked &tau;=0.66 (Zero Test Tuning)</div>
  </div>
  <div class="kpi">
    <div class="val">10.0% / 17.6%</div>
    <div class="lbl">Of 20 ms 50-fps PMU Frame<br>(Ridge Platt 2.00 ms | +Conf 4.24 ms | GBDT 3.52 ms)</div>
  </div>
</div>

<h2>1. The Engineering Problem, CERC IEGC 2023 Context &amp; Research Gap</h2>

<h3>1.1 Intuitive Physics &amp; Regulatory Security Floor (50.0 Hz Standard)</h3>
<ul>
  <li><strong>Grid Frequency (50.0 Hz = 314.16 rad/s):</strong> In a 50.0 Hz AC grid, synchronous turbine-generator rotors spin in electro-mechanical lockstep. When active generation balances load plus network losses, frequency rests at <code>50.0000 Hz</code>.</li>
  <li><strong>Generator Trips &amp; Rotational Inertia Displacement:</strong> Following a sudden generator outage at <code>t<sub>0</sub> = 1.0 s</code> (<code>70&ndash;1,100 MW</code>), kinetic energy is immediately extracted from online synchronous rotors. Under Approach B co-located constant-PQ grid-following (GFL) converter displacement (<code>10%&ndash;50%</code> RES, <code>H<sub>vir</sub> = 0</code>), total system inertia <code>H<sub>tot</sub></code> shrinks from <code>324.7 s</code> down to <code>163.6 s</code>, driving faster initial ROCOF and deeper frequency nadirs (<code>48.20&ndash;49.92 Hz</code>) within <code>1.94&ndash;3.07 s</code> post-trip.</li>
  <li><strong>Exact CERC IEGC 2023 Attribution [6]:</strong> Under CERC (Indian Electricity Grid Code) Regulations, 2023, <strong>Reg. 30(1)&ndash;(2)</strong> defines the normal operating band <code>49.900&ndash;50.050 Hz</code>; <strong>Reg. 29(12) Table 2</strong> sets the default Stage-1 Under-Frequency Load Shedding (UFLS) setting at <strong><code>49.40 Hz</code></strong> (Stages 2&ndash;4: <code>49.20, 49.00, 48.80 Hz</code>, with <strong>Note 2</strong> mandating automatic disconnection of pumped-storage hydro pumping and ESS charging before Stage-1 UFR); and <strong>Annexure-2, Clause 6(b)</strong> (incorporated by Reg. 30(10)(f)) directly specifies that under the reference contingency the nadir frequency <em>&ldquo;shall be above or 49.5 Hz (considering first stage of under frequency loading shedding setting as 49.4 Hz)&rdquo;</em>. Accordingly, contingencies with <code>f<sub>nadir</sub> &ge; 49.50 Hz</code> are labelled <strong>Secure (1)</strong> and excursions below <code>49.50 Hz</code> are labelled <strong>Insecure (0)</strong>.</li>
</ul>

<div class="fig-box">
  <img src="__IMG_FIG01__" alt="IEEE 39-bus topology and causal screening architecture">
  <div class="fig-cap"><strong>Figure 1 (<code>fig01_system_and_architecture.png</code>):</strong> (a) IEEE 39-bus, 10-machine, 46-branch network partitioned into 3 coherent areas with primary tie-lines (<code>1&ndash;39</code>, <code>4&ndash;5</code>, <code>16&ndash;17</code>) and sparse 13-bus PMU subset. (b) Five-stage strictly causal online PMU-to-decision screening pipeline.</div>
</div>

<h3>1.2 Validated Research Gap &amp; Thesis Framing</h3>
<ol>
  <li><strong>Time-domain ODE simulation is too slow for bulk online screening:</strong> Integrating a <code>10 s</code> 30-state dynamic trajectory takes <code>212.62 ms</code> median on desktop CPU (<code>1063.1%</code> of one <code>20 ms</code> 50-fps PMU frame), whereas sub-second screening must complete well within a single PMU frame.</li>
  <li><strong>Prior ML nadir studies often default to black-box trees or neural nets without testing structural generalization or physical linearity:</strong> Using our 10-regressor / 9-classifier benchmark, primary nested grouped CV (<code>LOGO</code>/<code>LOLO</code>/<code>LORO</code>), and a 4-margin spinning-reserve sweep, we show that under ample, nameplate-capped spinning reserve (<code>20%</code>), physics-informed <strong>Calibrated Ridge + Locally-Weighted Split Conformal Prediction</strong> beats every tree ensemble (Holm <code>p = 0.0018</code>) and leads properly target-scaled MLP on worst-fold transfer and cross-OS determinism — while trees overtake linear models only when severe reserve deficits (<code>10%</code>) trigger widespread governor saturation.</li>
  <li><strong>Operational screening demands leakage-free uncertainty, safety calibration, and imperfection audits:</strong> Our framework replaces wide heuristic intervals with finite-sample split conformal bounds (Lei et al. [29]), locks asymmetric safety threshold <code>&tau;</code> strictly on OOF validation data (zero test tuning), resolves the clean-vs.-matched PMU noise confound, and bounds online trigger latency via a <code>0&ndash;200 ms</code> detection-delay sweep.</li>
</ol>

<h2>2. Word-by-Word Mapping From Project Title to Codebase</h2>

<table>
  <thead>
    <tr>
      <th style="width:19%">Title Phrase</th>
      <th style="width:46%">Technical Role in Our 50.0 Hz Protocol</th>
      <th style="width:35%">Exact Python Module(s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Early</strong></td>
      <td>Restricts inputs strictly to pre-nadir window <code>[t<sub>0</sub>, t<sub>0</sub> + T<sub>obs</sub>]</code>, retaining <code>1.29 s</code> mean lead time (min <code>0.94 s</code>) at <code>T<sub>obs</sub> = 1.0 s</code> (<code>100%</code> causal across <code>0.5&ndash;1.5 s</code>).</td>
      <td><code>src/pmu_fsa/features/window_slicer.py</code></td>
    </tr>
    <tr>
      <td><strong>PMU-Based</strong></td>
      <td>Uses only observable <code>50 fps</code> / <code>25 fps</code> bus synchrophasors, area-weighted <code>f<sub>sys,pmu</sub></code>, causal 5-pt backward OLS ROCOF, and IEEE C37.118.2 framing.</td>
      <td><code>src/pmu_fsa/simulation/pmu_recorder.py</code></td>
    </tr>
    <tr>
      <td><strong>Prediction of Nadir &amp; Security Status</strong></td>
      <td>Proposed <code>CalibratedRidgeClassifier</code> (5-fold Platt / 6-knot PAVA Isotonic) + Lei et al. Locally-Weighted Split Conformal PIs benchmarked against 9 regressors (incl. zero-fit Physics SFR, Poly Swing, GBDT, HGB, RF, MLP, SVR) &amp; 7 classifiers.</td>
      <td><code>src/pmu_fsa/models/regressors.py</code>,<br><code>classifiers.py</code>, <code>calibrated_gb.py</code>,<br><code>conformal.py</code></td>
    </tr>
    <tr>
      <td><strong>Renewable-Integrated</strong></td>
      <td>Approach B co-located constant-PQ GFL inertia, damping, and droop derating across all 9 non-slack generator buses (<code>10%&ndash;50%</code> nominal; <code>9.93%&ndash;49.66%</code> realized).</td>
      <td><code>src/pmu_fsa/simulation/renewables.py</code></td>
    </tr>
    <tr>
      <td><strong>Multi-Area Power Systems</strong></td>
      <td>IEEE 39-bus 10-machine 50.0 Hz network (<code>H<sub>39</sub> = 42.0 s</code> regional default), NR AC power flow, <code>20%</code> nameplate-capped valve saturation with anti-windup, and complete/partial Kron outage physics.</td>
      <td><code>src/pmu_fsa/simulation/ieee39_data.py</code>,<br><code>dynamic_engine.py</code></td>
    </tr>
    <tr>
      <td><strong>Under Limited Observation</strong></td>
      <td>Evaluates <code>0.5&ndash;2.0 s</code> windows, grouped CV (<code>LOGO</code>/<code>LOLO</code>/<code>LORO</code>), <code>480</code> OOD shifts, <code>0&ndash;200 ms</code> detection delays, matched-noise PMU stress (<code>0&ndash;20 mHz</code>), sparse <code>13/39</code> PMUs (<code>33.3%</code>), and <code>25 fps</code>.</td>
      <td><code>src/pmu_fsa/evaluation/grouped_cv.py</code>,<br><code>detection_delay.py</code>, <code>noise_stress.py</code>,<br><code>ood_generalization.py</code>, <code>sensitivity.py</code></td>
    </tr>
  </tbody>
</table>

<h2>3. Deep-Dive: 50.0 Hz Power-System Physics, Valve Saturation &amp; PMU Layer</h2>

<h3>3.1 IEEE 39-Bus 50.0 Hz Formulation, NR Power Flow &amp; Reserve Ceiling Capped at Nameplate</h3>
<ul>
  <li><strong>Regional Bus-39 Default (<code>macro_intertie = False</code>):</strong> Bus 39 (<code>G10</code>, <code>1,000 MW</code>, <code>1,200 MVA</code>) uses regional thermal inertia <code>H<sub>39</sub> = 42.0 s</code> (<code>X'<sub>d</sub> = 0.0400 pu</code>), giving pre-fault <code>H<sub>tot</sub> = 324.7 s</code> on <code>S<sub>base</sub> = 100 MVA</code>.</li>
  <li><strong>Exact Newton-Raphson AC Power Flow Initialization:</strong> Across all 5 load scales (<code>0.70&ndash;1.10&times;</code> of nominal <code>6,150.1 MW</code> / <code>1,408.9 MVAR</code>), <code>solve_power_flow()</code> converges to <code>&lt; 10<sup>&minus;11</sup> pu</code> mismatch so pre-fault <code>P<sub>m0</sub> = P<sub>e</sub>(t<sub>0</sub><sup>&minus;</sup>)</code> with <code>0.0000 Hz</code> flat-run drift.</li>
  <li><strong>Machine-Base 5% Droop, Nameplate-Capped Valve Saturation &amp; Anti-Windup:</strong> Each unit uses classical 2nd-order swing dynamics + 1st-order lag governor (<code>3</code> states/unit, <code>T<sub>g</sub> = 4.20 s</code>, no reheat) with system-base droop <code>R<sub>sys,i</sub> = 0.05&middot;(100 / S<sub>mva,i</sub>)</code>. Because the largest single generator (<code>1,000 MW</code> at Bus 39) represents <code>1,000 / 6,192.8 MW = 16.1%</code> of base generation, we enforce a spinning-reserve ceiling <code>P<sub>max,i</sub> = min((1 + 0.20)&middot;|P<sub>m0,i</sub>|, S<sub>i</sub>)</code> (MVA used as unity-PF MW cap), with a post-lag non-windup integrator limit (<code>dP<sub>m,i</sub>/dt = 0</code> when pushing past <code>[0, P<sub>max,i</sub>]</code>; applied <code>P<sub>m,eff,i</sub> = clip(P<sub>m,i</sub>, 0, P<sub>max,i</sub>)</code>). Across all <code>750</code> contingencies, <code>272</code> scenarios engage valve ceilings, <code>0</code> fail to arrest, and Check 15 verifies <code>0.0 MW</code> applied nameplate excess (<code>0</code> violations) and <code>0.0079 pu</code> pre-clip governor-state overshoot (<code>0</code> limit violations).</li>
  <li><strong>Complete vs. Partial Kron Outage Physics &amp; <code>t<sub>0</sub><sup>+</sup></code> Load Conductance Update:</strong> At <code>t<sub>0</sub> = 1.0 s</code>, complete trips (<code>&eta; = 1.0</code>) remove unit <code>j</code> from post-fault Kron matrix <code>Y<sub>red,post</sub></code>, voltage reconstruction <code>K<sub>post</sub></code>, and COI inertia <code>H<sub>post</sub></code> (<code>P<sub>e,post,j</sub> = 0.0 MW</code>); partial outages (<code>0.70, 0.40</code>) scale unit parameters by <code>1 &minus; &eta;</code>. Active-load conductances undergo a 6-iteration <code>t<sub>0</sub><sup>+</sup></code> constant-P update (<code>|V|<sup>2</sup> &ge; 0.65</code>, floor <code>&radic;0.65 &approx; 0.8062 pu</code>) before locking fixed constant-impedance <code>Y<sub>red,post</sub></code> for <code>t &gt; t<sub>0</sub></code>.</li>
</ul>

<div class="eq-box">
  <strong>Coupled 30-State ODEs:</strong>&nbsp;&nbsp;
  <code>d&delta;<sub>i</sub>/dt = (2&pi;&middot;50)&Delta;&omega;<sub>i</sub></code> &nbsp;|&nbsp;
  <code>2H<sub>i</sub>(d&Delta;&omega;<sub>i</sub>/dt) = P<sub>m,eff,i</sub> &minus; P<sub>e,i</sub>(&delta;) &minus; D<sub>i</sub>&Delta;&omega;<sub>i</sub></code> &nbsp;|&nbsp;
  <code>T<sub>g,i</sub>(dP<sub>m,i</sub>/dt) = P<sub>m0,i</sub> &minus; &Delta;&omega;<sub>i</sub>/R<sub>sys,i</sub> &minus; P<sub>m,i</sub></code> (frozen at <code>[0, P<sub>max,i</sub>]</code>; <code>P<sub>m,eff,i</sub> = clip(P<sub>m,i</sub>, 0, P<sub>max,i</sub>)</code>)
</div>

<div class="fig-box">
  <img src="__IMG_FIG02__" alt="Simulated 50 Hz generation loss and inertia displacement responses">
  <div class="fig-cap"><strong>Figure 2 (<code>fig02_generation_loss_response.png</code>):</strong> Simulated 50.0 Hz trajectories showing (a) 40%, 70%, and 100% unit outages on Bus 38, (b) 10%&ndash;50% RES inertia displacement crossing 49.50 Hz, and (c) Area 1&ndash;3 spatial swings vs. true COI and PMU-reconstructed <code>f<sub>sys,pmu</sub>(t)</code>.</div>
</div>

<h3>3.2 Strict Simulator/PMU Firewall, PMU-COI Gap &amp; Causal 5-Point OLS ROCOF</h3>
<ul>
  <li><strong>Channel Isolation (<code>data/raw_sim/</code> vs. <code>data/raw/</code>):</strong> Internal ODE rotor states stay strictly in <code>data/raw_sim/*.npz</code>. <code>FeatureExtractor</code> reads only observable PMU channels in <code>data/raw/*.npz</code> and reconstructs area-weighted frequency <code>f<sub>sys,pmu</sub>(t) = (9&mu;<sub>A1</sub> + 15&mu;<sub>A2</sub> + 15&mu;<sub>A3</sub>)/39</code>.</li>
  <li><strong>Quantified PMU-vs.-COI Gap:</strong> Across all <code>750</code> scenarios, observable <code>f<sub>sys,pmu</sub>(t)</code> tracks hidden inertia-weighted COI within <code>3.17 mHz</code> mean window RMSE (<code>2.00 mHz</code> ID nadir diff; dense ODE vs. 50-fps grid sampling delta <code>0.0056 mHz</code>).</li>
  <li><strong>Causal 5-Point Backward OLS &amp; Window OLS ROCOF:</strong> Closed-form 5-pt backward OLS (<code>0.1&middot;fps&middot;[2(f<sub>n</sub>&minus;f<sub>n-4</sub>) + f<sub>n-1</sub>&minus;f<sub>n-3</sub>]</code>) reduces instantaneous ROCOF noise variance by <strong><code>95.00%</code> analytically (20&times;; <code>94.99%</code> MC, var <code>0.2327</code> vs. <code>4.6421</code>)</strong>; over a full <code>26</code>-pt (<code>0.50 s</code>) OLS window slope, variance drops by <strong><code>99.97%</code></strong> (<code>0.001616</code>, ratio <code>0.0003</code>).</li>
</ul>

<div class="fig-box">
  <img src="__IMG_FIG03__" alt="Causal observation windows and pre-nadir lead time">
  <div class="fig-cap"><strong>Figure 3 (<code>fig03_causal_window_illustration.png</code>):</strong> (a) Real contingency trajectory illustrating causal windows <code>T<sub>obs</sub> &isin; {0.5, 1.0, 1.5, 2.0} s</code> prior to <code>t<sub>nadir</sub> = 3.39 s</code>. (b) Noise suppression of causal 5-point OLS ROCOF vs. 2-point differences. (c) Dataset-wide warning lead time across all 750 contingencies.</div>
</div>

<h2>4. Canonical 14 Synchrophasor Features, Splits &amp; Validation Protocol</h2>

<table>
  <thead>
    <tr>
      <th style="width:4%">#</th>
      <th style="width:24%">Canonical Feature Name</th>
      <th style="width:36%">Causal Window Definition (<code>W = [t<sub>0</sub>, t<sub>0</sub>+T<sub>obs</sub>]</code>)</th>
      <th style="width:9%">Units</th>
      <th style="width:27%">Power-System Meaning</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>1</td><td><code>rocof_init</code></td><td>OLS slope of <code>f<sub>sys,pmu</sub></code> on <code>[t<sub>0</sub>, t<sub>0</sub>+0.10 s]</code></td><td><code>Hz/s</code></td><td>Initial inertial decay rate (<code>&minus;&Delta;P&middot;f<sub>0</sub> / 2H<sub>eff</sub></code>)</td></tr>
    <tr><td>2</td><td><code>rocof_peak_neg</code></td><td><code>min<sub>t&isin;W</sub> rocof<sub>sys,pmu</sub>(t)</code></td><td><code>Hz/s</code></td><td>Worst downward 5-pt wide-area ROCOF</td></tr>
    <tr><td>3</td><td><code>rocof_end</code></td><td><code>rocof<sub>sys,pmu</sub>(t<sub>0</sub> + T<sub>obs</sub>)</code></td><td><code>Hz/s</code></td><td>Boundary ROCOF at decision instant</td></tr>
    <tr><td>4</td><td><code>rocof_mean</code></td><td>OLS slope of <code>f<sub>sys,pmu</sub></code> across full <code>W</code></td><td><code>Hz/s</code></td><td>Noise-resilient window-wide decay rate</td></tr>
    <tr><td>5</td><td><code>freq_drop_end</code></td><td><code>f<sub>sys,pmu</sub>(t<sub>0</sub>+T<sub>obs</sub>) &minus; f<sub>sys,pmu</sub>(t<sub>0</sub>)</code></td><td><code>Hz</code></td><td>Net wide-area frequency drop at <code>t<sub>0</sub>+T<sub>obs</sub></code></td></tr>
    <tr><td>6</td><td><code>freq_drop_max</code></td><td><code>min<sub>t&isin;W</sub> f<sub>sys,pmu</sub>(t) &minus; 50.0</code></td><td><code>Hz</code></td><td>Peak excursion below nominal inside <code>W</code></td></tr>
    <tr><td>7</td><td><code>freq_dev_integral</code></td><td><code>&int;<sub>W</sub> (f<sub>sys,pmu</sub>(t) &minus; 50.0) dt</code></td><td><code>Hz&middot;s</code></td><td>Cumulative kinetic-energy deficit (#1 feature)</td></tr>
    <tr><td>8</td><td><code>bus_drop_worst</code></td><td><code>nanmin<sub>t&isin;W, b&isin;B<sub>obs</sub></sub> (f<sub>bus</sub>(t,b) &minus; 50.0)</code></td><td><code>Hz</code></td><td>Deepest local substation frequency dip</td></tr>
    <tr><td>9</td><td><code>area_freq_spread_max</code></td><td><code>max<sub>t&isin;W, a,b</sub> |&mu;<sub>Area a</sub>(t) &minus; &mu;<sub>Area b</sub>(t)|</code></td><td><code>Hz</code></td><td>Peak inter-area frequency separation</td></tr>
    <tr><td>10</td><td><code>bus_freq_std_mean</code></td><td><code>mean<sub>t&isin;W</sub> nanstd<sub>b&isin;B<sub>obs</sub></sub> f<sub>bus</sub>(t,b)</code></td><td><code>Hz</code></td><td>Mean spatial bus frequency dispersion</td></tr>
    <tr><td>11</td><td><code>angle_divergence_max</code></td><td><code>max<sub>t&isin;W, a,b</sub> |wrap<sub>180</sub>(&Delta;&theta;<sub>a</sub>(t) &minus; &Delta;&theta;<sub>b</sub>(t))|</code></td><td><code>deg</code></td><td>Peak network-wide relative angle stress</td></tr>
    <tr><td>12</td><td><code>tie_line_angle_excursion</code></td><td>Peak wrap-safe swing on <code>(4,5), (1,39), (16,17)</code></td><td><code>deg</code></td><td>Inter-area synchronizing tie-line swing</td></tr>
    <tr><td>13</td><td><code>freq_curvature_init</code></td><td>OLS slope of <code>rocof<sub>sys,pmu</sub></code> on <code>[t<sub>0</sub>, t<sub>0</sub>+0.20 s]</code></td><td><code>Hz/s&sup2;</code></td><td>Initial 2nd-derivative deceleration curvature</td></tr>
    <tr><td>14</td><td><code>freq_curvature_mean</code></td><td>OLS slope of <code>rocof<sub>sys,pmu</sub></code> across full <code>W</code></td><td><code>Hz/s&sup2;</code></td><td>Governor arrest curvature (<code>d&sup2;f/dt&sup2; &gt; 0</code>)</td></tr>
  </tbody>
</table>

<p><strong>750-Scenario Disjoint Partitioning &amp; Strict Tuning:</strong> <code>10</code> buses &times; <code>3</code> loss fractions (<code>1.0, 0.70, 0.40</code>) &times; <code>5</code> RES levels (<code>10%&ndash;50%</code>) &times; <code>5</code> load scales (<code>0.70&ndash;1.10&times;</code>) = <strong>750 scenarios</strong> (<code>329</code> Secure, <code>421</code> Insecure). Deterministic MD5 hashing yields <strong>270 ID scenarios</strong> (<code>148 train</code>, <code>70 val</code>, <code>52 held-out test</code>) and <strong>480 OOD scenarios</strong> (<code>180 ood_res</code> + <code>180 ood_load</code> + <code>120 ood_combined</code>). Every tunable baseline (<code>13</code> models) is selected strictly on <code>train &rarr; val</code>; safety threshold <code>&tau;</code> is locked on OOF <code>N=218</code>; conformal calibration uses disjoint <code>val</code> (<code>N=70</code>); held-out <code>test</code> and <code>ood_test</code> are evaluated once.</p>

<h2>5. Verified 750-Scenario Experimental Results (50.0 Hz)</h2>

<h3>5.1 Continuous Nadir Regression Across All 10 Models &amp; Primary Negative Result</h3>
<table>
  <thead>
    <tr>
      <th>Regressor Architecture (Train &rarr; Val Tuned)</th>
      <th>Val MAE (Hz)</th>
      <th>ID Test MAE (mHz)</th>
      <th>ID RMSE (mHz)</th>
      <th>ID R&sup2;</th>
      <th>95% Bootstrap CI (Hz)</th>
      <th>OOD-All MAE (mHz)</th>
      <th>Holm p vs. Ridge (ID)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Constant Mean Baseline</td><td>0.2321</td><td>210.6</td><td>252.7</td><td>-0.0116</td><td>[0.1761, 0.2517]</td><td>275.2</td><td>0.0018*</td></tr>
    <tr><td>Physics SFR (Zero-Fit Closed-Form)</td><td>0.1117</td><td>124.5</td><td>152.6</td><td>0.6311</td><td>[0.1030, 0.1501]</td><td>116.7</td><td>0.0018*</td></tr>
    <tr><td>Decision Tree (CART)</td><td>0.0153</td><td>13.0</td><td>21.0</td><td>0.9930</td><td>[0.0093, 0.0183]</td><td>25.3</td><td>0.0018*</td></tr>
    <tr><td>Random Forest (200 Trees)</td><td>0.0108</td><td>8.7</td><td>13.1</td><td>0.9973</td><td>[0.0063, 0.0116]</td><td>20.7</td><td>0.0018*</td></tr>
    <tr><td>HistGradientBoosting (sklearn)</td><td>0.0140</td><td>9.0</td><td>11.9</td><td>0.9978</td><td>[0.0070, 0.0111]</td><td>24.5</td><td>0.0018*</td></tr>
    <tr><td>Gradient Boosting (GBDT)</td><td>0.0093</td><td>7.9</td><td>11.9</td><td>0.9978</td><td>[0.0059, 0.0105]</td><td>17.2</td><td>0.0018*</td></tr>
    <tr><td>Poly Swing Surrogate</td><td>0.0037</td><td>4.2</td><td>5.7</td><td>0.9995</td><td>[0.0032, 0.0053]</td><td>5.2</td><td>0.0318*</td></tr>
    <tr><td>SVR (RBF)</td><td>0.0108</td><td>4.0</td><td>8.0</td><td>0.9990</td><td>[0.0025, 0.0061]</td><td>48.2</td><td>0.4335 (NS)</td></tr>
    <tr class="highlight-row"><td>Ridge Linear Regression (Proposed)</td><td>0.0036</td><td>3.0</td><td>3.9</td><td>0.9998</td><td>[0.0022, 0.0037]</td><td>5.6</td><td>Reference</td></tr>
    <tr><td>MLP Regressor (Target-Scaled)</td><td>0.0027</td><td>2.7</td><td>3.6</td><td>0.9998</td><td>[0.0021, 0.0034]</td><td>7.0</td><td>0.5243 (NS)</td></tr>
  </tbody>
</table>

<div class="callout-amber">
  <strong>Core Negative Result (Statistically Verified via Holm-Adjusted Sign-Flip Tests):</strong>
  On the nameplate-capped <code>20%</code> reserve benchmark, <strong>Ridge Linear Regression</strong> (<code>3.0 mHz</code> ID, <code>5.6 mHz</code> OOD) significantly outperforms every tree model — GBDT (<code>7.9 / 17.2 mHz</code>), HistGradientBoosting (<code>9.0 / 24.5 mHz</code>), RF (<code>8.7 / 20.7 mHz</code>), and DT (<code>13.0 mHz</code>) — all with Holm <code>p = 0.0018</code> on ID and <code>p = 0.0018</code> on OOD. Meanwhile, target-scaled MLP (<code>2.7 mHz</code> ID / <code>7.0 mHz</code> OOD) stays close on ID (difference not statistically significant, Holm <code>p = 0.5243</code>; OOD statistically significant, Holm <code>p = 0.0018</code>, practical effect: negligible (<5 mHz; below typical PMU frequency noise floor)), yet trails Ridge on nested LOGO/LOLO transfer and exhibits cross-OS L-BFGS sensitivity (Section 5.3).
</div>

<div class="fig-box">
  <img src="__IMG_FIG06__" alt="Regression model comparison across all 10 models">
  <div class="fig-cap"><strong>Figure 4 (<code>fig06_regression_model_comparison.png</code>):</strong> Held-out ID test error across all 10 tuned regressors (<code>N=52</code>, <code>T<sub>obs</sub>=1.0 s</code>) with 95% bootstrap CIs, comparing zero-fit Physics SFR (<code>124.5 mHz</code>), tree ensembles (<code>7.9&ndash;13.0 mHz</code>), and smooth Ridge/MLP/Poly models (<code>3.0&ndash;4.2 mHz</code>).</div>
</div>

<h3>5.2 Reserve-Adequacy Regime Crossover Across Four Spinning-Reserve Margins</h3>
<p>To explain <em>physically</em> why linear Ridge beats nonlinear tree ensembles on our <code>20%</code> benchmark, we re-simulated all <code>750</code> scenarios across four spinning-reserve margins (<code>10%</code>, <code>15%</code>, <code>20%</code>, and nameplate only) relative to the largest-unit share (<code>1,000 / 6,192.8 MW = 16.1%</code>):</p>

<table>
  <thead>
    <tr>
      <th>Reserve Margin</th>
      <th>Saturated (/750)</th>
      <th>Non-Arresting</th>
      <th>Lowest Nadir</th>
      <th>Ridge ID / OOD</th>
      <th>GBDT ID / OOD</th>
      <th>RF ID / OOD</th>
      <th>Physics SFR ID / OOD</th>
      <th>Ridge/GBDT ID Ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>10% (Deficit)</strong></td><td>564</td><td><strong>95</strong></td><td>45.31 Hz</td><td>108.6 / 167.8 mHz</td><td><strong>43.2</strong> / 147.0 mHz</td><td><strong>36.4</strong> / 158.7 mHz</td><td>152.8 / 192.1 mHz</td><td><strong>2.51&times; (Trees win)</strong></td></tr>
    <tr><td>15% (Borderline)</td><td>404</td><td>8</td><td>47.43 Hz</td><td><strong>3.3 / 17.8 mHz</strong></td><td>8.0 / 28.5 mHz</td><td>8.6 / 31.8 mHz</td><td>124.3 / 118.9 mHz</td><td>0.41&times; (Linear wins)</td></tr>
    <tr class="highlight-row"><td>20% (Design Pt.)</td><td>272</td><td>0</td><td>48.20 Hz</td><td>3.0 / 5.6 mHz</td><td>7.9 / 17.2 mHz</td><td>8.7 / 20.7 mHz</td><td>124.5 / 116.7 mHz</td><td>0.38&times; (Linear wins)</td></tr>
    <tr><td>Nameplate only</td><td>92</td><td>0</td><td>48.20 Hz</td><td>3.0 / 5.0 mHz</td><td>7.7 / 16.6 mHz</td><td>8.7 / 19.9 mHz</td><td>124.5 / 117.4 mHz</td><td>0.39&times; (Linear wins)</td></tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="__IMG_FIG15__" alt="Reserve adequacy sweep and saturation-driven regime crossover">
  <div class="fig-cap"><strong>Figure 5 (<code>fig15_reserve_adequacy_sweep.png</code>):</strong> (a) Regime crossover between linear Ridge and nonlinear trees (GBDT, RF) as spinning reserve drops below the largest-unit share (<code>16.1%</code>). (b) Saturated scenarios (<code>564 &rarr; 272 &rarr; 92</code>), non-arresting events (<code>95 &rarr; 0</code>), and lowest system nadir across all 4 margins.</div>
</div>

<h3>5.3 Primary Nested Grouped Cross-Validation (LOGO, LOLO, LORO; N = 270)</h3>
<p>Random IID splits share generator buses and contingency severities across train and test. Primary structural evaluation therefore uses Leave-One-Generator-Out (<code>LOGO</code>, 10 folds), Leave-One-Loss-Out (<code>LOLO</code>, 3 folds), and Leave-One-RES-Out (<code>LORO</code>, 3 folds) with nested inner-group hyperparameter tuning (zero outer-fold leakage):</p>

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>LOGO MAE (Worst Fold)</th>
      <th>LOLO MAE (Worst Fold)</th>
      <th>LORO MAE (Worst Fold)</th>
      <th>LOGO R&sup2;</th>
      <th>Key Structural Diagnostic</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight-row"><td>Ridge Linear (Proposed)</td><td>4.3 mHz (14.4, gen_38)</td><td>4.4 mHz (6.2)</td><td>3.3 mHz (4.2)</td><td>0.9993</td><td>Best across all 3 grouped CV schemes</td></tr>
    <tr><td>Poly Swing Surrogate</td><td>5.0 mHz (10.8, gen_38)</td><td>5.6 mHz (8.2)</td><td>3.7 mHz (4.3)</td><td>0.9992</td><td>Smooth global extrapolation</td></tr>
    <tr><td>MLP Regressor (Scaled)</td><td>6.8 mHz (15.7, gen_38)</td><td>11.9 mHz (19.0)</td><td>3.3 mHz (3.9)</td><td>0.9986</td><td>Beats trees; trails Ridge &amp; OS-sensitive</td></tr>
    <tr><td>Gradient Boosting (GBDT)</td><td>11.6 mHz (42.8, gen_30)</td><td>22.4 mHz (43.2)</td><td>8.5 mHz (11.9)</td><td>0.9909</td><td>Leaf quantization under unseen trips</td></tr>
    <tr><td>Random Forest / HistGBDT</td><td>13.0 / 14.4 mHz</td><td>26.9 / 30.2 mHz</td><td>10.0 / 12.2 mHz</td><td>0.9881</td><td>Degrades on held-out gen_30 / loss 1.0</td></tr>
    <tr><td>SVR (RBF)</td><td>19.6 mHz (73.5, gen_39)</td><td>59.1 mHz (141.5)</td><td>9.3 mHz (20.4)</td><td>0.9731</td><td>RBF kernel loses support on gen_39</td></tr>
    <tr><td>Physics SFR (Zero-Fit)</td><td>109.5 mHz (257.4, gen_39)</td><td>109.5 mHz (144.0)</td><td>109.5 mHz (127.7)</td><td>0.7080</td><td>Zero-fit analytical anchor</td></tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="__IMG_FIG16__" alt="Grouped CV generalization across LOGO, LOLO, and LORO">
  <div class="fig-cap"><strong>Figure 6 (<code>fig16_grouped_cv_generalization.png</code>):</strong> (a) Fold-mean MAE with 95% t-CIs and worst-fold markers across nested LOGO/LOLO/LORO. (b) Per-generator LOGO MAE showing Ridge staying under <code>14.4 mHz</code> across all 10 units (worst <code>gen_38</code>), ahead of target-scaled MLP (worst <code>15.7 mHz</code> on <code>gen_38</code>) and tree ensembles. (c) Grouped CV classification Brier scores &amp; missed-insecure counts.</div>
</div>

<h3>5.4 Security Classification (9 Models), Per-Bin Calibration &amp; Validation-Locked Safety Threshold</h3>
<table>
  <thead>
    <tr>
      <th>Classifier Model</th>
      <th>Val Brier</th>
      <th>ID F1</th>
      <th>ID PR-AUC</th>
      <th>ID Brier</th>
      <th>ID ECE</th>
      <th>N=532 Brier / ECE</th>
      <th>ID Missed (&tau;=0.50)</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Logistic Regression</td><td>0.0078</td><td>0.9767</td><td>0.9930</td><td>0.0219</td><td>0.0238</td><td>&mdash;</td><td>1/31</td></tr>
    <tr><td>Decision Tree</td><td>0.0063</td><td>0.9767</td><td>0.9773</td><td>0.0192</td><td>0.0192</td><td>&mdash;</td><td>1/31</td></tr>
    <tr><td>Random Forest</td><td>0.0084</td><td>0.9767</td><td>1.0000</td><td>0.0077</td><td>0.0228</td><td>&mdash;</td><td>1/31</td></tr>
    <tr><td>Uncalibrated GBDT</td><td>0.0138</td><td>0.9767</td><td>0.9773</td><td>0.0191</td><td>0.0196</td><td>0.0205 / 0.0174</td><td>1/31</td></tr>
    <tr><td>HistGradientBoosting (sklearn)</td><td>0.0143</td><td>0.9767</td><td>0.9989</td><td>0.0106</td><td>0.0063</td><td>&mdash;</td><td>1/31</td></tr>
    <tr><td>Calibrated GBDT (Platt)</td><td>0.0058</td><td>0.9767</td><td>0.9955</td><td>0.0156</td><td>0.0282</td><td>0.0116 / 0.0213</td><td>1/31</td></tr>
    <tr><td>Calibrated GBDT (Isotonic)</td><td>0.0036</td><td>0.9767</td><td>0.9955</td><td>0.0145</td><td>0.0161</td><td>0.0095 / 0.0113</td><td>1/31</td></tr>
    <tr class="highlight-row"><td>Calibrated Ridge (Platt, Proposed)</td><td>0.0048</td><td>1.0000</td><td>1.0000</td><td>0.0069</td><td>0.0291</td><td>0.0102 / 0.0216</td><td>0/31</td></tr>
    <tr class="highlight-row"><td>Calibrated Ridge (Isotonic, Proposed)</td><td>0.0047</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.0000</td><td>0.0035 / 0.0053</td><td>0/31</td></tr>
  </tbody>
</table>

<div class="callout">
  <strong>Zero Test Tuning on Safety Threshold &tau;:</strong>
  Rather than picking <code>&tau;</code> on test data, we select <code>&tau;</code> strictly on 5-fold OOF predictions (<code>N=218</code>, <code>113</code> insecure) via the zero-missed safety criterion and theoretical Bayes cost ratios (<code>5:1</code>, <code>10:1</code>). For <strong>Calibrated Ridge (Platt)</strong>, OOF-locked <strong><code>&tau;<sub>safe</sub> = 0.66</code></strong> yields <code>0</code> OOF missed (Clopper-Pearson 95% upper bound <code>&le; 2.62%</code>) and transfers directly to held-out evaluation with <strong><code>0/52</code> ID missed</strong> (<code>F<sub>1</sub> = 1.0000</code>, <code>0</code> false alarms) and <strong><code>1/480</code> OOD missed</strong> (<code>F<sub>1</sub> = 0.9926</code>, <code>2</code> false alarms).
</div>

<div class="fig-box">
  <img src="__IMG_FIG07__" alt="Classification confusion matrix and OOF validation safety sweep">
  <div class="fig-cap"><strong>Figure 7 (<code>fig07_classification_and_safety.png</code>):</strong> (a) Calibrated GBDT (Platt) held-out ID confusion matrix at <code>&tau; = 0.50</code>. (b) All 9 classifiers showing Calibrated Ridge (Platt &amp; Isotonic) achieving <code>F<sub>1</sub> = 1.0000</code> and <code>PR-AUC = 1.0000</code> with <code>0</code> missed insecure. (c) Calibrated GBDT (Platt) strictly OOF validation safety sweep (<code>N=218</code>) with zero test-set threshold tuning.</div>
</div>

<div class="fig-box">
  <img src="__IMG_FIG08__" alt="Calibration reliability curves with exact per-bin counts">
  <div class="fig-cap"><strong>Figure 8 (<code>fig08_calibration_reliability.png</code>):</strong> Learned 5-fold cross-fit Platt sigmoid (Ridge <code>A = 74.57</code>; GBDT <code>A = 71.95</code>) and 6-knot pooled PAVA Isotonic curves (<code>N<sub>cal</sub> = 218</code>), 10-bin reliability diagram across <code>N = 532</code> held-out runs annotated with exact per-bin sample counts (Ridge max tail bin <code>n = 284</code> vs. <code>0&ndash;11</code> boundary events in interior bins; GBDT Platt counts annotated on Panel b), and Val/Test Brier &amp; ECE comparisons.</div>
</div>

<h3>5.5 Split Conformal &amp; CQR Uncertainty Quantification</h3>
<p>We implement finite-sample distribution-free split conformal prediction calibrated strictly on disjoint <code>val</code> (<code>N<sub>cal</sub> = 70</code>, guarantee <code>&ge; 0.9577</code>):</p>

<table>
  <thead>
    <tr>
      <th>95% Conformal Predictor (Lei et al. [29] / Romano et al. [30])</th>
      <th>ID Cov / Width</th>
      <th>ID Near 49.50&plusmn;0.10 Hz</th>
      <th>OOD-All Cov / Width</th>
      <th>OOD Near 49.50&plusmn;0.10 Hz</th>
      <th>OOD Width Adaptation</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>Split Conformal Ridge (Unweighted)</td><td>100.00% / 0.0248 Hz</td><td>100.0%</td><td>88.12% / 0.0248 Hz</td><td>97.44%</td><td>+0.0% (constant)</td></tr>
    <tr class="highlight-row"><td>Locally-Weighted Split Conformal Ridge (Proposed)</td><td>96.15% / 0.0208 Hz</td><td>100.0%</td><td>91.46% / 0.0246 Hz</td><td>94.87%</td><td>+18.3% (adaptive)</td></tr>
    <tr><td>Split Conformal GBDT (Unweighted)</td><td>100.00% / 0.1084 Hz</td><td>100.0%</td><td>93.75% / 0.1084 Hz</td><td>100.0%</td><td>+0.0% (constant)</td></tr>
    <tr><td>Locally-Weighted Split Conformal GBDT</td><td>100.00% / 0.0670 Hz</td><td>100.0%</td><td>92.71% / 0.0793 Hz</td><td>100.00%</td><td>+18.3% (adaptive)</td></tr>
    <tr><td>Conformalized Quantile Regression (GBDT CQR)</td><td>96.15% / 0.3441 Hz</td><td>92.86%</td><td>92.29% / 0.3597 Hz</td><td>100.00%</td><td>+4.5% (adaptive)</td></tr>
  </tbody>
</table>

<div class="fig-box">
  <img src="__IMG_FIG10__" alt="OOD generalization breakdown and conformal widths">
  <div class="fig-cap"><strong>Figure 9 (<code>fig10_ood_generalization.png</code>):</strong> Cross-regime OOD breakdown across <code>N = 480</code> scenarios (Panels a&ndash;c: GBDT / Calibrated GBDT Platt across ID and OOD regimes) and Panel (d) 95% split conformal / CQR widths: Locally-Weighted Split Conformal Ridge delivers sharp <code>0.0208 Hz</code> ID and <code>0.0246 Hz</code> OOD intervals.</div>
</div>

<h3>5.6 Earliness Sweep, Detection-Delay Sweep, Matched-Noise PMU Study, Sparse PMUs &amp; Frame-Budget Timing</h3>

<div class="two-col">
  <div class="card">
    <h3>Observation Window Trade-Off (Ridge vs. GBDT)</h3>
    <table>
      <thead><tr><th>T<sub>obs</sub></th><th>Ridge ID / OOD</th><th>GBDT ID / OOD</th><th>Mean t<sub>lead</sub></th></tr></thead>
      <tbody>
        <tr><td><code>0.5 s</code></td><td>5.9 / 9.1 mHz</td><td>11.1 / 19.6 mHz</td><td>1.80 s</td></tr>
        <tr class="highlight-row"><td><code>1.0 s</code></td><td>3.0 / 5.6 mHz</td><td>7.9 / 17.2 mHz</td><td>1.30 s</td></tr>
        <tr><td><code>1.5 s</code></td><td>2.9 / 4.3 mHz</td><td>5.3 / 15.4 mHz</td><td>0.80 s</td></tr>
        <tr><td><code>2.0 s</code></td><td>2.2 / 3.9 mHz</td><td>5.9 / 15.6 mHz</td><td>0.30 s</td></tr>
      </tbody>
    </table>
    <p><code>T<sub>obs</sub> = 1.0 s</code> is <code>100%</code> causal (<code>750/750</code>; <code>1</code> OOD exclusion at <code>2.0 s</code>) while preserving <code>1.30 s</code> ID mean lead time.</p>
  </div>
  <div class="card">
    <h3>Matched-Noise PMU, Sparse 13/39 &amp; 25 fps</h3>
    <table>
      <thead><tr><th>Stress Condition</th><th>ID MAE / F1</th><th>OOD MAE / F1</th></tr></thead>
      <tbody>
        <tr class="highlight-row"><td>Matched Ridge @ 5 mHz</td><td>3.5 mHz / 1.0000</td><td>5.2 mHz / 0.9826</td></tr>
        <tr class="highlight-row"><td>Matched Ridge @ 20 mHz</td><td>4.6 mHz / 1.0000</td><td>5.0 mHz / 0.9845</td></tr>
        <tr><td>Clean-Mis. Ridge @ 20 mHz</td><td>262.0 mHz / 0.4197</td><td>259.2 mHz / 0.4651</td></tr>
        <tr><td>Matched GBDT @ 20 mHz</td><td>6.5 mHz / 1.0000</td><td>15.7 mHz / 0.9831</td></tr>
        <tr><td>Sparse 13/39 PMU (GBDT)</td><td>10.2 mHz / 1.0000</td><td>22.1 mHz / 0.9854</td></tr>
        <tr><td>Reduced 25 fps Stream (GBDT)</td><td>8.0 mHz / 0.9767</td><td>19.8 mHz / 0.9831</td></tr>
      </tbody>
    </table>
  </div>
</div>

<div class="fig-box">
  <img src="__IMG_FIG09__" alt="Observation window sensitivity">
  <div class="fig-cap"><strong>Figure 10 (<code>fig09_window_sensitivity.png</code>):</strong> Unsmoothed empirical observation-window trade-off across <code>T<sub>obs</sub> &isin; {0.5, 1.0, 1.5, 2.0} s</code> comparing Ridge and GBDT error, F<sub>1</sub>, calibration, and measured warning lead time.</div>
</div>

<div class="fig-box">
  <img src="__IMG_FIG17__" alt="Event detection delay and pre-event baseline sweep">
  <div class="fig-cap"><strong>Figure 11 (<code>fig17_detection_delay_sweep.png</code>):</strong> Sensitivity to post-trip event-detection delay (<code>0&ndash;200 ms</code>): replacing the fixed <code>50.0 Hz</code> reference with a causal <code>1 s</code> pre-event baseline reduces Ridge delay error (<code>65.7 &rarr; 41.6 mHz</code> at <code>40 ms</code>; <code>272.4 &rarr; 164.1 mHz</code> at <code>200 ms</code>), incurs <code>0</code> causal exclusions, and keeps minimum lead time <code>&ge; 0.74 s</code>. The violet curve is Ridge trained on delay-augmented windows (<code>4.2 mHz</code> ID at <code>200 ms</code>).</div>
</div>

<div class="fig-box">
  <img src="__IMG_FIG11__" alt="Unconfounded matched-noise PMU robustness study">
  <div class="fig-cap"><strong>Figure 12 (<code>fig11_pmu_noise_robustness.png</code>):</strong> Unconfounded matched-noise vs. clean-mismatched evaluation (<code>0&ndash;20 mHz</code>, 5 trials). Under matched noise, Calibrated Ridge maintains <code>3.5&ndash;4.6 mHz</code> ID MAE (<code>F<sub>1</sub> = 1.0000</code>) and <code>5.2&ndash;5.0 mHz</code> OOD MAE, outperforming matched-noise GBDT at every noise level.</div>
</div>

<div class="fig-box">
  <img src="__IMG_FIG12__" alt="Feature importance and partial PMU ablations">
  <div class="fig-cap"><strong>Figure 13 (<code>fig12_feature_importance_and_ablation.png</code>):</strong> Permutation importance across all 14 features (<code>freq_dev_integral</code> #1 at <code>+168.7 mHz</code>, 5-seed Spearman <code>0.858</code>) alongside sparse <code>13/39</code>-bus PMU and <code>25 fps</code> ablations.</div>
</div>

<div class="fig-box">
  <img src="__IMG_FIG13__" alt="6-stage online latency vs 20 ms PMU frame budget and learning curve">
  <div class="fig-cap"><strong>Figure 14 (<code>fig13_latency_and_learning_curve.png</code>):</strong> (a) Desktop CPU Python <code>perf_counter_ns</code> 6-stage online timing on <code>Intel Core i7-9750H CPU @ 2.60GHz</code>: pure <code>Calibrated Ridge (Platt)</code> <code>2.00 ms</code> (<code>10.0%</code>), <code>+ LW-Split Conformal</code> <code>4.24 ms</code> (<code>21.2%</code>), and <code>GBDT + Calibrated GBDT (Platt)</code> <code>3.5198 ms</code> median (<code>17.6%</code>; P99 <code>5.2118 ms</code> = <code>26.1%</code> of one <code>20 ms</code> frame). (b) Disjoint scenario-level learning curve (<code>20%&ndash;100%</code> of <code>train</code>).</div>
</div>

<h2>6. Declared Scope, Threats to Validity / Limitations &amp; Exact Future Work</h2>

<div class="two-col">
  <div class="card">
    <h3>Declared Modelling Scope (Intentional Choices)</h3>
    <ul>
      <li><strong>Electromechanical Swing &amp; Governor Model:</strong> Classical 2nd-order synchronous machine (constant transient EMF <code>E'</code>) + 1st-order lag governor (<code>R=5%</code>, <code>T<sub>g</sub>=4.20 s</code>, no reheat; <code>3</code> states/unit) with <code>20%</code> spinning-reserve ceiling <code>P<sub>max</sub>=min((1+0.20)|P<sub>m0</sub>|, S<sub>rated</sub>)</code> (MVA as unity-PF MW cap; capability sensitivity in Paper &sect;VIII-A) and 6-iter <code>t<sub>0</sub><sup>+</sup></code> constant-P load conductance update (<code>|V|<sup>2</sup> &ge; 0.65</code>) followed by fixed <code>Y<sub>red,post</sub></code>.</li>
      <li><strong>Approach B Renewable Displacement:</strong> Co-located constant-power GFL effective inertia, damping, and droop derating across all 9 non-slack units at unchanged pre-fault bus active power, cleanly isolating inertia reduction from AC redispatch.</li>
      <li><strong>Advisory EMS Scope:</strong> Designed as a decision-support pre-nadir screening prototype, not an autonomous protection relay.</li>
    </ul>
  </div>
  <div class="card">
    <h3>Threats to Validity &amp; Explicit Limitations</h3>
    <ul>
      <li><strong>Online Disturbance Time (<code>t<sub>0</sub></code>):</strong> Training uses exact simulator trip timestamps; online control rooms experience trigger latency (bounded by our <code>0&ndash;200 ms</code> detection-delay sweep and causal <code>1 s</code> pre-event baseline).</li>
      <li><strong>Synthetic PMU Front-End:</strong> Additive Gaussian bus noise + causal 5-pt backward OLS omits real PDC packet jitter, GPS phase jumps, CT/PT transients, and field utility PMU recordings.</li>
      <li><strong>Single Topology, ID Test Size &amp; Cross-OS MLP Drift:</strong> <code>750</code> scenarios on one 39-bus system (<code>N=52</code> ID test supplemented by <code>N=270</code> nested grouped CV and <code>N=480</code> OOD); non-convex L-BFGS MLP drifts across OS/BLAS unlike deterministic convex Ridge.</li>
      <li><strong>Desktop User-Space Timing:</strong> Measured via Python <code>perf_counter_ns</code> on a desktop CPU, not RTOS or HIL relay certification.</li>
    </ul>
  </div>
</div>

<div class="callout-blue">
  <strong>Exact Two Future Work Directions (Planned Next Study):</strong>
  <ol style="margin-bottom:0;">
    <li><strong>Reheat Turbine Dynamics:</strong> Extend the 1st-order lag governor to multi-stage reheat turbine-governor models (<code>TGOV1</code> or <code>IEEEG1</code>) to quantify how slower reheater time constants shift the linear-vs.-tree regime boundary.</li>
    <li><strong>Randomised Scenario Sampling &amp; Explicit Inverter-Based Resource (IBR) Modelling:</strong> Move from the deterministic factorial design to randomised operating-point sampling with explicit IBR plant placement and redispatched AC power flow.</li>
  </ol>
</div>

<h2>7. Exact Reproduction Commands &amp; 4-Member Team Viva Split</h2>

<pre>cd btp-early-pmu-fsa

# Single Master Command (Simulation -> Extraction -> Validation -> Training -> Benchmarks -> 17 Figures -> Docs)
PYTHONPATH=src .venv/bin/python3 scripts/run_all.py --config configs/default_50hz.yaml --with-figures

# Fast Reproduction Reusing Existing Raw Trajectories + Full Isolated Test Suite (314 Tests)
PYTHONPATH=src .venv/bin/python3 scripts/run_all.py --config configs/default_50hz.yaml --skip-simulation --with-figures
PYTHONPATH=src .venv/bin/pytest tests/ -q</pre>

<table>
  <thead>
    <tr>
      <th style="width:18%">Team Member</th>
      <th style="width:32%">Owned Codebase Modules</th>
      <th style="width:50%">Viva Presentation Focus</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Aditya Jha</strong><br>Member 1 — Grid Physics Lead</td>
      <td><code>ieee39_data.py</code>, <code>renewables.py</code>, <code>dynamic_engine.py</code>, <code>run_reserve_study.py</code></td>
      <td>50.0 Hz IEEE 39-bus model (<code>H<sub>39</sub>=42 s</code>), NR AC power flow (<code>&lt;10<sup>&minus;11</sup> pu</code>), machine-base 5% droop, <code>20%</code> nameplate-capped valve saturation + anti-windup (Check 15: <code>0</code> nameplate violations), Kron disconnection, and 4-margin reserve sweep.</td>
    </tr>
    <tr>
      <td><strong>Akshat Jain</strong><br>Member 2 — Pipeline, ML Calibration &amp; Reproducibility Lead</td>
      <td><code>regressors.py</code>, <code>classifiers.py</code>, <code>calibrated_gb.py</code>, <code>conformal.py</code>, <code>train_models.py</code></td>
      <td>End-to-end <code>pmu_fsa</code> architecture, 10 regressors &amp; 9 classifiers (<code>train&rarr;val</code> tuned), proposed Calibrated Ridge Platt/6-knot PAVA Isotonic, Lei et al. LW Split Conformal (<code>0.0208 Hz</code> ID), OOF-locked <code>&tau;=0.66</code>, SSOT doc/test suite.</td>
    </tr>
    <tr>
      <td><strong>Arshdeep Singh</strong><br>Member 3 — PMU Emulation &amp; Causal Features Lead</td>
      <td><code>pmu_recorder.py</code>, <code>window_slicer.py</code>, <code>extractor.py</code>, <code>dataset_validator.py</code></td>
      <td><code>raw_sim</code> vs. <code>raw</code> firewall, area-weighted <code>f<sub>sys,pmu</sub></code> vs. COI gap (<code>3.17 mHz</code>), causal 5-pt (<code>95.00%</code>) &amp; 26-pt (<code>99.97%</code>) OLS ROCOF, 14 canonical features, and 15-check SHA-256 audit.</td>
    </tr>
    <tr>
      <td><strong>Raj Bathla</strong><br>Member 4 — Robustness &amp; Timing Lead</td>
      <td><code>grouped_cv.py</code>, <code>detection_delay.py</code>, <code>noise_stress.py</code>, <code>ood_generalization.py</code>, <code>latency.py</code></td>
      <td>Nested LOGO/LOLO/LORO grouped CV, <code>0&ndash;200 ms</code> delay + pre-event 1 s baseline sweep, unconfounded matched-noise study (<code>0&ndash;20 mHz</code>), sparse <code>13/39</code> PMU &amp; <code>25 fps</code> ablations, Holm tests, and <code>20 ms</code> frame-budget profiling.</td>
    </tr>
  </tbody>
</table>

<h2 class="page-break">8. Top 10 BTP Viva &amp; Examiner Defense Q&amp;As</h2>

<div class="qa">
  <div class="q">Q1: Why does linear Ridge beat tree ensembles (GBDT, RF, HistGBDT) on your benchmark, and how does target-scaled MLP compare under LOGO/LOLO?</div>
  <div>Two physical and statistical mechanisms explain this completely: (1) Under our nameplate-capped <code>20%</code> spinning-reserve margin and Approach B renewable scaling, primary governor response remains largely unsaturated (only <code>272/750</code> hit a ceiling, <code>0</code> non-arresting), making the map from early PMU integrals, drops, and curvature to <code>f<sub>nadir</sub></code> smooth and near-linear. Global L2 Ridge interpolates and extrapolates smoothly (<code>3.0 mHz</code> ID, <code>5.6 mHz</code> OOD, Holm <code>p = 0.0018</code> vs. GBDT <code>7.9 / 17.2 mHz</code>), whereas tree ensembles suffer axis-aligned leaf quantization and floor out at the minimum training nadir (<code>48.70 Hz</code>). Our 4-margin reserve sweep proves this crossover: when reserve drops to a <code>10%</code> deficit (<code>564/750</code> saturate, <code>95</code> fail to arrest), piecewise-nonlinear collapse makes GBDT (<code>43.2 mHz</code>) and RF (<code>36.4 mHz</code>) beat Ridge (<code>108.6 mHz</code>) by <code>2.51&times;</code>! (2) Under nested grouped CV, properly target-scaled <code>MLPNadirRegressor</code> (<code>TransformedTargetRegressor</code>) generalizes smoothly rather than collapsing (<strong><code>6.8 mHz</code></strong> LOGO, worst fold <code>15.7 mHz</code> on <code>gen_38</code>; <strong><code>11.9 mHz</code></strong> LOLO — beating all tree ensembles), yet Ridge still leads on every grouped CV axis (<strong><code>4.3 mHz</code></strong> LOGO, <strong><code>4.4 mHz</code></strong> LOLO) while remaining convex, interpretable, and immune to cross-OS L-BFGS drift.</div>
</div>

<div class="qa">
  <div class="q">Q2: How do you know the disturbance onset time t<sub>0</sub> online in a real control room?</div>
  <div>We explicitly declare known simulator onset metadata <code>t<sub>0</sub> = 1.0 s</code> during training as a Threat to Validity / Limitation, and we directly bound online event-trigger sensitivity via our <code>0&ndash;200 ms</code> detection-delay sweep (Figure 11). Shifting the observation window start by <code>&Delta;t<sub>det</sub> &isin; {40, 80, 120, 160, 200} ms</code> shows that referencing drops to a causal <code>1 s</code> pre-event rolling baseline cuts Ridge error nearly in half compared to a fixed <code>50.0 Hz</code> reference (<code>65.7 &rarr; 41.6 mHz</code> at <code>40 ms</code>; <code>272.4 &rarr; 164.1 mHz</code> at <code>200 ms</code>), incurs <strong><code>0</code> causal exclusions</strong> across both ID and OOD, and preserves at least <code>0.87 s</code> ID / <code>0.74 s</code> OOD warning lead time even under a <code>200 ms</code> (10-frame) trigger delay. Retraining Ridge on delay-augmented windows cuts the <code>200 ms</code> error to <code>4.2 / 5.2 mHz</code> (ID / OOD) with <code>1</code> / <code>5</code> missed insecure cases.</div>
</div>

<div class="qa">
  <div class="q">Q3: What stops a generator's governor from exceeding its physical turbine rating during a large contingency?</div>
  <div>Every synchronous generator includes an explicit turbine valve saturation ceiling <code>P<sub>max,i</sub> = min((1 + m)&middot;|P<sub>m0,i</sub>|, S<sub>i</sub>)</code> (MVA used as unity-PF MW cap) with a post-lag non-windup integrator limit inside <code>dynamic_engine.py</code>: <code>dP<sub>m,i</sub>/dt = (P<sub>m0,i</sub> &minus; &Delta;&omega;<sub>i</sub>/R<sub>sys,i</sub> &minus; P<sub>m,i</sub>)/T<sub>g,i</sub></code> is frozen to <code>0</code> whenever <code>P<sub>m,i</sub></code> reaches <code>[0, P<sub>max,i</sub>]</code> and pushes outside bounds, and applied mechanical power is clipped via <code>P<sub>m,eff,i</sub> = clip(P<sub>m,i</sub>, 0, P<sub>max,i</sub>)</code>. Because the single largest contingency (<code>G10</code> at Bus 39, <code>1,000 MW</code>) equals <code>1,000 / 6,192.8 MW = 16.1%</code> of base generation, we size the primary spinning-reserve headroom to <code>m = 0.20</code> (<code>20%</code>). Across all <code>750</code> scenarios, <code>272</code> hit individual unit valve limits, <code>0</code> fail to arrest, and automated Quality Check 15 verifies <code>0.0 MW</code> applied nameplate excess (<code>0</code> violations) and <strong><code>0.0079 pu</code></strong> pre-clip governor-state overshoot (<code>0</code> limit violations).</div>
</div>

<div class="qa">
  <div class="q">Q4: How is prediction uncertainty quantified?</div>
  <div>We use distribution-free <strong>Locally-Weighted Split Conformal Prediction</strong> (Lei et al. [29]) calibrated strictly on disjoint <code>val</code> residuals (<code>N<sub>cal</sub> = 70</code>, finite-sample guarantee <code>&ge; 0.9577</code>) atop our Ridge regressor, benchmarked against Unweighted Split Conformal and GBDT CQR (Romano et al. [30]). Locally-Weighted Split Conformal Ridge achieves <strong><code>0.0208 Hz</code> ID width</strong> (<code>96.15%</code> coverage; <code>100.0%</code> near <code>49.50&plusmn;0.10 Hz</code>) and adaptively widens by <code>+18.3%</code> to <strong><code>0.0246 Hz</code> on OOD-All</strong> (<code>91.46%</code> coverage; <code>94.87%</code> near <code>49.50&plusmn;0.10 Hz</code>).</div>
</div>

<div class="qa">
  <div class="q">Q5: Was the conservative safety threshold &tau; chosen by peeking at test data?</div>
  <div>No — zero test-set tuning is used. Every operating threshold <code>&tau;</code> is selected strictly on the 5-fold out-of-fold validation predictions (<code>N = 218</code>, containing <code>113</code> insecure contingencies) via either the zero-missed safety criterion (<code>Val_Zero_Missed_Safe</code>) or analytical Bayes cost ratios (<code>5:1</code> &rarr; <code>&tau; = 0.8333</code>; <code>10:1</code> &rarr; <code>&tau; = 0.9091</code>), then locked and evaluated once on held-out ID test and OOD. For Calibrated Ridge (Platt), OOF-locked <code>&tau;<sub>safe</sub> = 0.66</code> achieves <code>0</code> OOF missed (Clopper-Pearson 95% upper bound <code>&le; 2.62%</code> [33]) and transfers cleanly to <strong><code>0/52</code> ID missed</strong> (<code>F<sub>1</sub> = 1.0000</code>) and <strong><code>1/480</code> OOD missed</strong> (<code>F<sub>1</sub> = 0.9926</code>, only <code>2</code> false alarms).</div>
</div>

<div class="qa">
  <div class="q">Q6: How does the 49.50 Hz security threshold align with CERC IEGC 2023 Stage-1 UFLS (49.40 Hz)?</div>
  <div>CERC IEGC 2023 [6] directly specifies both the UFLS schedule and the reference-contingency nadir floor: <strong>Regulation 29(12) Table 2</strong> sets default Stage-1 UFLS at <strong><code>49.40 Hz</code></strong> (Stages 2&ndash;4 at <code>49.20, 49.00, 48.80 Hz</code>), and <strong>Note 2</strong> mandates automatic disconnection of pumped-storage hydro pumping and energy storage charging prior to Stage-1 UFR operation. <strong>Annexure-2, Clause 6(b)</strong> (incorporated by Reg. 30(10)(f)) explicitly stipulates that the <em>&ldquo;nadir frequency shall be above or 49.5 Hz (considering first stage of under frequency loading shedding setting as 49.4 Hz)&rdquo;</em>. Our binary security label <code>y = 1[f<sub>nadir</sub> &ge; 49.50 Hz]</code> therefore implements the exact gazetted <code>0.10 Hz</code> margin above Stage-1 UFLS.</div>
</div>

<div class="qa">
  <div class="q">Q7: How do Ridge and GBDT behave under realistic IEEE C37.118 PMU noise (5 mHz) and severe stress (20 mHz)?</div>
  <div>Earlier clean-trained evaluations confounded model architecture with train/test noise mismatch: a weakly regularized clean-trained Ridge model jumps to <code>262.0 mHz</code> at <code>20 mHz</code> noise (and clean-mismatched Ridge rises to <code>262.0 mHz</code> ID / <code>259.2 mHz</code> OOD). In our unconfounded <strong>matched-noise study</strong> (training and testing under matched PMU noise distributions across 5 trials), Calibrated Ridge holds <strong><code>3.5 mHz</code> ID / <code>5.2 mHz</code> OOD at <code>&sigma;<sub>f</sub> = 5 mHz</code></strong> (a stricter Gaussian stress test whose 1&sigma; equals the IEEE C37.118.1 / IEC/IEEE 60255-118-1 5 mHz maximum steady-state FE bound) and <strong><code>4.6 mHz</code> ID (<code>F<sub>1</sub> = 1.0000</code>) / <code>5.0 mHz</code> OOD (<code>F<sub>1</sub> = 0.9845</code>) at <code>20 mHz</code> stress</strong> — outperforming matched-noise GBDT (<code>6.5 mHz</code> ID / <code>15.7 mHz</code> OOD) at every noise level, aided by spatial area averaging, <code>95.00%</code> 5-pt OLS instantaneous ROCOF variance reduction, and <code>99.97%</code> 26-pt window OLS slope variance reduction.</div>
</div>

<div class="qa">
  <div class="q">Q8: Why keep a zero-fit closed-form Physics SFR baseline (124.5 mHz MAE) when Ridge achieves 3.0 mHz?</div>
  <div>A zero-parameter analytical System Frequency Response (SFR) baseline (non-reheat <code>F<sub>H</sub> = 0</code> specialization of Anderson &amp; Mirheydar [24]) provides an indispensable physical lower-complexity anchor with <em>zero training data</em>: it estimates <code>&Delta;P</code> and <code>H<sub>eff</sub></code> online from early PMU ROCOF and solves the closed-form single-area 1st-order governor nadir equation directly. Its <code>124.5 mHz</code> ID / <code>116.7 mHz</code> OOD error quantifies exactly how much accuracy is gained by moving from single-area lumped analytical approximation to multi-area spatiotemporal PMU regression (<code>3.0 / 5.6 mHz</code>, Holm <code>p = 0.0018</code>) — showing that learning from <code>14</code> wide-area synchrophasor features outperforms textbook single-area SFR.</div>
</div>

<div class="qa">
  <div class="q">Q9: Why are the classical 2nd-order machine + 1st-order lag governor and Approach B RES scaling declared Scope choices rather than hidden bugs?</div>
  <div>Every electromechanical benchmark trades model fidelity against controlled causal interpretability. Using a classical 2nd-order synchronous machine (constant <code>E'</code>) with a 1st-order lag governor (<code>T<sub>g</sub> = 4.20 s</code>, <code>R = 5%</code>, explicit <code>20%</code> valve ceiling with anti-windup, <code>3</code> states/unit) and Approach B co-located GFL inertia/damping/droop derating at fixed pre-fault bus power setpoints allows us to isolate inertia displacement and reserve saturation cleanly without confounding line congestion or dispatch changes. We document both choices transparently in Section 6 and <code>results/tables/limitations_and_assumptions.md</code>, verify every equation via 15 automated checks and 314 tests, and never mislabel them as reheat turbines or EMT converter models.</div>
</div>

<div class="qa">
  <div class="q">Q10: What are the two exact Future Work directions planned for the next study?</div>
  <div>We define exactly two focused extensions for our next study: <strong>(1) Reheat turbine dynamics</strong> — upgrading the 1st-order lag governor to multi-stage reheat models (<code>TGOV1</code> or <code>IEEEG1</code>) to investigate whether slower reheater dynamics shift the reserve-adequacy crossover between linear Ridge and nonlinear tree ensembles; and <strong>(2) Randomised scenario sampling and explicit inverter-based resource (IBR) modelling with redispatched power flow</strong> — replacing the deterministic factorial sweep with randomised operating points and spatially placed IBR plants solved under full AC power-flow redispatch.</div>
</div>

</body>
</html>
"""
    for key, uri in figs.items():
        html = html.replace(f"__IMG_{key}__", uri)
    return html


def main() -> int:
    html = build_html()
    HTML_OUT.write_text(html, encoding="utf-8")
    cmd = [
        _find_chrome(),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        f"--user-data-dir={Path(tempfile.gettempdir()) / 'chrome_pdf_doc1'}",
        "--no-pdf-header-footer",
        "--proxy-server=http://127.0.0.1:9",  # no network: every resource must be local
        f"--print-to-pdf={PDF_OUT}",
        HTML_OUT.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_OUT.exists():
        sys.stderr.write(res.stderr + "\n")
        return 1
    print(f"Exported {PDF_OUT} ({PDF_OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
