"""Chapter 8 — Practical Applications, Deployment Prerequisites & Prioritized Improvements."""
from __future__ import annotations

from typing import Any, Dict


def render_ch08(ctx: Dict[str, Any]) -> str:
    env = ctx["summary"]["environment"]
    lat = ctx["summary"]["latency"]["variants"]
    ds = ctx["summary"]["dataset"]
    return f"""# Chapter 8 — Practical Applications, Deployment Prerequisites & Prioritized Improvements

Engineering maturity means knowing *exactly* where a research prototype stops and where utility-grade real-time grid deployment begins. This chapter strictly separates **demonstrated simulation capability** from **potential future control-room deployment**, lists the **six non-negotiable prerequisites** required before touching a live power grid, and lays out a prioritized, evidence-based roadmap without implying that any unbuilt capability already exists.

---

## 8.1 Demonstrated Simulation Capability vs. Potential Advisory Use

| Dimension | What Is **Demonstrated Today** in `pmu_fsa` | What Remains **Potential / Unproven** for Real Grids |
|---|---|---|
| **Physics Domain** | `{ds["total"]}` 50 Hz IEEE 39-bus under-frequency synchronous generation trips with classical 2nd-order machines + single-lag $T_g = 4.20\\text{{ s}}$ governors + Approach B uniform RES derating | Real multi-regional utility grids with steam reheat (`TGOV1`/`IEEEG1`), hydro non-minimum-phase response, heterogeneous governor deadbands, explicit IBR grid-forming/grid-following controls, $N-2$ line faults, and short circuits |
| **Measurement Stream** | Synthetic 50-fps / 25-fps PMU streams with additive i.i.d. Gaussian noise (`0–20 mHz`), static `13/39` bus mask, and `0–200 ms` fixed delay shifts | Live utility PDC streams with GPS clock glitches, CT/PT saturation transients, communication latency jitter, bad-data spikes, and consecutive multi-PMU packet dropouts |
| **Algorithmic Screening** | Strictly causal `1.0 s` pre-nadir nadir prediction, 95% LW-Split Conformal intervals, Platt probabilities, and OOF-locked $\\tau = 0.66$ binary alarms | Closed-loop automatic tripping of UFLS relays, battery storage discharge, or pumped-storage disconnection (never approved directly from an uncertified ML model!) |
| **Compute Budget** | `{lat["calibrated_ridge_platt"]["median_total_ms"]:.2f} ms` pure Calibrated Ridge Platt / `{lat["calibrated_ridge_platt_lw_conformal"]["median_total_ms"]:.2f} ms` + LW-Conformal median in user-space Python on `{env["cpu_brand"]}` | Deterministic hard-real-time execution (RTOS / C++ / FPGA), cybersecurity hardening, failover redundancy, and substation HIL certification |

### Realistic Near-Term Role: Advisory Control-Room Decision Support (EMS / WAMS)

Even after validation on utility models, the appropriate operational role for an early PMU nadir predictor is **advisory situational awareness and fast pre-arming support**—*not* replacing deterministic hardware UFLS protection relays! Specifically, an operator Energy Management System (EMS) dashboard could:
1. Display the continuous predicted nadir $\\hat{{f}}_{{\\text{{nadir}}}}$ and its adaptive 95% conformal band $[L_{{0.95}}, U_{{0.95}}]$ inside the first second after a major trip—giving dispatchers immediate visibility into whether frequency will settle safely above `49.50 Hz` or threaten Stage-1 UFLS (`49.40 Hz`).
2. Flag high-uncertainty domain shifts whenever the locally-weighted conformal width spikes (warning operators *"this contingency looks unlike our training archive—trust physical backup protection!"*).
3. Provide an advisory pre-arm signal for **CERC IEGC 2023 Reg. 29(12) Note 2** fast resources (such as disconnecting pumped-storage hydro pumping or battery ESS charging before Stage-1 UFR at `49.40 Hz`), gated by independent physical interlocks.

---

## 8.2 Six Non-Negotiable Real-Grid Deployment Prerequisites

Before *any* version of `pmu_fsa` could enter shadow-mode utility testing (let alone advisory control-room operation), **all six prerequisites below must be engineered and independently verified**:

1. **Validated Real-Time Disturbance Trigger (Solving the Oracle-$t_0$ Dependency):**
   - *Why required:* Our `fig17` delay study proved that an unadapted Ridge model suffers severe error (`272.4 mHz`) at just `200 ms` delay, and even delay-augmented Ridge (`4.2 mHz`) requires a reliable upstream trigger firing within `0–200 ms` without false-triggering on ambient $49.90\\text{{–}}50.05\\text{{ Hz}}$ noise or local switching glitches.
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
   - *Why required:* Grid topology, seasonal load composition, and newly commissioned solar/wind parks drift every month. A Platt calibrator and conformal quantile $\\hat{{q}}$ calibrated in January can lose coverage by July!
   - *Verification gate:* Rolling online conformal recalibration (adaptive conformal inference), periodic offline shadow re-validation against real EMS recordings, and strict human-in-the-loop authority.
6. **Multi-Event Generalization (Beyond Generation Trips):**
   - *Why required:* Live grids experience $N-2$ line outages, bus faults, HVDC bipole trips, load rejections (over-frequency $> 50.05\\text{{ Hz}}$), and islanding splits. A model trained *only* on under-frequency generation trips must either include an upstream event classifier or expand its training/validation domain to cover all contingency families.

---

## 8.3 Prioritized Evidence-Based R&D Roadmap (`P0`–`P3`)

Every proposed improvement below is grounded directly in a quantified gap measured in Chapter 6—none of these items are claimed to be implemented today:

| Priority | Improvement Item | Empirical Gap in Current Repo That Motivates It | Concrete Deliverable & Success Criterion |
|---|---|---|---|
| **`P0` (Immediate)** | **Extend Sparse `13/39` PMU & `25 fps` Ablations to `Calibrated Ridge` + Delay-Augmented Training** | Currently `sparse_pmu` and `25 fps` (`fig12`) only benchmark `train`-only GBDT, while `Calibrated Ridge` is our recommended model; and delay-augmented Ridge (`4.2 mHz`) should be evaluated jointly with `5–20 mHz` matched noise! | Joint `(delay x noise x sparse-PMU x 25-fps)` benchmark for `Calibrated Ridge (Platt)` + LW-Conformal verifying `< 10 mHz` MAE and `>= 92%` coverage. |
| **`P1` (Next Paper)** | **Multi-Stage Reheat Turbines (`TGOV1` / `IEEEG1`) + Deadbands + MVA Capability $\\sqrt{{S^2 - Q_0^2}}$** | Single-lag `T_g = 4.20 s` compresses nadirs to `1.94–3.07 s`, and strict MW capability creates `17` non-arresting runs at `1.10x` load (`rating_basis_sensitivity.csv`). | Re-simulate IEEE 39-bus with `TGOV1`/`IEEEG1` `[34]`, governor deadbands `[7]`, and `capability` limits; re-measure the linear-vs.-nonlinear crossover boundary! |
| **`P1` (Next Paper)** | **Randomized Sampling + Explicit IBR Modelling & AC Power-Flow Redispatch** | Deterministic Cartesian grid causes `80.8%` ID neighbor overlap, and Approach B uniform scaling freezes dispatch & leaves aggregate $(\\omega_n, \\zeta)$ invariant within `< 0.3%`. | Latin-hypercube / Monte Carlo operating points with spatially placed GFL/GFM inverters, AC redispatch, and heterogeneous $(H_i, R_i, T_{{g,i}})$. |
| **`P2` (Robustness)** | **Bad-Data / Bursty Dropout Resilience + Real-Time Event Detector** | Additive Gaussian noise and fixed delays do not cover real PDC packet drops `[11]` or false-trigger risk during normal `49.90–50.05 Hz` operation. | Lightweight median/Huber pre-filter + C37.118 `STAT` masking + causal ROCOF-energy event detector validated on synthetic ambient noise + contingencies. |
| **`P3` (Deployment)** | **Compiled Runtime + Typhoon/RTDS Hardware-in-the-Loop (HIL) Shadow Prototype** | Desktop Python timing (`2.04–4.24 ms`) is not deterministic RTOS/HIL evidence. | C++/ONNX port of `Calibrated Ridge (Platt)` + LW-Conformal streaming live C37.118.2 frames over Ethernet in HIL shadow mode (zero closed-loop tripping). |

> **[Quick Self-Check]** Why is a `2.04 ms` median execution time on an `Intel Core i7-9750H` laptop *necessary* encouragement, yet *insufficient* to certify a real-time substation screening system? *(Answer: User-space Python timing excludes wide-area PDC communication and time-alignment latency, lacks deterministic hard-real-time OS worst-case execution bounds under load, omits live bad-data/dropout handling, and has not been validated in hardware-in-the-loop against real field waveforms.)*
"""
