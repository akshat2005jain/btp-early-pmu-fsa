"""Chapter 2 — Foundations From Scratch (Zero Prior Knowledge Assumed)."""
from __future__ import annotations

from typing import Any, Dict


def render_ch02(ctx: Dict[str, Any]) -> str:
    env = ctx["summary"]["environment"]
    noise_rocof = ctx["summary"]["noise"]["rocof_ols_vs_2pt"]
    return f"""# Chapter 2 — Foundations From Scratch

This chapter assumes **zero prior background** in electrical engineering, power systems, calculus, linear algebra, probability, machine learning, or Python programming. Every single prerequisite is taught strictly because it appears directly in `pmu_fsa`, and every concept ends with an exact repository pointer, honest limits, and a self-check.

---

## 2.1 Electricity, Active vs. Reactive Power, Energy, and 50 Hz Frequency

**1. What it is.** Think of water flowing through a pressurized pipe:
- **Voltage ($V$, Volts or kilovolts kV)** is the electrical *pressure* pushing electrons.
- **Current ($I$, Amperes A)** is the *flow rate* of electrons.
- **Power ($P$, Watts W or Megawatts MW = $10^6\\text{{ W}}$)** is the *rate* at which work is done ($P = V \\cdot I$ in DC circuits).
- **Energy ($E$, Joules J or Megawatt-seconds $\\text{{MW}}\\cdot\\text{{s}}$)** is *power accumulated over time* ($E = P \\times \\text{{time}}$). A $100\\text{{ MW}}$ generator running for $10\\text{{ s}}$ delivers $1,000\\text{{ MJ}}$ of energy.

In **alternating current (AC)** grids, voltage and current oscillate smoothly back and forth as sine waves **$50$ times every second** ($f_0 = {env["nominal_freq_hz"]:.1f}\\text{{ Hz}}$ in India and Europe; $60\\text{{ Hz}}$ in North America). Because voltage and current waves can be slightly shifted in time (a **phase angle $\\theta$**), AC power splits into two distinct components:
- **Active Power ($P$, measured in MW)**: Does real physical work (turning motors, lighting rooms, heating stoves). **Active power balance directly controls grid frequency ($f$).**
- **Reactive Power ($Q$, measured in MVAR)**: Sloshes back and forth to sustain magnetic fields inside transformers, transmission lines, and motors. **Reactive power balance primarily controls bus voltage magnitudes ($|V|$).**
- **Apparent Power ($S$, measured in MVA)**: The geometric combination $S = \\sqrt{{P^2 + Q^2}}$ that sets the thermal current limit of a generator's copper windings.

**2. Why it matters.** When a generator trips, we lose **active power ($\\Delta P$ MW)**, immediately dragging frequency down, *and* we lose its **reactive support ($Q$)**, causing nearby bus voltages $|V|$ to sag. Moreover, a generator with nameplate apparent rating $S$ carrying reactive output $Q_0$ only has active-power ceiling $\\sqrt{{S^2 - Q_0^2}}$ (a distinction we test explicitly in Chapter 3.4 and Chapter 6.3!).

> **[Illustrative Worked Example]** Suppose a generator has nameplate rating $S = 800\\text{{ MVA}}$ and currently supplies $Q_0 = 200\\text{{ MVAR}}$ of reactive power. What is its true maximum active power capability?
> $$P_{{\\text{{cap}}}} = \\sqrt{{S^2 - Q_0^2}} = \\sqrt{{800^2 - 200^2}} = \\sqrt{{640{{,}}000 - 40{{,}}000}} = \\sqrt{{600{{,}}000}} \\approx 774.6\\text{{ MW}}.$$
> Treating $S = 800\\text{{ MVA}}$ directly as an $800\\text{{ MW}}$ ceiling (unity power factor assumption) overestimates active headroom by $25.4\\text{{ MW}}$ on that unit.

> **[Code Anchor]** Nominal frequency (`NOMINAL_FREQ = 50.0`), synchronous angular velocity (`OMEGA_0 = 2 * pi * 50.0 = 314.159 rad/s`), bus loads `(P_mw, Q_mvar)`, and generator nameplate ratings `S_mva` are defined in `src/pmu_fsa/simulation/ieee39_data.py:6-158`.

> **[Assumptions & Where the Analogy Stops]** The water-pipe analogy explains steady pressure ($V$) and flow ($I$), but fails to represent AC phase angles ($\\theta$) or reactive power ($Q$), which require complex numbers (phasors $V\\angle\\theta = V e^{{j\\theta}}$) introduced in Section 2.6.

> **[Quick Self-Check]** Why does losing a $650\\text{{ MW}}$ generator cause grid frequency to drop immediately, whereas switching on a capacitor bank mostly raises local voltage? *(Answer: Active power $P$ directly governs turbine-generator rotational energy balance and thus frequency $f$; capacitors supply reactive power $Q$, which primarily supports bus voltage $|V|$.)*

---

## 2.2 Synchronous Generators, Loads, and the Per-Unit (`pu`) System

**1. What it is.** Real power networks contain transformers stepping voltage from $20\\text{{ kV}}$ at generators up to $345\\text{{ kV}}$ on transmission lines and down to $138\\text{{ kV}}$ at substations. Tracking Volts, Amperes, and Ohms across every voltage level creates messy transformer turn-ratio factors everywhere. Power engineers solve this with the **per-unit (`pu`) system**: pick one shared system power base (**$S_{{\\text{{base}}}} = 100.0\\text{{ MVA}}$** in `pmu_fsa`) and divide every power by $S_{{\\text{{base}}}}$ (and every voltage by its bus nominal kV):

$$P_{{\\text{{pu}}}} = \\frac{{P_{{\\text{{MW}}}}}}{{S_{{\\text{{base}}}}}}, \\qquad Q_{{\\text{{pu}}}} = \\frac{{Q_{{\\text{{MVAR}}}}}}{{S_{{\\text{{base}}}}}}, \\qquad |V|_{{\\text{{pu}}}} = \\frac{{|V|_{{\\text{{kV}}}}}}{{V_{{\\text{{base,kV}}}}}}.$$

**2. Why it matters.** In per-unit, a healthy bus voltage is always close to **$1.00\\text{{ pu}}$** whether the line is $138\\text{{ kV}}$ or $345\\text{{ kV}}$, and Bus 35's $650.0\\text{{ MW}}$ nuclear generator is simply **$6.50\\text{{ pu}}$** on our $100\\text{{ MVA}}$ base!

> **[Illustrative Worked Example]** On a $S_{{\\text{{base}}}} = 100\\text{{ MVA}}$ base:
> - A $650\\text{{ MW}}$ generator has $P_{{\\text{{pu}}}} = 650 / 100 = 6.50\\text{{ pu}}$.
> - Its $5\\%$ speed droop ($R = 0.05$) on its own $800\\text{{ MVA}}$ machine base converts to system-base droop via `compute_system_droop_pu()` (`ieee39_data.py:42-50`):
> $$R_{{\\text{{sys,pu}}}} = R \\cdot \\frac{{S_{{\\text{{base}}}}}}{{S_{{\\text{{mva}}}}}} = 0.05 \\times \\frac{{100}}{{800}} = 0.00625\\text{{ pu}}.$$
> Why smaller on system base? Because an $800\\text{{ MVA}}$ plant responds $8\\times$ more powerfully in system MW per Hz of drop than a $100\\text{{ MVA}}$ plant!

> **[Code Anchor]** `BASE_MVA = 100.0` and `compute_system_droop_pu()` appear at `src/pmu_fsa/simulation/ieee39_data.py:6,42-50`.

> **[Quick Self-Check]** Two generators both have $5\\%$ machine droop ($R = 0.05$). Generator A is rated $350\\text{{ MVA}}$ and Generator B is rated $1,200\\text{{ MVA}}$. Which one contributes more extra MW when frequency drops by $0.25\\text{{ Hz}}$? *(Answer: Generator B—a $0.25\\text{{ Hz}}$ drop is $0.5\\%$ of $50\\text{{ Hz}}$, which requests $(0.5\\% / 5\\%) = 10\\%$ of each machine's nameplate: $120\\text{{ MW}}$ from B vs. only $35\\text{{ MW}}$ from A!)*

---

## 2.3 Rotational Inertia ($H$), Damping ($D$), Governors, Droop ($R$), and Spinning Reserves

![Spinning flywheel analogy and closed-loop swing-governor dynamics](diagrams/power_balance_bicycle.svg)
*Figure 2.1: Intuitive flywheel / tandem-bicycle analogy mapped directly to our project's coupled swing equation and post-lag non-windup governor dynamics.*

Let us unpack the five physical actors shown in Figure 2.1:

1. **Rotational Inertia Constant ($H$, seconds):** The number of seconds a generator's stored rotor kinetic energy at $50\\text{{ Hz}}$ could supply $S_{{\\text{{base}}}} = 100\\text{{ MVA}}$ all by itself before stopping. Higher $H$ means a heavier flywheel that resists sudden frequency change. Across our 10 units, base total inertia is **$H_{{\\text{{tot}}}} = {env["h_tot_base_s"]:.1f}\\text{{ s}}$** (`ieee39_data.py:265-267`).
2. **Damping Coefficient ($D$, pu power per pu speed deviation):** Natural electrical/mechanical friction and frequency-sensitive motor loads that reduce electrical demand slightly as speed drops ($D_i = 2.0\\text{{ pu}}$ per unit in `ieee39_data.py`).
3. **Speed Governor & Time Constant ($T_g$, seconds):** The automatic throttle that senses frequency drop $\\Delta\\omega_i < 0$ and opens steam/water valves to boost mechanical power $P_{{m,i}}$. Opening heavy industrial valves is not instantaneous—it lags with first-order time constant **$T_g = {env["governor_tg_s"]:.2f}\\text{{ s}}$**.
4. **Proportional Droop ($R = {env["governor_droop_r_pu"]*100:.0f}\\%$):** Sets how aggressively the governor reacts: a $5\\%$ ($2.5\\text{{ Hz}}$) drop commands a $100\\%$ change in rated output. In steady state without hitting limits, $\\Delta P_{{m,i}} = -\\Delta\\omega_i / R_{{\\text{{sys}},i}}$.
5. **Spinning Reserve Ceiling ($P_{{\\max,i}}$):** A real turbine cannot produce infinite power! In our benchmark, each unit's mechanical power ceiling is capped at **$P_{{\\max,i}} = \\min((1 + m)|P_{{m0,i}}|,\\ S_i)$**, where $m = {env["reserve_margin"]:.2f}$ ($20\\%$ dispatch-relative headroom) never exceeds nameplate rating $S_i$. Once $P_{{m,i}}$ hits $P_{{\\max,i}}$, the valve is **saturated** (wide open)—no extra megawatts can come from that unit even if frequency keeps plunging!

> **[Illustrative Worked Example]** Suppose a grid with total inertia $H_{{\\text{{tot}}}} = 250\\text{{ s}}$ on $100\\text{{ MVA}}$ base ($f_0 = 50\\text{{ Hz}}$) suddenly loses $\\Delta P = 500\\text{{ MW}} = 5.0\\text{{ pu}}$. Before governors move ($t = t_0^+$), what is the initial Rate of Change of Frequency (ROCOF)?
> $$\\left.\\frac{{df}}{{dt}}\\right|_{{t_0^+}} = -\\frac{{f_0 \\cdot \\Delta P_{{\\text{{pu}}}}}}{{2 H_{{\\text{{tot}}}}}} = -\\frac{{50 \\times 5.0}}{{2 \\times 250}} = -\\frac{{250}}{{500}} = -0.50\\text{{ Hz/s}}.$$
> Now cut inertia in half ($H_{{\\text{{tot}}}} = 125\\text{{ s}}$ due to renewable displacement): initial ROCOF immediately doubles to **$-1.00\\text{{ Hz/s}}$**!

> **[Code Anchor]** The 3-state machine-governor ODE and post-lag non-windup integrator freeze live in `src/pmu_fsa/simulation/dynamic_engine.py:534-615`.

> **[Assumptions & Where the Analogy Stops]** Our model uses a *single-lag* governor ($T_g = 4.20\\text{{ s}}$, no steam reheat stage, no deadband, no boiler pressure depletion). Real coal/nuclear steam turbines often have fast high-pressure valves ($\\sim 0.3\\text{{ s}}$) plus slow reheaters ($\\sim 7\\text{{–}}10\\text{{ s}}$, `TGOV1`/`IEEEG1` `[34]`), which stretches nadirs out to $5\\text{{–}}10\\text{{ s}}$ instead of our $1.94\\text{{–}}3.07\\text{{ s}}$. We declare this upfront as Scope Abstraction #1!

> **[Quick Self-Check]** If $H_{{\\text{{tot}}}}$ drops by $50\\%$ under high solar/wind penetration, what happens to (a) initial ROCOF and (b) the time available before frequency crosses $49.50\\text{{ Hz}}$? *(Answer: Initial ROCOF roughly doubles in magnitude, cutting the time to cross $49.50\\text{{ Hz}}$ roughly in half.)*

---

## 2.4 Calculus & Differential Equations: Derivatives, Integrals, ODEs & `RK45`

**1. Derivatives = Instantaneous Slope (ROCOF & Curvature).** If $f(t)$ is grid frequency at time $t$:
- The **first derivative** $\\frac{{df}}{{dt}}$ (units: $\\text{{Hz/s}}$) is the **Rate of Change of Frequency (ROCOF)**—how fast frequency is falling *right now*. At the nadir, frequency stops falling and starts rising, so $\\frac{{df}}{{dt}} = 0$!
- The **second derivative** $\\frac{{d^2 f}}{{dt^2}} = \\frac{{d(\\text{{ROCOF}})}}{{dt}}$ (units: $\\text{{Hz/s}}^2$) is **frequency curvature**—how rapidly the downward slope is *flattening out* as governors push back. Positive curvature right after a negative ROCOF tells our model the governors are actively arresting the drop!

**2. Integrals = Accumulated Area Under a Curve (`freq_dev_integral`).** The definite integral
$$I(T_{{\\text{{obs}}}}) = \\int_{{t_0}}^{{t_0 + T_{{\\text{{obs}}}}}} \\big(f(t) - f_0\\big)\\,dt \\qquad [\\text{{Hz}}\\cdot\\text{{s}}]$$
measures the *shaded area* between the actual frequency curve and $50.0\\text{{ Hz}}$ over the observation window. Physically, because speed governors integrate frequency error over time through their lag filter, this cumulative area is the single strongest predictor of final nadir (ranked **#1** in our permutation importance study in Chapter 6.6!). On discrete PMU samples spaced by $\\Delta t = 0.02\\text{{ s}}$, Python computes it via the **trapezoidal rule** (`np.trapezoid` / `np.trapz` in `extractor.py`).

**3. Ordinary Differential Equations (ODEs) & Adaptive `RK45`.** An **ODE** is a rule telling you the *rate of change* $\\dot{{\\mathbf{{y}}}} = g(t, \\mathbf{{y}})$ of a system's state vector $\\mathbf{{y}}(t)$ given its current state. In `pmu_fsa`, $\\mathbf{{y}}(t)$ has **$30$ numbers**: $10$ rotor angles $\\delta_i$, $10$ speed deviations $\\Delta\\omega_i$, and $10$ turbine mechanical powers $P_{{m,i}}$. Because coupled sine functions $\\sin(\\delta_i - \\delta_j)$ and valve saturation switches have no closed-form pen-and-paper formula, SciPy's **`solve_ivp(..., method="RK45")`** (Dormand–Prince 4th/5th-order Runge–Kutta) marches forward in small adaptive time steps: it estimates both a 4th-order and 5th-order step, shrinks step size $\\Delta t$ automatically whenever their difference exceeds tolerance (`rtol=1e-6`, `atol=1e-8`), and stores a smooth quartic polynomial (`dense_output=True`) so we can find the *exact* continuous nadir between 20 ms samples!

> **[Illustrative Worked Example]** Suppose frequency falls linearly from $50.00\\text{{ Hz}}$ at $t = 1.0\\text{{ s}}$ to $49.40\\text{{ Hz}}$ at $t = 2.0\\text{{ s}}$ ($\\Delta f(1.0) = 0$, $\\Delta f(2.0) = -0.60\\text{{ Hz}}$).
> - Derivative (ROCOF): $\\frac{{df}}{{dt}} = \\frac{{49.40 - 50.00}}{{2.0 - 1.0}} = -0.60\\text{{ Hz/s}}$.
> - Integral (area of the triangle): $\\int_{{1.0}}^{{2.0}} (f(t) - 50.0)\\,dt = \\frac{{1}}{{2}} \\times (1.0\\text{{ s}}) \\times (-0.60\\text{{ Hz}}) = -0.30\\text{{ Hz}}\\cdot\\text{{s}}$.
> Compare that with our traced scenario in Chapter 1.5 (`freq_drop_end = -0.603 Hz`, `freq_dev_integral = -0.312 Hz*s`)—the slight difference from $-0.30$ is literally the upward curvature caused by governor action!

> **[Code Anchor]** `solve_ivp(..., method="RK45", rtol=1e-6, atol=1e-8, dense_output=True)` and Brent nadir minimization appear at `src/pmu_fsa/simulation/dynamic_engine.py:878,1029,1059`.

> **[Quick Self-Check]** Why does our simulator split integration into two separate `solve_ivp` calls—$[0, t_0]$ pre-fault and $[t_0, 10.0]$ post-fault—instead of one single call over $[0, 10.0]$? *(Answer: The generator trip at $t_0 = 1.0\\text{{ s}}$ creates an instantaneous discontinuity in the right-hand side $\\dot{{\\mathbf{{y}}}}$; adaptive RK45 assumes smoothness inside a step, so splitting cleanly at $t_0$ prevents step-rejection inaccuracy and guarantees exact $t_0^+$ switching.)*

---

## 2.5 Signals, Sampling (`50 fps`), Noise & 5-Point vs. 26-Point OLS Filtering

**1. What it is.** A continuous physical signal $f(t)$ is converted into a discrete digital array by **sampling** every $\\Delta t = 1/\\text{{fps}}$ seconds. At $50\\text{{ fps}}$, $\\Delta t = 0.02\\text{{ s}}$ ($20\\text{{ ms}}$); at $25\\text{{ fps}}$, $\\Delta t = 0.04\\text{{ s}}$ ($40\\text{{ ms}}$). Every real sensor adds tiny random **measurement noise** $\\epsilon_n \\sim \\mathcal{{N}}(0, \\sigma_f^2)$.

**2. Why naive derivatives explode under noise!** Suppose you estimate ROCOF using a **2-point finite difference** between adjacent frames:
$$\\widehat{{\\text{{ROCOF}}}}_{{\\text{{2pt}}}} = \\frac{{f_n - f_{{n-1}}}}{{\\Delta t}}.$$
Because variances of independent noise samples *add* and dividing by $\\Delta t = 0.02\\text{{ s}}$ multiplies variance by $1/\\Delta t^2 = 2,500$:
$$\\operatorname{{Var}}\\big(\\widehat{{\\text{{ROCOF}}}}_{{\\text{{2pt}}}}\\big) = \\frac{{2\\sigma_f^2}}{{\\Delta t^2}} = 5{{,}}000\\,\\sigma_f^2!$$
At $\\sigma_f = 0.030\\text{{ Hz}}$ ($30\\text{{ mHz}}$), 2-point finite-difference noise variance explodes to **$5{{,}}000 \\times 0.0009 = 4.50\\text{{ (Hz/s)}}^2$** (a standard deviation of **$2.12\\text{{ Hz/s}}$**—completely drowning a real $-0.60\\text{{ Hz/s}}$ contingency!).

**3. How Causal OLS Filtering fixes it.** Instead of subtracting 2 noisy points, fit a **straight line by Ordinary Least Squares (OLS)** through the last $M$ causal samples $f_{{n-M+1}}, \\dots, f_n$ (never using future samples!). For a uniform grid of $M$ points spaced by $\\Delta t$, the exact OLS slope variance is:
$$\\operatorname{{Var}}\\big(\\widehat{{\\text{{ROCOF}}}}_{{\\text{{OLS}},M}}\\big) = \\frac{{12\\,\\sigma_f^2}}{{M(M^2 - 1)\\,\\Delta t^2}}.$$
Plug in **$M = 5$ points** (our instantaneous causal 5-point backward OLS filter in `compute_causal_rocof`, `pmu_recorder.py:78-141`):
$$\\widehat{{\\text{{ROCOF}}}}_n = \\frac{{2(f_n - f_{{n-4}}) + (f_{{n-1}} - f_{{n-3}})}}{{10\\,\\Delta t}}, \\qquad \\operatorname{{Var}} = \\frac{{12\\,\\sigma_f^2}}{{5(24)\\,\\Delta t^2}} = \\frac{{0.1\\,\\sigma_f^2}}{{\\Delta t^2}} = \\frac{{1}}{{20}}\\operatorname{{Var}}_{{\\text{{2pt}}}}.$$
That is an exact **$20\\times$ ($95.00\\%$) analytical variance reduction**! And when we fit an OLS line across a longer $0.50\\text{{ s}}$ window (**$M = 26$ points** at $50\\text{{ fps}}$, like our window-mean `rocof_mean` feature family):
$$\\operatorname{{Var}}_{{\\text{{26pt}}}} = \\frac{{12\\,\\sigma_f^2}}{{26(675)\\,\\Delta t^2}} \\approx 0.000684\\,\\frac{{\\sigma_f^2}}{{\\Delta t^2}} \\implies \\mathbf{{99.97\\%\\text{{ variance reduction!}}}}$$

> **[Verified Project Result]** Live Monte Carlo verification in `results/summary.json` (`noise.rocof_ols_vs_2pt` at $\\sigma_f = 30\\text{{ mHz}}$, $50\\text{{ fps}}$): 2-point FD empirical variance = **`{noise_rocof["var_endpoint"]:.4f} (Hz/s)^2`**; 5-point causal OLS = **`{noise_rocof["var_ols_5pt"]:.4f} (Hz/s)^2`** (**`{noise_rocof["variance_reduction_5pt_pct"]:.2f}%`** empirical vs. **`{noise_rocof["analytical_reduction_5pt_pct"]:.2f}%`** analytical); 26-point (`0.50 s`) window OLS = **`{noise_rocof["var_ols"]:.6f} (Hz/s)^2`** (**`{noise_rocof["variance_reduction_pct"]:.2f}%`** empirical & analytical). Notice how crucial it is never to conflate the 5-point ($95.00\\%$) and 26-point ($99.97\\%$) numbers!

> **[Illustrative Worked Example]** Given 5 noiseless samples at $50\\text{{ fps}}$ ($\\Delta t = 0.02\\text{{ s}}$): $[50.00, 49.99, 49.98, 49.97, 49.96]\\text{{ Hz}}$ (true slope $-0.50\\text{{ Hz/s}}$):
> $$\\widehat{{\\text{{ROCOF}}}}_4 = \\frac{{2(49.96 - 50.00) + (49.97 - 49.99)}}{{10 \\times 0.02}} = \\frac{{2(-0.04) + (-0.02)}}{{0.20}} = \\frac{{-0.10}}{{0.20}} = -0.50\\text{{ Hz/s}}.$$

> **[Code Anchor]** `compute_causal_rocof()` at `src/pmu_fsa/simulation/pmu_recorder.py:78-141` and `compare_ols_vs_endpoint_rocof()` at `src/pmu_fsa/evaluation/noise_stress.py:886-945`.

> **[Assumptions & Where the Analogy Stops]** Larger $M$ crushes random noise, but introduces a **causal group delay** of roughly $(M-1)\\Delta t / 2$ ($40\\text{{ ms}}$ for 5 points, $250\\text{{ ms}}$ for 26 points) and smooths over fast initial curvature. That is why `pmu_fsa` pairs 5-point ROCOF (`rocof_peak_neg`, `rocof_end`) with 0.10 s OLS (`rocof_init`) and full-window OLS (`rocof_mean`).

---

## 2.6 Vectors, Matrices, Complex Admittance ($\\mathbf{{Y}}_{{\\text{{bus}}}}$), and Kron Reduction

**1. Vectors & Matrices.** A **vector** $\\mathbf{{x}} \\in \\mathbb{{R}}^{{14}}$ is simply an ordered list of $14$ numbers (for us, one contingency's 14 PMU features). A **matrix** $\\mathbf{{A}} \\in \\mathbb{{C}}^{{39 \\times 39}}$ is a grid of numbers representing linear relationships between nodes. Multiplying a matrix by a vector ($\\mathbf{{I}} = \\mathbf{{Y}}_{{\\text{{bus}}}}\\mathbf{{V}}$) is Ohm's Law ($I = V / Z = Y V$) generalized to all 39 substations simultaneously!

**2. Complex Numbers & Admittance.** Because AC waves have both amplitude and phase shift, engineers bundle resistance $r$ and reactance $x$ into a complex impedance $z = r + jx$ (where $j = \\sqrt{{-1}}$) and its reciprocal **admittance** $y = 1/z = g + jb$. Off-diagonal entry $Y_{{ik}} = -y_{{ik}}$ connects bus $i$ to bus $k$; diagonal entry $Y_{{ii}}$ sums all branches connected to bus $i$.

**3. Schur Complement / Kron Reduction.** Our 39-bus grid has $10$ generator internal nodes (with active voltage sources $\\mathbf{{E}}'$) and $39$ network buses (with zero external current injections once loads are converted to shunt admittances). Partitioning the $49 \\times 49$ augmented matrix into Generator ($G$) and Network ($N$) blocks:
$$\\begin{{bmatrix}} \\mathbf{{I}}_G \\\\ \\mathbf{{0}} \\end{{bmatrix}} = \\begin{{bmatrix}} \\mathbf{{Y}}_{{GG}} & \\mathbf{{Y}}_{{GN}} \\\\ \\mathbf{{Y}}_{{NG}} & \\mathbf{{Y}}_{{NN}} \\end{{bmatrix}} \\begin{{bmatrix}} \\mathbf{{E}}' \\\\ \\mathbf{{V}}_{{\\text{{bus}}}} \\end{{bmatrix}}.$$
Solve the bottom equation for $\\mathbf{{V}}_{{\\text{{bus}}}}$ and plug it into the top equation:
$$\\mathbf{{V}}_{{\\text{{bus}}}} = \\underbrace{{-\\mathbf{{Y}}_{{NN}}^{{-1}}\\mathbf{{Y}}_{{NG}}}}_{{\\mathbf{{K}} \\in \\mathbb{{C}}^{{39 \\times 10}}}} \\mathbf{{E}}', \\qquad \\mathbf{{I}}_G = \\underbrace{{\\big(\\mathbf{{Y}}_{{GG}} - \\mathbf{{Y}}_{{GN}}\\mathbf{{Y}}_{{NN}}^{{-1}}\\mathbf{{Y}}_{{NG}}\\big)}}_{{\\mathbf{{Y}}_{{\\text{{red}}}} \\in \\mathbb{{C}}^{{10 \\times 10}}}} \\mathbf{{E}}'.$$
**Why it is magical:** At every ODE time step, instead of solving a slow 39-bus nonlinear AC power flow, a tiny $10 \\times 10$ matrix multiplication gives every generator's exact electrical power $P_{{e,i}}$, and $\\mathbf{{V}}_{{\\text{{bus}}}} = \\mathbf{{K}}\\mathbf{{E}}'$ reconstructs all 39 substation voltage phasors for our virtual PMUs!

> **[Code Anchor]** `build_ybus()`, `_kron_reduce_from_admittances()`, and `compute_kron_reduction()` live in `src/pmu_fsa/simulation/dynamic_engine.py:37-288`.

---

## 2.7 Optimization, Loss Functions, L2 Regularization (Ridge), Trees & Neural Networks

**1. Supervised Learning in One Sentence.** Given training pairs $\\{{(\\mathbf{{x}}_i, y_i)\\}}_{{i=1}}^N$ (where $\\mathbf{{x}}_i \\in \\mathbb{{R}}^{{14}}$ are PMU features and $y_i = f_{{\\text{{nadir}}}}^{{(i)}}$ is true nadir), find a function $\\hat{{f}}(\\mathbf{{x}})$ that minimizes prediction error on *new, unseen* contingencies.

**2. Loss Functions & Metrics.**
- **Mean Absolute Error (MAE)**: $\\frac{{1}}{{N}}\\sum |\\hat{{y}}_i - y_i|$ — average mistake in Hz (or millihertz, $1\\text{{ mHz}} = 0.001\\text{{ Hz}}$). Easy to interpret physically!
- **Root Mean Squared Error (RMSE)**: $\\sqrt{{\\frac{{1}}{{N}}\\sum (\\hat{{y}}_i - y_i)^2}}$ — penalizes rare big outliers much harder than MAE.
- **$R^2$ (Coefficient of Determination)**: $1 - \\frac{{\\sum (y_i - \\hat{{y}}_i)^2}}{{\\sum (y_i - \\bar{{y}})^2}}$ — fraction of variance explained ($1.0$ = perfect, $0.0$ = no better than always guessing the mean).

**3. Three Model Families You Must Understand Intuitively.**
- **Ridge Linear Regression (`LinearNadirRegressor`)**: First standardizes every feature $z_{{ij}} = (x_{{ij}} - \\mu_j)/s_j$ so units ($\\text{{Hz}}$ vs. $\\text{{deg}}$) are comparable, then finds weights $\\mathbf{{w}}$ minimizing squared error plus an **L2 penalty** $\\alpha \\|\\mathbf{{w}}\\|_2^2$:
  $$\\min_{{\\mathbf{{w}}, b}} \\; \\sum_{{i=1}}^N \\big(y_i - (b + \\mathbf{{w}}^\\top \\mathbf{{z}}_i)\\big)^2 + \\alpha \\sum_{{j=1}}^{{14}} w_j^2.$$
  Why L2 penalty $\\alpha$? When two features are correlated (e.g., `freq_drop_end` and `freq_drop_max`), ordinary least squares can choose wild, canceling weights $+500$ and $-500$; the $\\alpha \\|\\mathbf{{w}}\\|_2^2$ penalty shrinks weights gently, stabilizing predictions and giving a **unique global optimum** (convex closed-form solution: identical on every computer!). Because it is a global hyperplane, Ridge **extrapolates smoothly** past the lowest training nadir!
- **Decision Trees & Tree Ensembles (`CART`, `Random Forest`, `GBDT`, `HistGradientBoosting`)**: Partition feature space into rectangular boxes ("if `freq_dev_integral < -0.25` go left, else right") and output a **constant average** inside each leaf box. Random Forest averages many independent bootstrap trees (`[18]`); GBDT adds trees sequentially, each fixing the previous trees' errors (`[19]`). **Crucial limitation:** a tree's output is *always trapped inside the min–max range of its training leaves!* If `train` nadirs stop at $48.70\\text{{ Hz}}$ and an unseen high-RES event drops to $48.20\\text{{ Hz}}$, a tree **cannot extrapolate below $48.70\\text{{ Hz}}$**—a phenomenon called **leaf-floor clipping**!
- **Multilayer Perceptron (`MLPNadirRegressor`)**: Layers of weighted sums passed through smooth nonlinearities (ReLU/tanh). **Critical lesson learned in this repo's audit:** our target $y \\approx 49.5\\text{{ Hz}}$ has mean $\\sim 49.5$ and standard deviation only $\\sim 0.27\\text{{ Hz}}$! Training a raw `MLPRegressor` on unscaled $y \\approx 49.5$ forces output biases to crawl from $0$ to $49.5$ and wrecks L-BFGS convergence—which previously fabricated a fake "MLP collapse"! Wrapping `MLPRegressor` in **`TransformedTargetRegressor(transformer=StandardScaler())`** centers $y$ to mean $0$, std $1$ and lets MLP generalize smoothly (though its non-convex optimization still has mild OS/BLAS sensitivity unlike convex Ridge).

> **[Code Anchor]** All 10 regressors (including `LinearNadirRegressor` and `TransformedTargetRegressor`-wrapped `MLPNadirRegressor`) live in `src/pmu_fsa/models/regressors.py:46-830`.

> **[Quick Self-Check]** Why can Ridge predict $48.20\\text{{ Hz}}$ accurately even when the lowest nadir in its training set was $48.70\\text{{ Hz}}$, while a Random Forest or GBDT cannot? *(Answer: Ridge learns a global linear slope that extends indefinitely beyond the training domain, whereas every tree leaf outputs an average of training targets, bounding all predictions inside $[y_{{\\text{{train,min}}}}, y_{{\\text{{train,max}}}}]$.)*

---

## 2.8 Probability, Calibration, Conformal Prediction & Statistical Hypothesis Tests

**1. Probability Calibration (Brier Score, ECE, Platt & PAVA).** Suppose a weather app says "80% chance of rain" on 100 different days. If it actually rains on ~80 of those days, the probabilities are **well-calibrated**. If it rains on only 40, the model is **overconfident** (dangerous in grid safety!).
- **Brier Score (`[23]`)**: $\\text{{Brier}} = \\frac{{1}}{{N}}\\sum_{{i=1}}^N (\\hat{{p}}_i - y_i)^2 \\in [0, 1]$ (lower is better; strictly proper scoring rule rewarding both accuracy and calibration).
- **Expected Calibration Error (ECE)**: Groups predictions into $B = 10$ probability bins and takes the sample-weighted average gap between mean predicted probability and actual observed positive rate.
- **Platt Scaling (`[20]`)**: Fits a smooth 2-parameter S-curve $\\hat{{p}}(s) = (1 + e^{{-(As + B)}})^{{-1}}$ on out-of-fold nadir predictions $s = \\hat{{f}}_{{\\text{{nadir}}}}$. Never outputs reckless exact `0.0` or `1.0`.
- **Isotonic Regression / PAVA (`[21]`)**: Pool-Adjacent-Violators Algorithm fits a non-parametric monotonic step function. Flexible on huge datasets, but on $N = 218$ samples it collapses onto just `6` knots and saturates to exact `0.0` or `1.0`—which is why our project recommends **Platt scaling** operationally!

**2. Distribution-Free Split Conformal Prediction (`[29]`).** Traditional $\\pm 1.96\\sigma$ confidence bands assume errors follow a Gaussian bell curve with constant variance. **Split Conformal Prediction** makes **zero parametric distribution assumptions**! Here is the entire magic in 3 lines:
1. Train your regressor $\\hat{{\\mu}}$ on proper training set $I_1$ (`train`, $N = 148$).
2. On a completely disjoint calibration set $I_2$ (`val`, $N_{{\\text{{cal}}}} = 70$), measure the absolute errors $R_i = |y_i - \\hat{{\\mu}}(\\mathbf{{x}}_i)|$.
3. Sort those $70$ errors from smallest to largest and pick the **$k$-th value**, where $k = \\lceil (1 - \\alpha)(N_{{\\text{{cal}}}} + 1) \\rceil = \\lceil 0.95 \\times 71 \\rceil = 68$.
Then for any new exchangeable test point $\\mathbf{{x}}_{{\\text{{new}}}}$, the interval $[\\hat{{\\mu}}(\\mathbf{{x}}_{{\\text{{new}}}}) - \\hat{{q}},\\ \\hat{{\\mu}}(\\mathbf{{x}}_{{\\text{{new}}}}) + \\hat{{q}}]$ is mathematically guaranteed to cover the true $y_{{\\text{{new}}}}$ with probability **at least $k/(N_{{\\text{{cal}}}} + 1) = 68/71 = 95.77\\%$**! Dividing $R_i$ by a local difficulty scale $\\hat{{\\sigma}}(\\mathbf{{x}}_i)$ (here k-NN feature distance) yields **Locally-Weighted Split Conformal Prediction** that automatically widens under domain shift!

**3. Paired Sign-Flip Permutation Tests & Holm–Bonferroni Adjustment (`[31]`).** When Model A gets $3.0\\text{{ mHz}}$ MAE and Model B gets $4.0\\text{{ mHz}}$ on $N = 52$ test scenarios, is A truly better or could that $1.0\\text{{ mHz}}$ gap be luck? Compute the per-scenario error difference $d_i = |e_{{A,i}}| - |e_{{B,i}}|$. Under the null hypothesis (no real difference), flipping the signs of each $d_i$ randomly ($\\pm d_i$) thousands of times generates the exact null distribution—giving a distribution-free $p$-value! Because testing $m$ baselines simultaneously increases false-alarm risk (like rolling a die 9 times to get a 6), **Holm's step-down procedure (`[31]`)** sorts $p$-values $p_{{(1)}} \\le \\dots \\le p_{{(m)}}$, multiplies $p_{{(r)}}$ by $(m - r + 1)$, enforces monotonicity, and caps at $1.0$. We only call a difference statistically significant when **$p_{{\\text{{Holm}}}} < 0.05$**!

> **[Illustrative Worked Example]** Suppose we compare 3 baselines against Ridge and get raw permutation $p$-values $[0.002, 0.020, 0.400]$.
> - Rank $r=1$: $p_{{\\text{{Holm}},1}} = \\min(1, 3 \\times 0.002) = 0.006$ ($< 0.05$, significant!).
> - Rank $r=2$: $p_{{\\text{{Holm}},2}} = \\max(0.006, \\min(1, 2 \\times 0.020)) = 0.040$ ($< 0.05$, significant!).
> - Rank $r=3$: $p_{{\\text{{Holm}},3}} = \\max(0.040, \\min(1, 1 \\times 0.400)) = 0.400$ ($\\ge 0.05$, **n.s.**).

> **[Code Anchor]** `brier_score` / `expected_calibration_error` (`models/calibration_metrics.py:39-118`), `_pava_isotonic` & `CalibratedRidgeClassifier` (`models/calibrated_gb.py:28,842`), `SplitConformalPredictor` & `LocallyWeightedSplitConformalPredictor` (`models/conformal.py:137,263`), and `holm_adjust_pvalues` / `_sign_flip_permutation_pvalue` (`evaluation/statistical_tests.py:102-150`).

---

## 2.9 Reading Python, Modules, Classes, NumPy, pandas & scikit-learn in This Codebase

If you have never written Python before, here is the 2-minute Rosetta Stone for reading every file in `src/pmu_fsa/` and `scripts/`:

- **Modules & Packages**: A `.py` file is a *module* (`dynamic_engine.py`); a folder with `__init__.py` is a *package* (`src/pmu_fsa/simulation/`). Setting `PYTHONPATH=src` tells Python to find `import pmu_fsa` inside `src/`.
- **Functions (`def`) vs. Classes (`class`)**: A `def` is a reusable recipe taking inputs and returning outputs (`def compute_crc_ccitt(data: bytes) -> int:`). A `class` bundles *data* (`self.alpha`, `self.model_`) and *recipes* (`fit()`, `predict()`) into one object. Attributes ending with a trailing underscore (`self.scaler_`, `self.q_hat_`) follow the scikit-learn convention meaning *"learned during `.fit()`, not passed in `__init__()`"*.
- **NumPy (`np`)**: Fast vectorized arrays (`np.ndarray`)—doing `f_bus - 50.0` subtracts `50.0` from all $501 \\times 39 = 19,539$ numbers in one C-speed operation instead of slow Python loops!
- **pandas (`pd`)**: Named tables (`DataFrame`, like an Excel sheet in Python), used for `data/processed/features.csv` and all 55 tables in `results/tables/*.csv`.
- **scikit-learn (`sklearn`)**: Standard ML interface where every regressor/classifier implements `.fit(X, y)` and `.predict(X)` (plus `.predict_proba(X)` for classifiers).
- **Serialization (`joblib`, `.npz`, `.json`)**: Trained Python model objects are saved to `models/*.joblib`; multi-array waveforms are saved compressed in `data/raw/*.npz`; structured metadata and our Single Source of Truth live in human-readable `.json` (`data/manifest.json`, `results/summary.json`).

> **[Quick Self-Check]** In `models/linear.joblib`, what is the difference between `ridge.alpha` (no trailing underscore) and `ridge.scaler_` (with trailing underscore)? *(Answer: `alpha` is a hyperparameter configured before training; `scaler_` is fitted state learned from training data during `.fit()`.)*
"""
