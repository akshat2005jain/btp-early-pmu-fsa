"""Chapter 3 — Scientific Methodology (Complete Equations, Assumptions & Limits)."""
from __future__ import annotations

from typing import Any, Dict


def render_ch03(ctx: Dict[str, Any]) -> str:
    env = ctx["summary"]["environment"]
    ds = ctx["summary"]["dataset"]
    coi = ctx["summary"]["coi_gap"]
    gens = ctx["generators"]
    ab_rows = ctx["approach_b_table"]
    rb = ctx["tables"]["rating_basis_sensitivity"]
    hp_df = ctx["tables"]["hyperparameter_tuning"]
    tv = ctx["summary"]["threshold_validation"]
    tr = ctx["traced"]

    # Live 10-generator parameter table from ieee39_data.py
    gen_lines = []
    for g in gens:
        pmax_20 = min(1.20 * g["P_mw"], g["S_mva"])
        p_cap = (g["S_mva"] ** 2 - g["Q_mvar"] ** 2) ** 0.5
        gen_lines.append(
            f"| {g['unit']} ({g['name']}) | Bus {g['bus']} | {g['type']} | {g['S_mva']:.0f} | {g['P_mw']:.1f} | {g['Q_mvar']:.1f} | {g['H']:.1f} | {g['Xdp']:.4f} | {g['R_sys_pu']:.5f} | {pmax_20:.1f} | {p_cap:.1f} |"
        )
    gen_table = "\n".join(gen_lines)

    # Live Approach B invariance table
    ab_lines = []
    for r in ab_rows:
        ab_lines.append(
            f"| {r['p_ren_pct']:.0f}% | {r['alpha']:.4f} | {r['h_tot_s']:.2f} | {r['d_tot_pu']:.2f} | {r['k_tot_pu']:.1f} | {r['omega_n_rad_s']:.5f} | {r['zeta']:.5f} | {r['omega_n_drift_pct']:+.2f}% | {r['zeta_drift_pct']:+.2f}% |"
        )
    ab_table = "\n".join(ab_lines)

    # Live rating-basis table
    rb_lines = []
    for _, row in rb.iterrows():
        rb_lines.append(
            f"| {row['Rating_Basis']} | {int(row['Secure_Count'])} | {int(row['Saturated_Scenarios'])} | {int(row['Non_Arresting_Count'])} | {int(row['Non_Arresting_At_Max_Load'])} | {int(row['Label_Flips_vs_Shipped'])} ({int(row['Label_Flips_ID'])} ID) | {float(row['Max_Nadir_Deepening_Hz']):.4f} | {float(row['Lowest_Nadir_Hz']):.4f} |"
        )
    rb_table = "\n".join(rb_lines)

    # Live hyperparameter tuning summary
    hp_lines = []
    for _, row in hp_df.iterrows():
        hp_lines.append(
            f"| {row['Model']} | {row['Task']} | {int(row['N_Candidates'])} | `{row['Selected_Params']}` | {float(row['Best_Val_Score']):.6f} |"
        )
    hp_table = "\n".join(hp_lines)

    # Live threshold validation summary for Calibrated Ridge Platt
    crp = tv["models"]["calibrated_ridge_platt"]
    th_keys = ["Bayes_Ratio_1", "Bayes_Ratio_5", "Bayes_Ratio_10", "Bayes_Ratio_20", "Val_Zero_Missed_Safe"]
    th_lines = []
    for ck in th_keys:
        v = crp[ck]
        th_lines.append(
            f"| `{ck}` | {v['tau_selected']:.4f} | {v['oof_missed_insecure']}/{tv['n_oof_insecure']} | {v['oof_fnr_cp95_upper']*100:.2f}% | {v['id_test_missed_insecure']}/{ds['splits']['test']['insecure_count']} | {v['id_test_false_alarms']} | {v['ood_all_missed_insecure']}/{ds['splits']['ood_all']['insecure_count']} | {v['ood_all_false_alarms']} |"
        )
    th_table = "\n".join(th_lines)

    return f"""# Chapter 3 — Scientific Methodology (Complete Equations, Assumptions & Limits)

This chapter walks rigorously through every physical, mathematical, and statistical equation implemented in `pmu_fsa`. Every equation is accompanied by a plain-English translation, complete symbol definitions with units, its exact `file:line` code anchor, and its explicit validity limits.

---

## 3.1 IEEE 39-Bus 50 Hz Benchmark & 10-Generator Parameter Table

The test network is the classical **IEEE 39-bus, 10-machine, 46-branch New England system** (`[2]`, `[3]`) parameterized at **$f_0 = {env["nominal_freq_hz"]:.1f}\\text{{ Hz}}$** ($\\omega_0 = 2\\pi f_0 = 314.159\\text{{ rad/s}}$), **$S_{{\\text{{base}}}} = 100.0\\text{{ MVA}}$**, **$19$ PQ loads** totaling `{ds["base_load_mw"]:.1f} MW` and `{ds["base_load_mvar"]:.1f} MVAR` at $\\lambda = 1.00$, nominal scheduled generation `{ds["base_gen_mw"]:.1f} MW` (Newton–Raphson solved active generation `6,192.30 MW` including $42.2\\text{{ MW}}$ transmission $I^2R$ losses), and **3 coherent areas**:
- **Area 1 (South, 9 buses):** `{ctx["area_partition"][1]}`
- **Area 2 (Central, 15 buses):** `{ctx["area_partition"][2]}`
- **Area 3 (North, 15 buses):** `{ctx["area_partition"][3]}`
- **Monitored Inter-Area Tie-Lines:** `(4, 5)`, `(1, 39)`, and `(16, 17)`.

Unlike the original infinite-intertie New England variant where Bus 39 represents the huge US/Canada interconnection ($H_{{39}} = 500.0\\text{{ s}}$), our default regional benchmark (`macro_intertie = false`) models Bus 39 as a realistic **regional thermal station** ($H_{{39}} = {env["h39_s"]:.1f}\\text{{ s}}$, $X'_d = 0.0400\\text{{ pu}}$), yielding base aggregate inertia **$H_{{\\text{{tot}}}} = {env["h_tot_base_s"]:.1f}\\text{{ s}}$** on $100\\text{{ MVA}}$ base.

> **[Verified Project Result]** **Live 10-Machine Benchmark Parameters** (extracted directly from `src/pmu_fsa/simulation/ieee39_data.py:74-135`; uniform $D_i = 2.0\\text{{ pu}}$, $R_i = 0.05$, $T_{{g,i}} = {env["governor_tg_s"]:.2f}\\text{{ s}}$):

| Unit | Bus | Plant Type | <i>S</i><sub><i>i</i></sub> (MVA) | <i>P</i><sub><i>m</i>0</sub> (MW) | <i>Q</i><sub>0</sub> (MVAR) | <i>H</i><sub><i>i</i></sub> (s) | <i>X</i>&prime;<sub><i>d,i</i></sub> (pu) | <i>R</i><sub>sys,<i>i</i></sub> (pu) | <i>P</i><sub>max</sub> (20% MVA, MW) | &radic;(<i>S</i><sub><i>i</i></sub><sup>2</sup> &minus; <i>Q</i><sub>0</sub><sup>2</sup>) (MW) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{gen_table}

---

## 3.2 Newton–Raphson AC Power Flow & Constant-$E'$ Initialization

Before simulating time $t \\ge 0$, we must find the exact steady-state bus voltage magnitudes $|V_k|$ and phase angles $\\theta_k$ ($k = 1, \\dots, 39$) where every bus satisfies active and reactive power balance:

$$P_k(\\mathbf{{V}}, \\mathbf{{\\theta}}) = |V_k| \\sum_{{m=1}}^{{39}} |V_m| \\big(G_{{km}}\\cos\\theta_{{km}} + B_{{km}}\\sin\\theta_{{km}}\\big) = P_{{g,k}} - P_{{L,k}},$$
$$Q_k(\\mathbf{{V}}, \\mathbf{{\\theta}}) = |V_k| \\sum_{{m=1}}^{{39}} |V_m| \\big(G_{{km}}\\sin\\theta_{{km}} - B_{{km}}\\cos\\theta_{{km}}\\big) = Q_{{g,k}} - Q_{{L,k}},$$

where $Y_{{km}} = G_{{km}} + j B_{{km}}$ is the $(k,m)$ entry of the $39 \\times 39$ bus admittance matrix $\\mathbf{{Y}}_{{\\text{{bus}}}}$ (`build_ybus`, `dynamic_engine.py:37-62`), $\\theta_{{km}} = \\theta_k - \\theta_m$, Bus 31 is the slack bus ($|V_{{31}}| = 0.9820\\text{{ pu}},\\ \\theta_{{31}} = 0$), generator buses `30, 32–39` are PV buses, and the remaining 29 buses are PQ buses.

**Plain-English Meaning:** `solve_power_flow()` (`dynamic_engine.py:65-201`) linearizes these nonlinear equations via the Jacobian matrix $\\mathbf{{J}}$ and iterates Newton–Raphson until maximum power mismatch falls below **$10^{{-11}}\\text{{ pu}}$** (less than $10^{{-9}}\\text{{ MW}}$!). From the converged terminal phasors $V_i = |V_i|e^{{j\\theta_i}}$ and generator outputs $P_{{g,i}} + j Q_{{g,i}}$, each machine's **constant internal transient voltage** $E'_i\\angle\\delta_{{0,i}}$ behind transient reactance $X'_{{d,i}}$ is computed exactly:

$$I_{{g,i}} = \\left(\\frac{{P_{{g,i}} + j Q_{{g,i}}}}{{V_i}}\\right)^*, \\qquad E'_i\\angle\\delta_{{0,i}} = V_i + j X'_{{d,i}} I_{{g,i}}.$$

Because $\\delta_{{0,i}}$ is initialized from the converged AC power flow, a flat no-disturbance run holds **$0.0000\\text{{ Hz}}$ drift** (verified to $1.42 \\times 10^{{-14}}\\text{{ Hz}}$!).

---

## 3.3 Kron Reduction & the 6-Iteration $t_0^+$ Constant-$P$ Load Conductance Update

![Network-to-Dynamics Kron Reduction Pipeline](diagrams/kron_reduction_flow.svg)
*Figure 3.1: From 39-bus Newton–Raphson AC power flow through Schur-complement Kron reduction and the 6-iteration $t_0^+$ constant-$P$ active-load conductance recalibration (`|V|^2 >= 0.65`) to adaptive `RK45` integration and Brent nadir refinement.*

**1. Pre-fault Kron Reduction (`compute_kron_reduction`, `dynamic_engine.py:204-288`).** Each PQ load at bus $k$ is converted to an equivalent constant shunt admittance at pre-fault voltage $V_{{0,k}}$:
$$Y_{{L,k}} = \\frac{{P_{{L,k}} - j Q_{{L,k}}}}{{|V_{{0,k}}|^2}} = G_{{L,k}} + j B_{{L,k}}.$$
Each generator $i$ connects to its terminal bus via Norton admittance $y_{{g,i}} = 1 / (j X'_{{d,i}})$. Eliminating all 39 network buses via the Schur complement yields the $10 \\times 10$ reduced admittance matrix $\\mathbf{{Y}}_{{\\text{{red}}}} = \\mathbf{{Y}}_{{GG}} - \\mathbf{{Y}}_{{GN}}\\mathbf{{Y}}_{{NN}}^{{-1}}\\mathbf{{Y}}_{{NG}}$ and voltage reconstruction matrix $\\mathbf{{K}} = -\\mathbf{{Y}}_{{NN}}^{{-1}}\\mathbf{{Y}}_{{NG}} \\in \\mathbb{{C}}^{{39 \\times 10}}$. At any rotor angle vector $\\mathbf{{\\delta}}(t)$, electrical power output of generator $i$ is:

$$P_{{e,i}}(\\mathbf{{\\delta}}) = \\sum_{{j=1}}^{{10}} |E'_i||E'_j| \\Big(G_{{\\text{{red}},ij}}\\cos(\\delta_i - \\delta_j) + B_{{\\text{{red}},ij}}\\sin(\\delta_i - \\delta_j)\\Big),$$

and all 39 substation bus voltage phasors reconstruct instantaneously as $\\mathbf{{V}}_{{\\text{{bus}}}}(t) = \\mathbf{{K}}\\mathbf{{E}}'(t)$.

**2. Post-Disturbance Trip & 6-Iteration $t_0^+$ Constant-$P$ Conductance Update (`_build_post_disturbance_kron`, `dynamic_engine.py:457-512`).** At $t_0 = 1.0\\text{{ s}}$, generator $j$ loses fraction $\\eta \\in \\{{0.40, 0.70, 1.00\\}}$:
- For a **complete trip** ($\\eta = 1.00$), generator $j$'s Norton admittance $y_{{g,j}}$ is deleted from $\\mathbf{{Y}}_{{NN,\\text{{post}}}}$, its active state is zeroed, and $H_j$ is excluded from post-fault COI inertia weighting.
- For a **partial multi-unit plant trip** ($\\eta \\in \\{{0.40, 0.70\\}}$), $y_{{g,j}}, H_j, D_j, P_{{m0,j}}, R_{{\\text{{sys}},j}}^{{-1}}, P_{{m,j}}(t_0^+)$ all scale by $(1 - \\eta)$.
- **Crucial Physical Nuance (Explicitly Disclosed):** Immediately at $t_0^+$, disconnecting a major generator sags nearby bus voltages $|V_{{\\text{{post}}}}|$. Pure constant-impedance loads ($P_L \\propto |V|^2$) would artificially shed hundreds of megawatts simply because voltage dipped! To prevent unrealistic load collapse while keeping fast ODE integration, `_build_post_disturbance_kron()` executes **6 fixed-point iterations** recalibrating active-load conductances while holding reactive susceptances $B_{{L,k}}$ at their pre-fault values:
  $$G_{{L,k}}^{{(r+1)}} = \\frac{{P_{{L,k}}}}{{\\max\\big(|V_{{\\text{{post}},k}}^{{(r)}}|^2,\\; 0.65\\big)}}, \\qquad r = 0, 1, \\dots, 5.$$
  The denominator floor $0.65$ corresponds to a voltage floor of **$\\sqrt{{0.65}} \\approx 0.8062\\text{{ pu}}$**. After iteration 6, $\\mathbf{{Y}}_{{\\text{{red,post}}}}$ and $\\mathbf{{K}}_{{\\text{{post}}}}$ are locked as a fixed constant-impedance network for $t > t_0$.

> **[Assumptions & Where the Analogy Stops]** On the most severe Bus 39 $1.10\\times$-load complete outage (`1,100 MW`), the 6 fixed-point iterations leave residual conductance mismatch $\\max|\\Delta g| \\approx 0.103\\text{{ pu}}$ and voltage dip below $0.8062\\text{{ pu}}$ provides $\\sim 542.6\\text{{ MW}}$ of instantaneous voltage-dependent load relief—which physically explains why Bus 39's `1,100 MW` trip yields a slightly shallower nadir than Bus 38's `913 MW` trip! Documenting this exact mechanism ensures complete physical honesty.

---

## 3.4 3-State Machine-Governor ODE, Non-Windup Ceiling & MVA-vs.-Capability Sensitivity

Each synchronous generator $i \\in \\{{1, \\dots, 10\\}}$ evolves according to **3 coupled ordinary differential equations** ($30$ states total; `_rhs_segment`, `dynamic_engine.py:534-615`):

$$\\frac{{d\\delta_i}}{{dt}} = \\omega_0\\,\\Delta\\omega_i \\qquad [\\text{{rad/s}}],$$
$$\\frac{{d\\Delta\\omega_i}}{{dt}} = \\frac{{1}}{{2 H_i}}\\Big(P_{{m,\\text{{eff}},i}} - P_{{e,i}}(\\mathbf{{\\delta}}) - D_i\\,\\Delta\\omega_i\\Big) \\qquad [\\text{{pu/s}}],$$
$$P_{{m,\\text{{eff}},i}} = \\operatorname{{clip}}(P_{{m,i}},\\ 0,\\ P_{{\\max,i}}), \\qquad P_{{\\max,i}} = \\min\\Big((1 + m)|P_{{m0,i}}|,\\; S_i\\Big),$$
$$\\frac{{dP_{{m,i}}}}{{dt}} = \\begin{{cases}} 0, & \\text{{if }} (P_{{m,i}} \\ge P_{{\\max,i}} \\text{{ and }} u_i > 0) \\text{{ or }} (P_{{m,i}} \\le 0 \\text{{ and }} u_i < 0), \\\\ u_i, & \\text{{otherwise}}, \\end{{cases}}$$
$$u_i = \\frac{{1}}{{T_{{g,i}}}}\\left(P_{{m0,i}} - \\frac{{\\Delta\\omega_i}}{{R_{{\\text{{sys}},i}}}} - P_{{m,i}}\\right) \\qquad [\\text{{pu/s}}].$$

**Plain-English Symbol Check:**
- $\\delta_i$ (`rad`): internal rotor electrical angle.
- $\\Delta\\omega_i = (f_i - f_0)/f_0$ (`pu`): per-unit rotor speed deviation ($-0.01\\text{{ pu}} = -0.50\\text{{ Hz}}$ at $50\\text{{ Hz}}$).
- $P_{{m,i}}$ (`pu`): turbine mechanical power state; $P_{{m,\\text{{eff}},i}}$ is applied mechanical power clipped to $[0, P_{{\\max,i}}]$.
- **Post-Lag Non-Windup Anti-Windup Limit:** Notice carefully that the **command** $P_{{m0,i}} - \\Delta\\omega_i / R_{{\\text{{sys}},i}}$ is *unclipped* inside $u_i$, while the **output integrator** freezes $\\dot{{P}}_{{m,i}} = 0$ whenever $P_{{m,i}}$ reaches $[0, P_{{\\max,i}}]$ and $u_i$ tries to push further outside. This prevents integrator windup *and* hits the valve ceiling in finite time—distinct from pre-lag setpoint clipping (which only approaches $P_{{\\max}}$ asymptotically). Because adaptive `RK45` steps can step fractionally across the switching boundary before clipping, Check 15 verifies both: applied $P_{{m,\\text{{eff}},i}}$ has **`{ds["max_pm_over_nameplate_mw"]:.1f} MW` excess** over nameplate and $P_{{\\max}}$ (`0` violations), and pre-clip state overshoot stays below **`{ds["max_pm_excess_pu"]:.4f} pu`** (tolerance `{ds["max_pm_excess_tolerance_pu"]:.2f} pu`).

### Nameplate MVA vs. Strict MW Capability ($\\sqrt{{S_i^2 - Q_{{0,i}}^2}}$) Sensitivity

In our primary dataset, each generator's active ceiling uses $S_i$ (MVA treated as MW at unity power factor). What happens if we tighten every unit's cap to its strict pre-fault MW capability $\\sqrt{{S_i^2 - Q_{{0,i}}^2}}$? Our reserve study (`run_reserve_study.py:356-402`) re-simulates all 750 contingencies under both bases:

> **[Verified Project Result]** **Rating-Basis Sensitivity at $20\\%$ Reserve Margin (`results/tables/rating_basis_sensitivity.csv`)**:

| Rating Basis | Secure / 750 | Saturated | Non-Arresting | Non-Arrest @ 1.10× | Label Flips (ID) | Max Nadir Deepening (Hz) | Lowest Nadir (Hz) |
|---|---:|---:|---:|---:|---|---:|---:|
{rb_table}

Notice the physical honesty: at $0.70\\text{{–}}1.00\\times$ load, *zero* contingencies fail to arrest under either basis; at $1.10\\times$ load, reactive output $Q_0$ trims active headroom enough to cause `17` non-arresting trajectories and `6` security label flips (`2` in ID `train`). And at $1.20\\times$ load, Bus 33 already requires $758.4\\text{{ MW}} > 750\\text{{ MVA}}$ pre-fault (infeasible dispatch!), proving why our benchmark envelope stops at $1.10\\times$ load.

---

## 3.5 Approach B Uniform Renewable Displacement & Exact Analytical Invariance Proof

Converter-interfaced solar/wind generation operating in grid-following (GFL) constant-power mode contributes zero physical rotational inertia ($H_{{\\text{{vir}}}} = 0$) and zero primary droop. Under **Approach B** (`apply_renewable_displacement`, `renewables.py:47-153`), we displace non-slack synchronous capacity by fraction $\\alpha$ while keeping pre-fault AC dispatch and disturbance MW constant:

$$\\alpha = \\frac{{p_{{\\text{{ren}}}} \\cdot P_{{\\text{{load,base}}}}}}{{\\sum_{{i \\ne 31}} P_{{m0,i}}}} = \\frac{{p_{{\\text{{ren}}}} \\cdot {ds["base_load_mw"]:.1f}}}{{{ds["displaced_gen_mw"]:.1f}}},$$
$$H_{{\\text{{eff}},i}} = (1 - \\alpha) H_i, \\qquad D_{{\\text{{eff}},i}} = (1 - \\alpha) D_i, \\qquad R_{{\\text{{sys,eff}},i}}^{{-1}} = (1 - \\alpha) R_{{\\text{{sys}},i}}^{{-1}} \\quad (\\forall i \\ne 31),$$

while the slack unit at Bus 31 remains undisplaced ($\\text{{scale}} = 1.0$) to preserve power-flow convergence.

### Exact Analytical Proof of Approximate $(\\omega_n, \\zeta)$ Invariance (and the Bus 31 Nuance!)

Aggregate all 10 machines into a single equivalent unsaturated System Frequency Response (SFR) pair with $H_{{\\text{{eff}}}} = \\sum H_i$, $D_{{\\text{{eff}}}} = \\sum D_i$, $K_{{\\text{{eff}}}} = \\sum R_{{\\text{{sys}},i}}^{{-1}}$, and common $T_g = 4.20\\text{{ s}}$. Eliminating $P_m$ from the 2-state linear ODE gives the classic damped second-order equation:

$$2 H_{{\\text{{eff}}}} T_g \\frac{{d^2 \\Delta\\omega}}{{dt^2}} + \\big(2 H_{{\\text{{eff}}}} + D_{{\\text{{eff}}}} T_g\\big)\\frac{{d\\Delta\\omega}}{{dt}} + \\big(D_{{\\text{{eff}}}} + K_{{\\text{{eff}}}}\\big)\\Delta\\omega = -\\Delta P,$$

whose natural frequency $\\omega_n$ and damping ratio $\\zeta$ are:

$$\\omega_n = \\sqrt{{\\frac{{D_{{\\text{{eff}}}} + K_{{\\text{{eff}}}}}}{{2 H_{{\\text{{eff}}}} T_g}}}}, \\qquad \\zeta = \\frac{{2 H_{{\\text{{eff}}}} + D_{{\\text{{eff}}}} T_g}}{{2\\sqrt{{2 H_{{\\text{{eff}}}} T_g (D_{{\\text{{eff}}}} + K_{{\\text{{eff}}}})}}}}.$$

**Watch what happens if EVERY unit scaled by $(1 - \\alpha)$:** the factor $(1 - \\alpha)$ appears linearly in BOTH the numerator AND denominator of $\\omega_n$ and $\\zeta$, **canceling out identically!** Only the response *amplitude* scales by $(1 - \\alpha)^{{-1}}$, while the *shape and timing* ($t_{{\\text{{nadir}}}}$) stay fixed—making $f_{{\\text{{nadir}}}}$ an almost exact linear function of early causal measurements until governors hit $P_{{\\max,i}}$!

Because Bus 31 (slack) is **not** displaced, $(1 - \\alpha)$ cancellation is *approximate* rather than exact. Let us compute the exact drift live from `ieee39_data.py`:

> **[Verified Project Result]** **Exact Approach B Aggregate $(\\omega_n, \\zeta)$ Across 0%–50% RES** (live computation from `ieee39_data.py`, demonstrating the exact **`+0.26%` / `-0.17%`** Bus 31 undisplaced nuance):

| Target <i>p</i><sub>ren</sub> | Non-Slack &alpha; | <i>H</i><sub>eff</sub> (s) | <i>D</i><sub>eff</sub> (pu) | <i>K</i><sub>eff</sub> (pu) | &omega;<sub><i>n</i></sub> (rad/s) | &zeta; | &omega;<sub><i>n</i></sub> Drift vs. 0% | &zeta; Drift vs. 0% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{ab_table}

Across the entire $0\\%\\text{{–}}50\\%$ RES span, $\\omega_n$ shifts by at most **`+0.26%`** and $\\zeta$ by at most **`-0.17%`** (`< 0.3%`)! That tiny Bus 31 residual explains why `t_nadir` varies smoothly while amplitude scales nearly linearly—providing the exact mathematical root cause of Ridge's dominance at $20\\%$ spinning reserve!

---

## 3.6 Dense Continuous COI Nadir vs. Bus-Count PMU Frequency Gap

1. **Ground-Truth Label (`dynamic_engine.py:862-905`):** Ground-truth Center-of-Inertia frequency averages post-fault online rotor speeds weighted by each unit's effective inertia:
   $$f_{{\\text{{COI}}}}(t) = f_0 \\left(1 + \\frac{{\\sum_{{i \\in \\mathcal{{G}}_{{\\text{{post}}}}}} H_{{\\text{{post}},i}}\\,\\Delta\\omega_i(t)}}{{\\sum_{{i \\in \\mathcal{{G}}_{{\\text{{post}}}}}} H_{{\\text{{post}},i}}}}\\right).$$
   Rather than picking the minimum on the coarse $20\\text{{ ms}}$ grid, `DynamicSimulator` evaluates the continuous quartic `RK45` dense output `sol_post.sol(t)` inside `scipy.optimize.minimize_scalar(..., method="bounded")` (Brent's method). Across all 750 scenarios, discrete 50-fps vs. continuous dense nadir differs by only **`{coi["all"]["dense_vs_50fps_delta_mean_mhz"]:.4f} mHz`** mean (**`{coi["all"]["dense_vs_50fps_delta_max_mhz"]:.4f} mHz`** max), while nadir timing shifts by **`{coi["all"]["dense_vs_50fps_time_delta_mean_ms"]:.2f} ms`** mean (**`{coi["all"]["dense_vs_50fps_time_delta_max_ms"]:.2f} ms`** max, half a frame).
2. **Online PMU Reconstruction (`pmu_recorder.py:163-214`):** Real control-room PMUs cannot read hidden rotor speeds or live unit inertias $H_{{\\text{{post}},i}}$! Instead, `estimate_pmu_system_frequency()` reconstructs wide-area frequency solely from observed bus frequencies via bus-count area weighting:
   $$f_{{\\text{{sys,pmu}}}}(t_k) = \\frac{{1}}{{39}}\\sum_{{a=1}}^{{3}} w_a \\left(\\frac{{1}}{{|\\mathcal{{B}}_{{\\text{{obs}},a}}|}}\\sum_{{b \\in \\mathcal{{B}}_{{\\text{{obs}},a}}}} f_{{\\text{{bus}}}}(t_k, b)\\right), \\qquad (w_1, w_2, w_3) = (9, 15, 15).$$
   By Milano & Ortega's Frequency Divider theory (`[25]`), bus frequencies are electrical-distance-weighted mixtures of rotor speeds rather than inertia-weighted COI. Across all 750 scenarios over $[1, 2]\\text{{ s}}$, this structural **COI-vs.-PMU gap** averages **`{coi["all"]["window_rmse_mean_mhz"]:.2f} mHz` RMSE** (ID-All `{coi["id_all"]["window_rmse_mean_mhz"]:.2f} mHz`, OOD-All `{coi["ood_all"]["window_rmse_mean_mhz"]:.2f} mHz`, OOD-RES `{coi["ood_res"]["window_rmse_mean_mhz"]:.2f} mHz`, max `{coi["all"]["window_rmse_max_mhz"]:.2f} mHz`)—explaining the $\\sim 3\\text{{–}}5\\text{{ mHz}}$ irreducible physical floor of PMU-only prediction!

---

## 3.7 Complete Decoding of All 14 Canonical Causal Features

Every model receives the exact same **14 strictly causal PMU features** computed exclusively over $W = [t_0, t_0 + T_{{\\text{{obs}}}}]$ (`src/pmu_fsa/features/extractor.py:68-83`, zero access to `metadata` or `raw_sim/`):

| # | Feature Name | Exact Mathematical Formula on <i>W</i> = [<i>t</i><sub>0</sub>, <i>t</i><sub>0</sub> + <i>T</i><sub>obs</sub>] | Units | Physical Role & Noise Behavior |
|---:|---|---|---|---|
| 1 | `rocof_init` | $\\operatorname{{OLS\\_slope}}(t, f_{{\\text{{sys,pmu}}}})$ on $[t_0, \\min(t_0 + 0.10, t_{{\\text{{end}}}})]$ | $\\text{{Hz/s}}$ | Initial inertial decay slope $\\propto -\\Delta P f_0 / (2 H_{{\\text{{eff}}}})$ (6 points at 50 fps) |
| 2 | `rocof_peak_neg` | $\\min_{{t \\in W}} \\operatorname{{rocof}}_{{\\text{{5pt}}}}(t)$ | $\\text{{Hz/s}}$ | Steepest downward instantaneous 5-point causal backward OLS ROCOF |
| 3 | `rocof_end` | $\\operatorname{{rocof}}_{{\\text{{5pt}}}}(t_0 + T_{{\\text{{obs}}}})$ | $\\text{{Hz/s}}$ | Instantaneous 5-pt ROCOF right at the decision boundary (shows how close to arrest!) |
| 4 | `rocof_mean` | $\\operatorname{{OLS\\_slope}}(t, f_{{\\text{{sys,pmu}}}})$ over full $W$ | $\\text{{Hz/s}}$ | Window-wide average slope ($51$ points at $1.0\\text{{ s}}$; ultra-low noise variance!) |
| 5 | `freq_drop_end` | $f_{{\\text{{sys,pmu}}}}(t_0 + T_{{\\text{{obs}}}}) - f_{{\\text{{sys,pmu}}}}(t_0)$ | $\\text{{Hz}}$ | Net wide-area frequency drop from fault onset to window end (Rank #2 importance!) |
| 6 | `freq_drop_max` | $\\min_{{t \\in W}} f_{{\\text{{sys,pmu}}}}(t) - f_0$ | $\\text{{Hz}}$ | Deepest wide-area excursion below nominal $50.0\\text{{ Hz}}$ (Rank #3 importance) |
| 7 | `freq_dev_integral` | $\\int_{{t_0}}^{{t_0+T_{{\\text{{obs}}}}}} (f_{{\\text{{sys,pmu}}}}(t) - f_0)\\,dt$ | $\\text{{Hz}}\\cdot\\text{{s}}$ | Cumulative kinetic-energy deficit driving primary droop (**Rank #1 importance!**) |
| 8 | `bus_drop_worst` | $\\operatorname{{nanmin}}_{{t \\in W,\\ b \\in \\mathcal{{B}}_{{\\text{{obs}}}}}} (f_{{\\text{{bus}}}}(t, b) - f_0)$ | $\\text{{Hz}}$ | Deepest localized bus dip near the tripped generator |
| 9 | `area_freq_spread_max` | $\\max_{{t \\in W}} \\max_{{a,b \\in \\{{1,2,3\\}}}} |\\mu_{{A_a}}(t) - \\mu_{{A_b}}(t)|$ | $\\text{{Hz}}$ | Peak inter-area coherent frequency separation |
| 10 | `bus_freq_std_mean` | $\\operatorname{{mean}}_{{t \\in W}} \\operatorname{{nanstd}}_{{b \\in \\mathcal{{B}}_{{\\text{{obs}}}}}} f_{{\\text{{bus}}}}(t, b)$ | $\\text{{Hz}}$ | Mean spatial frequency dispersion across observed substations |
| 11 | `angle_divergence_max` | $\\max_{{t \\in W}} \\max_{{a,b}} |\\operatorname{{wrap}}_{{180}}(\\Delta\\theta_a(t) - \\Delta\\theta_b(t))|$ | $\\text{{deg}}$ | Peak relative bus phase-angle swing (measures synchronizing stress) |
| 12 | `tie_line_angle_excursion` | $\\max_{{t \\in W}} \\max_{{(a,b) \\in \\mathcal{{T}}_1}} |\\operatorname{{wrap}}_{{180}}(\\Delta\\theta_{{ab}}(t))|$ | $\\text{{deg}}$ | Peak angle swing across tie-lines `(4,5)`, `(1,39)`, `(16,17)` |
| 13 | `freq_curvature_init` | $\\operatorname{{OLS\\_slope}}(t, \\operatorname{{rocof}}_{{\\text{{5pt}}}})$ on $[t_0, \\min(t_0 + 0.20, t_{{\\text{{end}}}})]$ | $\\text{{Hz/s}}^2$ | Early 2nd-derivative deceleration rate as initial oscillations settle |
| 14 | `freq_curvature_mean` | $\\operatorname{{OLS\\_slope}}(t, \\operatorname{{rocof}}_{{\\text{{5pt}}}})$ over full $W$ | $\\text{{Hz/s}}^2$ | Window-wide governor arrest curvature (positive = slowing the fall!) |

> **[Code Anchor]** All 14 features are extracted by `FeatureExtractor` (`src/pmu_fsa/features/extractor.py:68-1047`), with cross-OS float determinism enforced via `quantize_feature()` (`src/pmu_fsa/quantize.py:22-29`, 9 decimals then 6 significant digits). Note that `bus_rocof` and `voltage_magnitudes` are recorded in `data/raw/*.npz` for PMU completeness and TVE checks, but are intentionally excluded from the 14 canonical features.

---

## 3.8 All 10 Nadir Regressors & 9 Security Classifiers

Every regressor enforces physical output bounds $[45.0, 50.5]\\text{{ Hz}}$ (`BaseNadirRegressor`, `regressors.py:46-211`):

1. **Constant Mean Baseline (`mean`, `MeanNadirRegressor`)**: Always predicts training mean $\\bar{{y}}$ (sanity floor, $R^2 \\approx 0$).
2. **Zero-Fit Closed-Form Physics SFR (`physics_sfr`, `PhysicsSFRNadirRegressor`, `regressors.py:233-404`)**: **Zero learned parameters!** Solves the exact non-reheat ($F_H = 0$) single-lag specialization of Anderson & Mirheydar's SFR ODE (`[24]`) across all three analytical branches (underdamped $\\zeta < 1$, critically damped $\\zeta = 1$, overdamped $\\zeta > 1$) using `rocof_init` and `freq_curvature_mean` to infer disturbance magnitude and aggregate inertia/droop parameters.
3. **Poly Swing Surrogate (`analytical`, `AnalyticalSwingNadirRegressor`, `regressors.py:407-470`)**: Physics-informed L2-regularized polynomial model over 3 temporal kinematics (`rocof_init`, `freq_drop_end`, `freq_curvature_mean`) plus their pairwise products/squares and the closed-form parabolic vertex proxy $-r_0^2 / (2\\max(|\\bar{{c}}|, \\epsilon))$!
4. **Ridge Linear Regression (`linear`, `LinearNadirRegressor`, `regressors.py:473-502`)**: `StandardScaler` + `Ridge(alpha)` over all 14 canonical features — **our primary recommended regressor** (convex, OS-deterministic, zero leaf-floor clipping).
5. **Decision Tree (`dt`, `DecisionTreeNadirRegressor`)**: Single CART tree (`max_depth`, `min_samples_leaf`).
6. **Random Forest (`rf`, `RandomForestNadirRegressor`, `[18]`)**: Bagged ensemble of decorrelated CART trees.
7. **Gradient Boosting (`gbdt`, `GradientBoostingNadirRegressor`, `[19]`)**: Sequential squared-error boosted trees.
8. **HistGradientBoosting (`lgbm`, `HistGradientBoostingNadirRegressor`)**: Histogram-binned sklearn gradient boosting (key `"lgbm"` retained for artifact backward compatibility; pure scikit-learn, zero external LightGBM binary required).
9. **Target-Scaled MLP (`mlp`, `MLPNadirRegressor`, `regressors.py:671-718`)**: `StandardScaler` on $\\mathbf{{x}}$ + `TransformedTargetRegressor(regressor=MLPRegressor(solver="lbfgs", ...), transformer=StandardScaler())` on $y$. Scaling $y \\approx 49.5\\text{{ Hz}}$ to zero mean / unit variance is *essential* for clean L-BFGS convergence!
10. **Support Vector Regressor (`svr`, `SVRNadirRegressor`, `regressors.py:721-792`)**: RBF-kernel SVR wrapped in `TransformedTargetRegressor(StandardScaler())`.

**All 9 Security Classifiers (`classifiers.py` & `calibrated_gb.py`):**
- **5 Direct Binary Classifiers** (trained directly on $y_{{\\text{{sec}}}} \\in \\{{0, 1\\}}$): `Logistic Regression` (`logistic_clf`), `Decision Tree` (`dt_clf`), `Random Forest` (`rf_clf`), `Uncalibrated GBDT` (`gbdt_clf`), `HistGradientBoosting` (`lgbm_clf`).
- **4 Two-Stage Regress-Then-Calibrate Classifiers**: `Calibrated Ridge (Platt)` (**recommended**), `Calibrated Ridge (Isotonic)`, `Calibrated GBDT (Platt)`, and `Calibrated GBDT (Isotonic)`.

---

## 3.9 Matched Validation Tuning & Primary Nested Grouped Cross-Validation

![Data-Leakage Firewall and Validation Architecture](diagrams/data_leakage_firewall.svg)
*Figure 3.2: Strict anti-leakage architecture isolating internal ODE states, held-out ID/OOD test splits, 5-fold OOF calibration, disjoint conformal calibration ($N_{{\\text{{cal}}}} = 70$), and nested grouped CV (`LOGO`/`LOLO`/`LORO`).*

**1. Matched Validation Tuning (`scripts/train_models.py:223-620`).** Every tunable model searches $6\\text{{–}}12$ candidate hyperparameter tuples strictly on `train` ($N={ds["splits"]["train"]["count"]}$) $\\to$ `val` ($N={ds["splits"]["val"]["count"]}$) before final equalized refit on `train + val` ($N={ds["splits"]["train_val"]["count"]}$):

> **[Verified Project Result]** **Selected Hyperparameters Strictly on `train -> val` (`results/tables/hyperparameter_tuning.csv`)**:

| Model | Task | Candidates | Selected Hyperparameters | Best Val Score |
|---|---|---:|---|---:|
{hp_table}

**2. Why Nested Grouped CV Is Primary Generalization Evidence (`grouped_cv.py:128-560`).** Because deterministic MD5 splitting over a Cartesian grid leaves **`{ds["id_test_adj_load_neighbor_count"]}/{ds["splits"]["test"]["count"]}` (`{ds["id_test_adj_load_neighbor_pct"]:.1f}%`)** of ID `test` scenarios sitting right next to a $\\pm 0.10\\times$-load neighbor with identical `(gen, loss, RES)` in `train + val`, held-out ID `test` mostly tests *interpolation*. To measure genuine structural generalization, `GroupedCVEvaluator(nested_tune_models=True)` runs three strict grouped schemes across all $N = {ds["id"]}$ ID scenarios with **nested inner `GroupKFold` hyperparameter tuning inside every outer fold**:
- **10-fold LOGO (Leave-One-Generator-Out)**: Holds out an entire power plant (`gen_30` .. `gen_39`) so models must transfer to a bus never tripped during training!
- **3-fold LOLO (Leave-One-Loss-Out)**: Holds out an entire outage fraction (`40%`, `70%`, or `100%`) to test severity extrapolation!
- **3-fold LORO (Leave-One-RES-Out)**: Holds out an entire renewable penetration level (`10%`, `20%`, or `30%`) to test inertia-level transfer!

---

## 3.10 5-Fold OOF Platt & PAVA Calibration, OOF-Locked $\\tau = 0.66$, Clopper–Pearson & Bayes Ratios

**1. Leak-Free 5-Fold Cross-Fitted Calibration (`calibrated_gb.py:28-928`).** Fitting a calibrator on in-sample training predictions overfits because training errors are artificially tiny! Instead, `CalibratedRidgeClassifier` and `CalibratedGBDTClassifier` run **5-fold stratified cross-fitting** on `train + val` ($N_{{\\text{{cal}}}} = {ds["splits"]["train_val"]["count"]}$) to collect honest out-of-fold continuous nadir predictions $s_{{\\text{{oof}},i}} = \\hat{{f}}_{{\\text{{nadir}}}}^{{(-k)}}(\\mathbf{{x}}_i)$, then fit a monotone map $s \\mapsto \\hat{{P}}(y_{{\\text{{sec}}}} = 1 \\mid s)$:
- **Platt Scaling (`[20]`, `calibrated_gb.py:616`)**: Fits `LogisticRegression(C=1e3)` yielding $\\hat{{p}}(s) = (1 + \\exp(-(A s + B)))^{{-1}}$ subject to physical monotonicity $A > 0$. For `Calibrated Ridge (Platt)`: **$A = {tr["platt_a"]:.4f}$, $B = {tr["platt_b"]:.4f}$**, giving $50\\%$ crossover at $-B/A = {tr["platt_midpoint_hz"]:.4f}\\text{{ Hz}}$ (virtually identical to the $49.5000\\text{{ Hz}}$ CERC legal floor!).
- **Pooled PAVA Isotonic (`[21]`, `_pava_isotonic`, `calibrated_gb.py:28-72`)**: Pre-pools ties, enforces non-decreasing step values via Pool-Adjacent-Violators, and collapses constant plateaus (`6` knots, `fallback_used = False`). Because it saturates to exact $0.0$ and $1.0$ on $N = 218$, **Platt scaling** is our operational recommendation (`[22]`).

**2. Validation-Only Locked Safety Threshold $\\tau$, Bayes Cost Ratios & Clopper–Pearson Bounds (`threshold_validation.py:33-490`).** Tuning $\\tau$ on the test set is **threshold leakage** (`[16]`). Instead, we lock $\\tau$ strictly on the $N_{{\\text{{OOF}}}} = {tv["n_oof"]}$ (`{tv["n_oof_insecure"]}` insecure) OOF probabilities via two principled rules:
- **Theoretical Bayes Cost Ratio:** If missing an insecure event (False Negative) costs $C_{{\\text{{FN}}}}$ and a false alarm (False Positive) costs $C_{{\\text{{FP}}}}$, Bayes decision theory yields the exact risk-minimizing threshold:
  $$\\tau_{{\\text{{Bayes}}}} = \\frac{{C_{{\\text{{FN}}}} / C_{{\\text{{FP}}}}}}{{1 + C_{{\\text{{FN}}}} / C_{{\\text{{FP}}}}}} \\in \\{{0.5000,\\ 0.8333,\\ 0.9091,\\ 0.9524\\}} \\quad \\text{{for }} \\frac{{C_{{\\text{{FN}}}}}}{{C_{{\\text{{FP}}}}}} \\in \\{{1, 5, 10, 20\\}}.$$
- **Empirical OOF Zero-Missed-Insecure Rule (`Val_Zero_Missed_Safe`):** Chooses the smallest $\\tau$ achieving $0$ missed insecure cases on OOF (`tau = {tr["tau_locked"]:.2f}` for Calibrated Ridge Platt). Because $0$ misses in $n = {tv["n_oof_insecure"]}$ insecure events does *not* prove true FNR $= 0\\%$, we compute the **exact one-sided 95% Clopper–Pearson upper binomial bound (`[33]`)**:
  $$\\text{{FNR}}_{{\\text{{CP95}}}} = 1 - \\alpha^{{1/n}} = 1 - 0.05^{{1/{tv["n_oof_insecure"]}}} = 2.62\\% \\quad (\\text{{for }} k = 0 \\text{{ misses}}).$$

> **[Verified Project Result]** **OOF-Locked Threshold Evaluation for `Calibrated Ridge (Platt)` (`results/tables/threshold_selection_validation.csv`, Zero Test Tuning)**:

| Selection Criterion | Locked &tau; | OOF Missed | OOF CP95 Upper FNR | ID Test Missed | ID False Alarms | OOD-All Missed | OOD False Alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
{th_table}

---

## 3.11 Distribution-Free Locally-Weighted Split Conformal (`[29]`) & Romano CQR (`[30]`)

1. **Unweighted Split Conformal (`SplitConformalPredictor`, `conformal.py:137-260`, Theorem 2.2 of `[29]`):** Trains `split_base_model_` strictly on proper `train` ($N = {ds["splits"]["train"]["count"]}$), computes absolute residuals $R_i = |y_i - \\hat{{\\mu}}(\\mathbf{{x}}_i)|$ on disjoint `val` ($N_{{\\text{{cal}}}} = {ds["splits"]["val"]["count"]}$), and takes order statistic $k = \\lceil (1 - 0.05)(70 + 1) \\rceil = 68$ ($\\hat{{q}} = R_{{(68)}}$), guaranteeing finite-sample marginal ID coverage $\\ge 68/71 = 95.77\\%$ (modulo mild post-selection dependence because `val` also selects hyperparameters).
2. **Locally-Weighted Split Conformal (`LocallyWeightedSplitConformalPredictor`, `conformal.py:263-552`, Sec. 5.2 / Remark 2.4 of `[29]`):** Computes mean Euclidean distance $\\bar{{d}}_5(\\mathbf{{x}})$ to the 5 nearest proper-training neighbors in train-standardized feature space, normalizes by the training median `train_dist_median_` (`{tr["lw_train_dist_median"]:.4f}`), and defines local scale:
   $$\\hat{{\\sigma}}(\\mathbf{{x}}) = 1 + \\gamma \\cdot \\frac{{\\bar{{d}}_5(\\mathbf{{x}})}}{{\\operatorname{{median}}_{{\\text{{train}}}}(\\bar{{d}}_5)}},$$
   where $\\gamma \\ge 0$ is selected strictly on `train` OOF residuals via Laplace negative log-likelihood (`gamma_ = {tr["lw_gamma"]:.1f}`). Normalized residuals $\\tilde{{R}}_i = |y_i - \\hat{{\\mu}}(\\mathbf{{x}}_i)| / \\hat{{\\sigma}}(\\mathbf{{x}}_i)$ on disjoint `val` yield quantile $\\hat{{q}}_{{\\text{{LW}}}}$, and test intervals scale adaptively as $[\\hat{{\\mu}}(\\mathbf{{x}}) \\pm \\hat{{q}}_{{\\text{{LW}}}}\\hat{{\\sigma}}(\\mathbf{{x}})]$—staying crisp on familiar ID events while automatically widening $+61.9\\%$ under extreme `OOD-RES` domain shift!
3. **Conformalized Quantile Regression (`ConformalizedQuantileRegressor`, `conformal.py:555-734`, Theorem 1 of `[30]`):** Trains lower/upper quantile `HistGradientBoostingRegressor(loss="quantile")` models $\\hat{{q}}_{{0.025}}, \\hat{{q}}_{{0.975}}$ on proper `train` ($N = 148$), computes signed nonconformity scores $E_i = \\max(\\hat{{q}}_{{0.025}}(\\mathbf{{x}}_i) - y_i,\\ y_i - \\hat{{q}}_{{0.975}}(\\mathbf{{x}}_i))$ on disjoint `val` ($N_{{\\text{{cal}}}} = 70$), and shifts both bounds by $Q_{{0.95}}(E)$. Because quantile tree forests have high variance on $N = 148$, GBDT CQR produces much wider bands (`0.3441 Hz` ID) than Locally-Weighted Split Conformal Ridge (`0.0208 Hz` ID).

---

## 3.12 Paired Sign-Flip Permutation Tests & Holm–Bonferroni FWER Control (`[31]`)

For every pairwise comparison between a reference model $A$ and baseline $B$ over $N$ paired scenarios (`statistical_tests.py:102-386`):
1. Compute per-scenario loss differences $d_i = L(y_i, \\hat{{y}}_{{A,i}}) - L(y_i, \\hat{{y}}_{{B,i}})$ ($L = |\\cdot|$ for MAE; $L = (\\cdot)^2$ for Brier) and observed mean difference $\\bar{{d}}_{{\\text{{obs}}}} = \\frac{{1}}{{N}}\\sum d_i$.
2. Draw $B = 2,000$ independent random sign vectors $\\mathbf{{s}}^{{(b)}} \\in \\{{-1, +1\\}}^N$ (`seed = 42`) and compute two-sided permutation $p$-value:
   $$p_{{\\text{{raw}}}} = \\frac{{1 + \\sum_{{b=1}}^{{B}} \\mathbb{{I}}\\big(|\\bar{{d}}^{{(b)}}| \\ge |\\bar{{d}}_{{\\text{{obs}}}}|\\big)}}{{B + 1}}.$$
3. Apply **Holm's (1979) step-down FWER adjustment (`[31]`)** across all $m$ simultaneous baseline comparisons in the family, alongside $2,000$-resample paired bootstrap 95% confidence intervals. Any $p_{{\\text{{Holm}}}} \\ge 0.05$ is explicitly reported as **not statistically significant (`n.s.`)**—and `tests/test_doc_consistency.py` enforces this programmatically across all rendered documents!
"""
