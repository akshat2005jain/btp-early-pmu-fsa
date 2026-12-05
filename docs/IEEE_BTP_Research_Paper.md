# Early PMU-Based Prediction of Frequency Nadir and Security Status in Renewable-Integrated Multi-Area Power Systems Under Limited Observation

**Aditya Jha, Akshat Jain, Arshdeep Singh, and Raj Bathla**  
*Department of Electrical Engineering — Supervised by Dr. Deepak Kumar Gupta*  
*Benchmark Standard: IEEE 39-Bus, 10-Machine Multi-Area System (50.0 Hz Nominal; CERC IEGC 2023 49.50 Hz Floor)*

---

## Abstract

Displacing synchronous thermal and hydro generation with converter-interfaced renewable energy sources (RES) lowers rotational inertia, steepens post-disturbance rate of change of frequency (ROCOF), and shrinks the pre-nadir decision window available to avoid Under-Frequency Load Shedding (UFLS). This paper investigates strictly causal, pre-nadir frequency-security assessment (FSA) from wide-area Phasor Measurement Unit (PMU) streams on a Newton-Raphson-initialized 50.0 Hz IEEE 39-bus, 10-machine benchmark ($N = 750$ generation-loss contingencies spanning $10\%\text{–}50\%$ RES and $0.80\text{–}1.20\times$ load scaling, $N_{\text{ID}} = 270$ in-distribution and $N_{\text{OOD}} = 480$ out-of-distribution). **Our primary empirical finding is a physically grounded negative result for complex nonlinear models under $N-1$ adequate reserves:** at the $N-1$-sized $20\%$ spinning-reserve margin, a physics-informed L2-regularized linear model (Calibrated Ridge) paired with 5-fold cross-fitted Platt/isotonic calibration and locally-weighted split conformal prediction outperforms gradient-boosted trees (GBDT, HistGradientBoosting) and Random Forest across every grouped cross-validation and OOD generalization axis—achieving $4.1\text{ mHz}$ Leave-One-Generator-Out (LOGO), $3.9\text{ mHz}$ Leave-One-Loss-Out (LOLO), $3.1\text{ mHz}$ Leave-One-RES-Out (LORO), and $6.0\text{ mHz}$ OOD-All MAE versus $11.2$ / $22.1$ / $8.8$ / $19.0\text{ mHz}$ for GBDT—while a tuned multilayer perceptron (MLP) collapses under LOGO transfer ($32.5\text{ mHz}$ pooled, $141.4\text{ mHz}$ worst bus). Sweeping the spinning-reserve margin from Unlimited down to $10\%$ physically explains this behavior: reducing reserve to $10\%$ triggers widespread governor valve saturation ($541/750$ contingencies saturated, $65$ non-arresting) and reverses the model ranking (GBDT $38.1\text{ mHz}$, RF $35.3\text{ mHz}$, MLP $34.7\text{ mHz}$ vs. Ridge $105.5\text{ mHz}$ ID MAE). Under $20\%$ reserve at $T_{\text{obs}} = 1.0\text{ s}$ ($100\%$ strictly pre-nadir causal; $1.28\text{ s}$ mean lead time), Calibrated Ridge (Platt) with a validation-locked threshold ($\tau = 0.66$, zero test tuning) achieves $0/52$ ID and $0/480$ OOD missed emergencies, while locally-weighted split conformal intervals maintain $0.0179\text{ Hz}$ ID width ($96.2\%$ coverage) and adapt to $0.0258\text{ Hz}$ OOD width ($90.6\%$ coverage). Matched-noise training eliminates Ridge's noise-mismatch penalty under $5\text{–}20\text{ mHz}$ PMU noise, and end-to-end desktop execution requires $3.29\text{ ms}$ median ($16.4\%$ of one $20\text{ ms}$ 50-fps PMU frame).

**Index Terms—** Phasor Measurement Unit (PMU), frequency nadir prediction, frequency security assessment, low-inertia power systems, probability calibration, split conformal prediction, governor saturation, IEEE 39-bus system.

---

## I. Introduction and Related Work

Instantaneous grid frequency tracks the active-power equilibrium between prime-mover mechanical torque and electrical load [1]. Following a sudden generator outage, stored synchronous kinetic energy supplies the immediate deficit prior to turbine speed-governor response, driving steep frequency decay before arrest at the frequency nadir $f_{\text{nadir}}$ [1], [6]. As converter-interfaced solar and wind resources operating in constant-power grid-following mode displace synchronous units, aggregate inertia drops and identical megawatt trips yield faster ROCOF and deeper excursions, compressing the warning margin before UFLS relays actuate [6], [8], [10].

Conventional SCADA polling ($2\text{–}4\text{ s}$) cannot resolve sub-second post-fault trajectories, whereas GPS-synchronized PMU networks governed by IEEE Std C37.118.1-2011 [4], its dual-logo successor IEC/IEEE 60255-118-1-2018 [32], and IEEE Std C37.118.2-2024 [5] stream bus voltage phasors and frequency at $50\text{ frames/s}$ ($20\text{ ms}$ per frame). Analytical System Frequency Response (SFR) formulations pioneered by Anderson and Mirheydar [24]—and extended to multi-machine closed-form models [26], governor deadband/limiter dynamics [7], and online disturbance-size estimation in renewable-integrated grids [27]—provide transparent physical approximations, while frequency-divider theory [25] links local bus frequencies to generator rotor speeds. However, analytical models require accurate online knowledge of aggregate inertia and governor parameters and incur steady bias when multi-area oscillations or turbine saturation depart from single-machine aggregation.

Data-driven FSA methods span tabular ensembles (Random Forests [18], Gradient Boosted Decision Trees [19]) [8], [10], [28], convolutional neural networks [9], partial-observability architectures using Gramian Angular Fields and ConvNeXt [13] or GAIN missing-data imputation [11], topology-aware market-data pipelines [12], SHAP- and clustering-based explainable DSA [14], [17], and integrated security-control frameworks [15]. Yet comparative benchmarks such as X. Liu et al. [28] and safety-focused audits such as `DSA-SafetyBench` [16] highlight recurring methodological pitfalls: (i) random train/test splits over structured contingency grids inflate interpolation scores while hiding structural transfer failure across unseen contingencies; (ii) direct binary classifiers discard continuous physical margin and yield miscalibrated probabilities [20], [21], [22]; (iii) heuristic uncertainty bands lack finite-sample coverage guarantees provided by split conformal prediction [29] and Conformalized Quantile Regression (CQR) [30]; and (iv) complex nonlinear models are routinely preferred without verifying whether the underlying physics actually exhibit strong nonlinearity under adequate spinning reserves.

To resolve these gaps jointly within a single leak-free, reproducible benchmark, this work makes four specific contributions:
1. **Physical Characterization of Model-Class Selection via Reserve-Adequacy Sweep:** We demonstrate—and explain physically—that under $N-1$ adequate $20\%$ spinning reserve, physics-informed Ridge regression outperforms tree ensembles across every grouped CV and OOD axis while MLP fails under unseen-generator transfer; tightening reserve to $10\%$ induces widespread governor valve saturation that reverses the model ranking, establishing when linear versus nonlinear surrogates are physically justified.
2. **Leak-Free 50 Hz IEEE 39-Bus Benchmark, Dense Nadir Labels & COI-Gap Quantification:** We construct a Newton-Raphson-initialized $750$-scenario benchmark with $N-1$ anti-windup turbine limits ($\max(P_m - P_{\max}) = 0.0\text{ pu}$), continuous dense-integrator nadir refinement, strict `raw_sim`/`raw` channel isolation verified by 15/15 automated checks, and exact quantification of the bus-count PMU versus inertia-weighted COI frequency discrepancy ($3.41\text{ mHz}$ mean RMSE).
3. **Regress-Then-Calibrate Screening & Distribution-Free Locally-Weighted Split Conformal UQ:** We compare two-stage Calibrated Ridge and Calibrated GBDT (5-fold cross-fitted Platt [20] and 6-knot pooled PAVA isotonic [21] calibration) against five direct classifiers, introduce validation-only locked safety threshold selection ($\tau$) with Clopper-Pearson bounds, and evaluate genuine locally-weighted split conformal intervals [29] against unweighted split conformal and GBDT CQR [30].
4. **Unconfounded Operational Stress Testing & Frame-Budget Profiling:** We establish grouped CV (`LOGO`/`LOLO`/`LORO`) as primary generalization evidence and evaluate matched-noise versus clean-mismatch PMU stress ($0\text{–}20\text{ mHz}$), disturbance detection delay ($0\text{–}200\text{ ms}$) with pre-event $1\text{ s}$ baseline correction, observation windows ($0.5\text{–}2.0\text{ s}$), sparse $13/39$-bus PMU observability, $25\text{ fps}$ reporting, and online desktop latency expressed directly as a fraction of one $20\text{ ms}$ 50-fps PMU frame.

---

## II. Problem Formulation and Study Scope

### A. Formal Early Frequency-Security Problem and Regulatory Floor

Consider a multi-area 50.0 Hz AC power network ($N_b = 39$ buses, $A = 3$ coherent areas, $N_g = 10$ synchronous plants, $\omega_0 = 2\pi f_0 = 314.159\text{ rad/s}$). Each contingency $s \in \mathcal{S}$ ($|\mathcal{S}| = 750$) is indexed by pre-fault operating vector $\xi_s = (g_s, \eta_s, p_{\text{ren},s}, \lambda_s)$: tripped generator bus $g_s \in \{30,\dots,39\}$, outage fraction $\eta_s \in \{0.40, 0.70, 1.00\}$, load-referenced renewable share $p_{\text{ren},s} \in [0.10, 0.50]$, and PQ load scale $\lambda_s \in [0.80, 1.20]$. Following outage inception at $t_0 = 1.0\text{ s}$ over horizon $[0, T_{\max}]$ ($T_{\max} = 10.0\text{ s}$), the post-fault ground-truth Center-of-Inertia (COI) frequency is

$$f_{\text{COI}}^{(s)}(t) = f_0 \left( 1 + \frac{\sum_{i \in \mathcal{G}_{\text{post}}} H_{\text{post},i}\,\Delta\omega_i^{(s)}(t)}{\sum_{i \in \mathcal{G}_{\text{post}}} H_{\text{post},i}} \right), \qquad t \ge t_0,$$

where $\mathcal{G}_{\text{post}}$ excludes completely disconnected units ($\eta_s = 1.0$). Continuous nadir regression, calibrated security probability estimation, and binary security classification target:

$$f_{\text{nadir}}^{(s)} = \min_{t \in [t_0, T_{\max}]} f_{\text{COI}}^{(s)}(t), \qquad t_{\text{nadir}}^{(s)} = \arg\min_{t \in [t_0, T_{\max}]} f_{\text{COI}}^{(s)}(t), \qquad y_{\text{sec}}^{(s)} = \mathbb{I}\!\left(f_{\text{nadir}}^{(s)} \ge f_{\text{secure}}\right).$$

**Regulatory Basis for $f_{\text{secure}} = 49.50\text{ Hz}$:** Under the Central Electricity Regulatory Commission (CERC) Indian Electricity Grid Code (IEGC) Regulations, 2023 [6], Reg. 30(1)–(2) defines the nominal frequency as $50.000\text{ Hz}$ with normal allowable operating band $49.900\text{–}50.050\text{ Hz}$. Reg. 29(12), Table 2 sets default Stage-1 UFLS at $49.40\text{ Hz}$ (Stages 2–4: $49.20, 49.00, 48.80\text{ Hz}$), with Note 2 mandating automatic disconnection of pumped-storage hydro pumping and energy storage charging prior to Stage-1 UFR. Annexure-2 (Primary Frequency Response Methodology) explicitly requires the post-contingency frequency nadir to remain at least $0.10\text{ Hz}$ above Stage-1 UFLS—establishing the **$f_{\text{secure}} = 49.50\text{ Hz}$** security floor adopted throughout this study.

**Strict Pre-Nadir Causality Rule:** An online screening engine observes *only* synchronized bus PMU channels $\mathcal{M}_s(T_{\text{obs}}) = \{f_{\text{bus}}(t_k, b), |V(t_k, b)|, \theta(t_k, b)\}_{t_k \in [t_0, t_0 + T_{\text{obs}}],\, b \in \mathcal{B}_{\text{obs}}}$ over causal window $W = [t_0, t_0 + T_{\text{obs}}]$, subject to strict pre-nadir causality $t_0 + T_{\text{obs}} < t_{\text{nadir}}^{(s)} - 10^{-6}\text{ s}$ (yielding warning lead time $t_{\text{lead}}^{(s)} = t_{\text{nadir}}^{(s)} - (t_0 + T_{\text{obs}}) > 0$). From causal feature vector $\mathbf{x}_s \in \mathbb{R}^{14}$, the engine emits point estimate $\hat{f}_{\text{nadir}}^{(s)}$, distribution-free $95\%$ prediction interval $[L_{0.95}^{(s)}, U_{0.95}^{(s)}]$, calibrated security probability $\hat{P}(y_{\text{sec}}^{(s)} = 1 \mid \mathbf{x}_s)$, and binary decision $\hat{y}_{\text{sec}}^{(s)} = \mathbb{I}(\hat{P} \ge \tau)$.

### B. Declared Modeling Scope and Physical Abstractions

To isolate the physics of early pre-nadir predictability and model-class selection cleanly, two standard power-system abstractions are declared upfront as intentional modeling choices with established literature precedent:

1. **Classical 2nd-Order Synchronous Machine with 1st-Order Lag Governor and Anti-Windup $N-1$ Turbine Limits:** Following canonical multi-area electro-mechanical stability formulations [1], [2], [3], [24], [7], each synchronous plant is represented by $3$ coupled differential states $(\delta_i, \Delta\omega_i, P_{m,i})$—a classical constant-transient-EMF ($E'_i$) 2nd-order swing equation paired with a 1st-order speed-governor lag ($T_{g,i} = 4.20\text{ s}$, machine-base droop $R_i = 0.05$, no reheat stage) and dispatch-relative turbine ceiling $P_{\max,i} = (1 + 0.20)|P_{m0,i}|$ enforced with integrator anti-windup. Because single-lag prime-mover dynamics lack the delayed secondary power recovery of multi-stage reheat turbines, simulated frequency nadirs occur $1.78\text{–}2.70\text{ s}$ post-trip ($t_{\text{nadir}} \in [2.78, 3.70]\text{ s}$), earlier than in reheat-dominated thermal fleets.
2. **Uniform Co-Located Renewable Displacement ("Approach B"):** Consistent with analytical and ML low-inertia sensitivity benchmarks [8], [10], [27], converter-interfaced grid-following RES penetration ($H_{\text{vir}} = 0$, zero converter droop) is represented by uniformly scaling synchronous inertia $H_i$, damping $D_i$, and inverse governor droop $R_{\text{sys},i}^{-1}$ by $(1 - \alpha)$ across the nine non-slack generator buses while keeping pre-fault AC power-flow dispatch, transmission line flows, and disturbance megawatt size fixed. This choice has a direct, analytically traceable dynamical consequence: in the unsaturated linear regime, scaling $H_{\text{tot}}$, $D_{\text{tot}}$, and $R_{\text{eq}}^{-1}$ by the same factor $(1-\alpha)$ leaves the aggregate SFR natural frequency $\omega_n$ and damping ratio $\zeta$ invariant to RES penetration while scaling steady-state and nadir deviations proportionally to $(1-\alpha)^{-1}$—until individual governors hit their $P_{\max,i}$ ceiling and inject piecewise nonlinearity.

---

## III. System Model, Dataset Generation, Validation and Causal PMU Features

### A. IEEE 39-Bus 50 Hz Benchmark, N-1 Reserve Sizing and Dense Nadir Labels

The IEEE 39-bus New England test network [2], [3] is implemented on $S_{\text{base}} = 100.0\text{ MVA}$, $f_0 = 50.0\text{ Hz}$ across $39$ substations, $46$ branches ($34$ lines, $12$ transformers), $19$ PQ loads ($6,150.1\text{ MW}$, $1,408.9\text{ MVAR}$ at $\lambda = 1.00$), and three coherent areas (Area 1 South: $9$ buses; Area 2 Central: $15$ buses; Area 3 North: $15$ buses; inter-area tie-lines `4–5`, `1–39`, `16–17`; Fig. 1a). Nominal generation totals $6,192.8\text{ MW}$. To study realistic regional frequency excursions rather than an infinite external intertie ($H_{39} = 500.0\text{ s}$), Bus 39 ($1,000\text{ MW}$, $1,200\text{ MVA}$) is parameterized as a regional thermal station ($H_{39} = 42.0\text{ s}$, $X'_d = 0.0400\text{ pu}$), yielding base synchronous inertia $H_{\text{tot}} = 324.7\text{ s}$ on the $100\text{ MVA}$ base ($H_{\text{tot}}$ decreases from $292.5\text{ s}$ at $10\%$ RES to $163.6\text{ s}$ at $50\%$ RES across the $5,620.0\text{ MW}$ displaced non-slack fleet, with realized generation-referenced penetration $9.93\%\text{–}49.66\%$).

**$N-1$ Spinning-Reserve Sizing:** The largest single-unit outage ($1,000\text{ MW}$ on Bus 39) represents $1,000 / 6192.8 = 16.1\%$ of nominal generation. Setting the primary dispatch-relative spinning-reserve margin to $20\%$ ($P_{\max,i} = 1.20 |P_{m0,i}|$) provides the smallest standard grid-code reserve bracket above the $16.1\%$ $N-1$ adequacy floor, guaranteeing post-contingency arrest across all $750$ contingencies while still exercising realistic turbine saturation in $185/750$ severe outages.

Prior to each simulation, vectorized Newton-Raphson AC power flow converges to $< 10^{-11}\text{ pu}$ mismatch ($0.0000\text{ Hz}$ flat-run drift). Coupled differential equations ($30$ states total) are integrated over two exact segments ($[0, t_0]$ pre-fault and $[t_0, 10.0\text{ s}]$ post-fault) via adaptive Dormand-Prince `RK45` (`rtol = 1e-6`, `atol = 1e-8`) with Schur-complement Kron reduction $\mathbf{Y}_{\text{red}} = \mathbf{Y}_{GG} - \mathbf{Y}_{GN}\mathbf{Y}_{NN}^{-1}\mathbf{Y}_{NG}$ and bus-voltage reconstruction $\mathbf{V}_{\text{bus}}(t) = \mathbf{K}\mathbf{E}'(t)$. Complete unit outages ($\eta = 1.0$) disconnect tripped unit $j$'s Norton admittance from $\mathbf{Y}_{NN,\text{post}}$ and remove $H_j$ from COI weighting; partial multi-unit plant outages ($\eta \in \{0.40, 0.70\}$) scale $y_{g,j}, H_j, D_j, P_{m0,j}, R_{\text{sys},j}^{-1}, P_{m,j}(t_0^+)$ by $(1-\eta)$ (Fig. 2).

**Continuous Dense-Integrator Nadir Labels:** Rather than taking discrete $50\text{ fps}$ samples of $f_{\text{COI}}(t)$, ground-truth $(f_{\text{nadir}}, t_{\text{nadir}})$ are refined via the continuous quartic `RK45` dense output (`solve_ivp(..., dense_output=True)`) plus bounded Brent minimization around the coarse minimum. Across all $750$ scenarios, the $50\text{ fps}$ versus dense-output amplitude difference is tiny (mean $0.0069\text{ mHz}$, P95 $0.0272\text{ mHz}$, max $0.0893\text{ mHz}$), whereas the discrete sampling time offset averages $4.88\text{ ms}$ (max $10.05\text{ ms}$, half a $20\text{ ms}$ frame).

![IEEE 39-bus topology and causal screening architecture](../results/figures/fig01_system_and_architecture.png)
*Fig. 1: (a) IEEE 39-bus, 10-machine, 46-branch 50.0 Hz benchmark ($H_{\text{tot}} = 324.7\text{ s}$) showing Areas 1–3, tie-lines, and the sparse 13-bus PMU subset. (b) Five-stage strictly causal PMU-to-decision screening pipeline.*

![Generation loss and renewable inertia displacement trajectories](../results/figures/fig02_generation_loss_response.png)
*Fig. 2: Simulated 50.0 Hz trajectories showing (a) complete ($100\%$) vs. partial ($70\%, 40\%$) outages, (b) renewable inertia displacement ($10\%, 30\%, 50\%$ RES) crossing $49.50\text{ Hz}$, and (c) 3-area swings versus true COI and PMU-reconstructed $f_{\text{sys,pmu}}(t)$.*

### B. 750-Scenario Dataset, Channel Isolation and 15 Automated Validation Checks

Sweeping $10\text{ generator buses} \times 3\text{ outage fractions } \{0.40, 0.70, 1.00\} \times 5\text{ RES levels } \{10\%\text{–}50\%\} \times 5\text{ load scales } \{0.80\text{–}1.20\}$ yields **750 unique contingencies** spanning $80.0\text{–}1,200.0\text{ MW}$ active power loss, COI nadirs in $[48.2096, 49.9109]\text{ Hz}$ (mean $49.3691\text{ Hz}$, median $49.4223\text{ Hz}$), and $303$ Secure ($40.4\%$) versus $447$ Insecure ($59.6\%$) outcomes (Table I). By convention, the `loss{MW}` token inside `scenario_id` denotes nominal $1.00\times$-load generator loss, whereas the exact load-scaled tripped power is archived in `active_loss_mw` (e.g., nominal `loss830` at $1.20\times$ load trips $1.20\times$ nominal dispatch).

**Strict Channel Isolation:** Internal rotor ODE states (`generator_angles`, `generator_speeds`, `generator_powers`, `coi_frequency`) are confined exclusively to `data/raw_sim/*.npz`. Top-level waveform arrays in `data/raw/*.npz` contain strictly observable PMU channels (`timestamps`, `soc`, `fracsec`, `bus_frequencies`, `bus_rocof`, `voltage_magnitudes`, `voltage_angles`, `pmu_sys_frequency`), while a separate `metadata` dictionary retains scenario provenance and evaluation audit fields (`effective_H_pre`, `active_loss_mw`, `ground_truth_nadir`) that `FeatureExtractor` is programmatically blocked from accessing.

**Automated Verification:** `dataset_validator.py` passes **15/15** checks (`all_passed = True`, SHA-256 `a50b3cf07d19365a8b31e499d157ca786524664be40a28de51427b867ab219ac`): zero duplicate IDs, zero channel leaks, uniform $\Delta t$, COI label consistency, zero partition overlap, canonical 14-column ordering, Check 14 pre-nadir causality (**$750/750$ [$100.0\%$]** strictly causal for $T_{\text{obs}} \in \{0.5, 1.0, 1.5\}\text{ s}$; **$744/750$ [$99.2\%$]** at $T_{\text{obs}} = 2.0\text{ s}$ with **6** documented heavy-load exclusions reaching $t_{\text{nadir}} \le 3.00\text{ s}$), and Check 15 turbine-limit arrest ($\max(P_m - P_{\max}) = 0.0\text{ pu}$, $0$ violations, $185$ saturated, $0$ non-arresting). The full codebase is backed by **274 automated `pytest` tests** (125 unit/integration + 149 end-to-end).

**Table I: Disjoint Scenario-Level Partitioning and Operating Regimes ($N = 750$)**

| Partition | Regime | Operating Domain | $N$ | Share | Secure ($\ge 49.50\text{ Hz}$) | Insecure ($< 49.50\text{ Hz}$) | Mean / Min Nadir (Hz) |
|---|---|---|---:|---:|---:|---:|---|
| `train` | `id` | $\text{RES} \le 30\%$, $\lambda \in \{0.90, 1.00, 1.10\}$ | 148 | 19.7% | 71 (48.0%) | 77 (52.0%) | $49.4612$ / $48.7187$ |
| `val` | `id` | $\text{RES} \le 30\%$, $\lambda \in \{0.90, 1.00, 1.10\}$ | 70 | 9.3% | 34 (48.6%) | 36 (51.4%) | $49.4394$ / $48.7358$ |
| `test` | `id` | Held-Out ID ($\text{RES} \le 30\%$, $\lambda \in [0.90, 1.10]$) | 52 | 6.9% | 21 (40.4%) | 31 (59.6%) | $49.4271$ / $48.8165$ |
| `ood_test` | `ood_res` | Unseen High RES ($40\text{–}50\%$), $\lambda \in [0.90, 1.10]$ | 180 | 24.0% | 49 (27.2%) | 131 (72.8%) | $49.2047$ / $48.2454$ |
| `ood_test` | `ood_load` | $\text{RES} \le 30\%$, Unseen Load $\lambda \in \{0.80, 1.20\}$ | 180 | 24.0% | 95 (52.8%) | 85 (47.2%) | $49.4874$ / $48.7262$ |
| `ood_test` | `ood_combined` | High RES ($40\text{–}50\%$) + Extreme Load $\{0.80, 1.20\}$ | 120 | 16.0% | 33 (27.5%) | 87 (72.5%) | $49.2586$ / $48.2096$ |
| **Total** | **All** | **Full Combinatorial Grid** | **750** | **100.0%** | **303 (40.4%)** | **447 (59.6%)** | **$49.3691$ / $48.2096$** |

### C. PMU Emulation, COI-vs.-PMU Gap and 14 Canonical Causal Features

`PMURecorder` emulates IEEE C37.118.1/.2 [4], [5], [32] streams at $50\text{ fps}$ ($\Delta t = 20\text{ ms}$) or $25\text{ fps}$ with wrap-safe phase-angle interpolation (`[-180, 180)` deg). Without accessing internal rotor speeds or $H_{\text{eff}}$, wide-area frequency is reconstructed from observed bus frequencies via bus-count area weighting:

$$f_{\text{sys,pmu}}(t_k) = \frac{1}{39}\sum_{a=1}^{3} w_a \left(\frac{1}{|\mathcal{B}_{\text{obs},a}|}\sum_{b \in \mathcal{B}_{\text{obs},a}} f_{\text{bus}}(t_k, b)\right), \qquad (w_1, w_2, w_3) = (9, 15, 15).$$

**Bus-Count PMU vs. Inertia-Weighted COI Discrepancy:** Because network bus frequencies follow an electrical-distance-weighted frequency divider [25] rather than exact generator inertia weights, $f_{\text{sys,pmu}}(t)$ differs slightly from true $f_{\text{COI}}(t)$. Over the primary $[1, 2]\text{ s}$ window across all $750$ scenarios, the waveform RMSE averages **$3.41\text{ mHz}$** (ID-All $2.53\text{ mHz}$, OOD-All $3.90\text{ mHz}$, OOD-RES $4.78\text{ mHz}$, max $15.63\text{ mHz}$), and the absolute nadir difference averages $2.52\text{ mHz}$ (max $19.33\text{ mHz}$). This quantified structural floor explains why clean Ridge errors stabilize near $3.1\text{–}6.0\text{ mHz}$.

**Causal 5-Point Backward OLS ROCOF:** Instead of noise-amplifying 2-point finite differences, `compute_causal_rocof` applies a closed-form 5-point causal backward OLS slope ($n \ge 4$, with $2, 3, 4$-point causal warmup): $\widehat{\text{ROCOF}}_n = 0.1\,\text{fps}\,[2(f_n - f_{n-4}) + f_{n-1} - f_{n-3}]$, suppressing ROCOF noise variance by **$99.97\%$** at $\sigma_f = 30\text{ mHz}$ ($0.001616$ vs. $4.6421\text{ (Hz/s)}^2$). Table II summarizes the 14 canonical causal features extracted on $W = [t_0, t_0 + T_{\text{obs}}]$.

**Table II: Canonical 14 Causal Synchrophasor Features Extracted on $W = [t_0, t_0 + T_{\text{obs}}]$**

| # | Feature Name | Mathematical Definition on $W$ | Units | Physical Role |
|---:|---|---|---|---|
| 1 | `rocof_init` | $\text{OLS\_slope}(t, f_{\text{sys,pmu}})$ on $[t_0, \min(t_0+0.10, t_{\text{end}})]$ | $\text{Hz/s}$ | Initial inertial decay rate ($\propto -\Delta P f_0 / 2H_{\text{eff}}$) |
| 2 | `rocof_peak_neg` | $\min_{t \in W} \text{rocof}_{\text{sys,pmu}}(t)$ | $\text{Hz/s}$ | Steepest downward causal 5-pt ROCOF |
| 3 | `rocof_end` | $\text{rocof}_{\text{sys,pmu}}(t_0 + T_{\text{obs}})$ | $\text{Hz/s}$ | Instantaneous ROCOF at decision boundary |
| 4 | `rocof_mean` | $\text{OLS\_slope}(t, f_{\text{sys,pmu}})$ over $W$ | $\text{Hz/s}$ | Noise-resilient window-mean decay slope |
| 5 | `freq_drop_end` | $f_{\text{sys,pmu}}(t_0 + T_{\text{obs}}) - f_{\text{sys,pmu}}(t_0)$ | $\text{Hz}$ | Net wide-area frequency drop at boundary |
| 6 | `freq_drop_max` | $\min_{t \in W} f_{\text{sys,pmu}}(t) - f_0$ | $\text{Hz}$ | Worst wide-area drop below $50.0\text{ Hz}$ |
| 7 | `freq_dev_integral` | $\int_{t_0}^{t_0+T_{\text{obs}}} (f_{\text{sys,pmu}}(t) - f_0)\,dt$ | $\text{Hz}\cdot\text{s}$ | Cumulative kinetic-energy deficit driving droop |
| 8 | `bus_drop_worst` | $\operatorname{nanmin}_{t \in W, b \in \mathcal{B}_{\text{obs}}} (f_{\text{bus}}(t,b) - f_0)$ | $\text{Hz}$ | Deepest localized substation excursion |
| 9 | `area_freq_spread_max` | $\max_{t \in W} \max_{a,b} \lvert\mu_{A_a}(t) - \mu_{A_b}(t)\rvert$ | $\text{Hz}$ | Peak inter-area frequency separation |
| 10 | `bus_freq_std_mean` | $\operatorname{mean}_{t \in W} \operatorname{nanstd}_{b \in \mathcal{B}_{\text{obs}}} f_{\text{bus}}(t,b)$ | $\text{Hz}$ | Mean cross-bus frequency dispersion |
| 11 | `angle_divergence_max` | $\max_{t \in W} \max_{a,b} \lvert\operatorname{wrap}_{180}(\Delta\theta_a - \Delta\theta_b)\rvert$ | $\text{deg}$ | Peak network relative phase-angle stress |
| 12 | `tie_line_angle_excursion` | $\max_{t \in W} \max_{(a,b) \in \mathcal{T}_1} \lvert\operatorname{wrap}_{180}(\Delta\theta_{ab})\rvert$ | $\text{deg}$ | Peak swing across tie-lines `(4,5),(1,39),(16,17)` |
| 13 | `freq_curvature_init` | $\text{OLS\_slope}(t, \text{rocof}_{\text{sys,pmu}})$ on $[t_0, \min(t_0+0.20, t_{\text{end}})]$ | $\text{Hz/s}^2$ | Early 2nd-derivative deceleration curvature |
| 14 | `freq_curvature_mean` | $\text{OLS\_slope}(t, \text{rocof}_{\text{sys,pmu}})$ over $W$ | $\text{Hz/s}^2$ | Window-wide governor arrest curvature |

---

## IV. Proposed Method, Baselines and Validation Protocol

### A. Proposed Method: Calibrated Ridge + Locally-Weighted Split Conformal Prediction

Direct binary classifiers discard continuous physical severity ($49.49\text{ Hz}$ vs. $48.21\text{ Hz}$). Our proposed screening pipeline separates continuous physical nadir regression from probability calibration and conformal uncertainty quantification:

1. **Physics-Informed Regularized Linear Nadir Regressor (`Ridge`):** Fits a train-standardized L2-regularized linear model (`StandardScaler` + `Ridge`, $\alpha$ selected strictly on `val` or inner CV) over the 14 causal PMU features, bounded to physical limits $[45.0, 50.5]\text{ Hz}$. Because early single-lag swing trajectories obey an approximately linear map from initial ROCOF, cumulative frequency integral, and boundary drop to $f_{\text{nadir}}$, global linear weights avoid tree-leaf quantization and extrapolate smoothly beyond training-set nadir floors.
2. **Leak-Free Two-Stage Probability Calibration (`Platt` & Pooled `PAVA Isotonic`):** Using 5-fold stratified out-of-fold (OOF) predictions $s_{\text{oof}} = \hat{f}_{\text{nadir}}(\mathbf{x})$ across `train + val` ($N_{\text{cal}} = 218$, zero `test`/`ood_test` access), continuous nadir scores map monotonically to calibrated probabilities $\hat{P}(y_{\text{sec}} = 1 \mid s)$ via: (i) **Platt scaling** [20] $(1 + \exp(-(As + B)))^{-1}$ subject to physical monotonicity $A > 0$ (learned $A = 74.7372$, $B = -3699.2245$, midpoint $-B/A = 49.4965\text{ Hz}$); and (ii) **PAVA isotonic regression** [21], [22] (`6` knots, `fallback_used = False`).
3. **Locally-Weighted Split Conformal Prediction (Lei et al. [29]):** To deliver distribution-free finite-sample $95\%$ prediction intervals without ad-hoc multipliers, the base regressor fits on proper training set `train` ($N = 148$), and nonconformity scores are calibrated strictly on disjoint `val` ($N_{\text{cal}} = 70$), yielding exact finite-sample quantile index $k = \lceil (1 - \alpha)(N_{\text{cal}} + 1) \rceil = 68$ and nominal ID coverage guarantee $k / (N_{\text{cal}} + 1) = 95.77\%$. To adapt interval widths automatically under covariate shift, we scale residuals by a causal local difficulty estimate $\hat{\sigma}(\mathbf{x}) = (1 + \gamma\,\bar{d}_5(\mathbf{x}))$, where $\bar{d}_5(\mathbf{x})$ is the mean 5-nearest-neighbor Euclidean distance in train-standardized feature space and $\gamma \ge 0$ is selected strictly on `train` OOF residuals via Laplace negative log-likelihood.

### B. Benchmark Baselines with Matched Validation Hyperparameter Tuning

Every tunable model undergoes matched validation hyperparameter selection strictly on `train` ($N=148$) $\to$ `val` ($N=70$) with zero exposure to `test` or `ood_test` (`hyperparameter_tuning.csv`, $6\text{–}12$ candidates per model) before equalized refitting on `train + val` ($N=218$):
- **Physics & Parametric Regressors:** Constant Mean baseline; **Zero-Fit Closed-Form Physics SFR** (Anderson & Mirheydar [24] single-lag ODE analytical nadir with zero learned parameters); **Poly Swing Surrogate** (L2-regularized quadratic + parabolic vertex proxy $-r_0^2/(2\max(|\bar{c}|,\epsilon))$ on 3 temporal features); **Ridge Linear Regression**.
- **Tree, Kernel & Neural Regressors:** **Decision Tree (CART)**; **Random Forest** [18]; **Gradient Boosting (GBDT)** [19]; **HistGradientBoosting (sklearn)**; **MLP Regressor** (`[64, 64]` hidden layers, L2 $\alpha = 0.01$); **SVR (RBF)**.
- **Direct & Calibrated Classifiers:** Five direct binary classifiers (`Logistic Regression`, `Decision Tree`, `Random Forest`, `Uncalibrated GBDT`, `HistGradientBoosting`) alongside two-stage `Calibrated GBDT (Platt / Isotonic)` and `Calibrated Ridge (Platt / Isotonic)`.
- **Uncertainty Baselines:** Unweighted Split Conformal Ridge/GBDT [29], Locally-Weighted Split Conformal GBDT, and **GBDT Conformalized Quantile Regression (CQR)** [30] calibrated on identical disjoint `val` ($N_{\text{cal}} = 70$).

### C. Primary Grouped CV, Statistical Rigor and Validation-Only Threshold Locking

- **Why Grouped CV Is Primary Generalization Evidence:** Deterministic MD5 hashing of the $270$ ID scenarios yields `train`/`val`/`test` splits of $148$/$70$/$52$. However, on a Cartesian contingency grid, **$42/52$ ($80.8\%$)** of ID `test` scenarios share the exact same `(generator bus, loss fraction, RES)` triplet with an adjacent $\pm 0.10\times$ load neighbor in `train + val` (and all $52/52$ share `(bus, loss fraction)`). Consequently, held-out ID `test` primarily measures smooth *interpolation*. We therefore adopt **Grouped Cross-Validation** across all $N = 270$ ID scenarios—**10-fold Leave-One-Generator-Out (LOGO)**, **3-fold Leave-One-Loss-Out (LOLO)**, and **3-fold Leave-One-RES-Out (LORO)** with strict zero group leakage and nested inner regularization tuning—as our **primary generalization benchmark**, complemented by unseen OOD domain shifts (`OOD-RES`, `OOD-Load`, `OOD-Combined`, $N = 480$).
- **Holm-Adjusted Statistical Testing:** All pairwise MAE and Brier comparisons use two-sided paired sign-flip permutation tests with **Holm (1979) step-down FWER adjustment** [31] and $2,000$-resample paired bootstrap 95% CIs (`seed = 42`). Any comparison with $p_{\text{Holm}} \ge 0.05$ is explicitly reported as **not statistically significant**.
- **Calibration Reporting & Validation-Locked Safety Threshold $\tau$:** Probabilistic accuracy is assessed via Brier score [23], 10-bin ECE, and reliability diagrams annotated with exact per-bin sample counts (deliberately omitting MCE from headline `N = 52` tables, where single-sample bins make MCE statistically noisy). To prevent test-set threshold leakage [16], safety decision cutoffs $\tau$ ($\hat{y}_{\text{sec}} = \mathbb{I}(\hat{P} \ge \tau)$) are selected strictly on `train + val` OOF probabilities ($N_{\text{OOF}} = 218$, $113$ insecure) via theoretical Bayes cost ratios $C_{\text{FN}}/C_{\text{FP}} \in \{1, 5, 10, 20\}$ and an empirical OOF zero-missed-insecure rule (`Val_Zero_Missed_Safe`, reporting the exact 95% Clopper-Pearson upper FNR bound), then **locked** and evaluated once on held-out ID `test` and `OOD-All`.

---

## V. Primary Generalization, Calibration and Conformal Uncertainty Results

### A. Primary Grouped Cross-Validation (`LOGO`, `LOLO`, `LORO`)

Table III and Fig. 3 establish the central generalization result across all three disjoint structural transfer axes ($N = 270$ ID scenarios, $T_{\text{obs}} = 1.0\text{ s}$). **Ridge ranks first on every grouped CV axis**, achieving pooled MAE of **$4.1\text{ mHz}$** in LOGO (worst bus `gen_38` = $12.9\text{ mHz}$, $R^2 = 0.9994$), **$3.9\text{ mHz}$** in LOLO (worst `loss_1.00` = $5.8\text{ mHz}$, $R^2 = 0.9995$), and **$3.1\text{ mHz}$** in LORO (worst `res_30pct` = $4.0\text{ mHz}$, $R^2 = 0.9997$), followed closely by Poly Swing Surrogate ($4.4$ / $6.0$ / $3.6\text{ mHz}$).

By contrast, tree ensembles incur substantially larger transfer errors (GBDT: $11.2$ / $22.1$ / $8.8\text{ mHz}$; RF: $12.7$ / $26.4$ / $9.7\text{ mHz}$; HistGradientBoosting: $14.0$ / $30.3$ / $11.8\text{ mHz}$) due to step-function leaf boundaries across unseen contingency magnitudes (`gen_30`, `loss_1.00`). Most strikingly, **MLP collapses under unseen-generator transfer**, surging to **$32.5\text{ mHz}$ LOGO MAE** (worst fold `gen_39` = **$141.4\text{ mHz}$**, $R^2 = 0.8677$) and **$50.1\text{ mHz}$ LOLO MAE** (worst `loss_1.00` = $88.0\text{ mHz}$)—a classic structural extrapolation failure hidden by random splits, echoing cautionary findings in [28]. On grouped classification (Fig. 3c), `Calibrated Ridge (Isotonic)` achieves $1/270$ missed insecure in LOGO ($F_1 = 0.9921$, Brier $0.0097$) and $1/270$ in LOLO (Brier $0.0118$), outperforming `Calibrated GBDT (Platt)` ($3$ LOGO / $2$ LOLO missed) and direct `Logistic Regression` ($9$ LOGO / $5$ LOLO missed).

**Table III: Primary Generalization — Grouped Cross-Validation Across All $N = 270$ ID Scenarios ($T_{\text{obs}} = 1.0\text{ s}$)**

| Regressor | LOGO Pooled MAE (mHz) | LOGO Fold 95% CI (mHz) | LOGO Worst Fold (mHz) | LOGO $R^2$ | LOLO Pooled / Worst (mHz) | LORO Pooled / Worst (mHz) |
|---|---:|---|---:|---:|---:|---:|
| **Ridge Linear** | **4.1** | $[1.7, 6.6]$ | **12.9** (`gen_38`) | **0.9994** | **3.9** / **5.8** | **3.1** / **4.0** |
| Poly Swing Surrogate | 4.4 | $[2.5, 6.2]$ | 9.3 (`gen_38`) | 0.9994 | 6.0 / 8.4 | 3.6 / 4.1 |
| Gradient Boosting (GBDT) | 11.2 | $[2.3, 20.1]$ | 42.9 (`gen_30`) | 0.9914 | 22.1 / 42.6 | 8.8 / 12.4 |
| Random Forest | 12.7 | $[3.1, 22.3]$ | 45.8 (`gen_30`) | 0.9887 | 26.4 / 54.0 | 9.7 / 14.3 |
| HistGradientBoosting (sklearn) | 14.0 | $[3.8, 24.2]$ | 48.0 (`gen_30`) | 0.9846 | 30.3 / 52.3 | 11.8 / 16.4 |
| Decision Tree (CART) | 14.2 | $[5.0, 23.3]$ | 46.1 (`gen_30`) | 0.9881 | 31.2 / 54.1 | 12.0 / 15.1 |
| SVR (RBF) | 19.3 | $[1.1, 37.5]$ | 73.1 (`gen_39`) | 0.9737 | 58.9 / 141.0 | 9.2 / 20.1 |
| MLP Regressor | 32.5 | $[1.8, 63.3]$ | 141.4 (`gen_39`) | 0.8677 | 50.1 / 88.0 | 10.2 / 12.1 |
| Physics SFR (Zero-Fit) | 109.7 | $[68.7, 150.8]$ | 257.4 (`gen_39`) | 0.7055 | 109.7 / 144.5 | 109.7 / 128.0 |

![Grouped CV generalization across LOGO, LOLO, and LORO](../results/figures/fig16_grouped_cv_generalization.png)
*Fig. 3: Primary grouped cross-validation ($N = 270$ ID scenarios): (a) pooled MAE across LOGO, LOLO, and LORO; (b) per-bus LOGO MAE revealing MLP's severe collapse on Bus 39 ($141.4\text{ mHz}$); (c) grouped classification Brier score and missed-insecure counts.*

### B. Held-Out ID Interpolation and Out-of-Distribution Generalization

Table IV reports secondary held-out ID interpolation ($N = 52$) and unseen OOD domain-shift performance ($N = 480$) with Holm-adjusted permutation $p$-values [31] against Ridge (Figs. 4–5). On ID test, Ridge ($3.1\text{ mHz}$, $R^2 = 0.9997$) significantly outperforms GBDT ($8.1\text{ mHz}$), HistGradientBoosting ($8.6\text{ mHz}$), RF ($8.9\text{ mHz}$), CART ($10.9\text{ mHz}$), zero-fit Physics SFR ($124.6\text{ mHz}$), and Mean ($210.4\text{ mHz}$), all with $p_{\text{Holm}} = 0.0018$. Differences between Ridge and MLP ($2.6\text{ mHz}$, $p_{\text{Holm}} = 0.2515$), Poly Swing ($4.1\text{ mHz}$, $p_{\text{Holm}} = 0.1146$), and SVR ($4.0\text{ mHz}$, $p_{\text{Holm}} = 0.3125$) are **not statistically significant**. Notably, MLP edges Ridge marginally on validation ($3.1$ vs. $3.2\text{ mHz}$) and ID/OOD interpolation ($5.8$ vs. $6.0\text{ mHz}$ OOD-All, $p_{\text{Holm}} = 0.7199$, not statistically significant) specifically because all 10 generator buses appear in `train`; LOGO (Table III) exposes that this interpolation edge fails to transfer to unseen buses.

Across unseen OOD regimes ($N = 480$, Fig. 5), Ridge maintains **$6.0\text{ mHz}$** OOD-All MAE ($6.1\text{ mHz}$ `OOD-RES`, $4.6\text{ mHz}$ `OOD-Load`, $7.9\text{ mHz}$ `OOD-Combined`, $R^2 = 0.9993$), significantly beating GBDT ($19.0\text{ mHz}$), RF ($22.4\text{ mHz}$), HistGradientBoosting ($27.7\text{ mHz}$), CART ($23.0\text{ mHz}$), SVR ($65.9\text{ mHz}$), and Physics SFR ($170.7\text{ mHz}$, all $p_{\text{Holm}} = 0.0018$). Under `OOD-RES` ($40\%\text{–}50\%$ RES), extreme low-inertia nadirs fall to $48.2454\text{ Hz}$—below the minimum training leaf ($48.7187\text{ Hz}$)—inducing leaf-floor clipping that raises GBDT MAE to $27.9\text{ mHz}$ ($\text{P95 }|e| = 130.7\text{ mHz}$) whereas Ridge extrapolates smoothly at $6.1\text{ mHz}$.

**Table IV: Continuous Nadir Regression on Held-Out ID ($N = 52$) and OOD-All ($N = 480$) with Holm-Adjusted Tests vs. Ridge ($T_{\text{obs}} = 1.0\text{ s}$)**

| Regressor | Val MAE (mHz) | ID MAE (mHz) | ID 95% CI (Hz) | ID $R^2$ | ID $p_{\text{Holm}}$ vs. Ridge | OOD-All MAE (mHz) | OOD $p_{\text{Holm}}$ vs. Ridge |
|---|---:|---:|---|---:|---:|---:|---:|
| **Ridge Linear** | **3.2** | **3.1** | $[0.0024, 0.0039]$ | **0.9997** | — | **6.0** | — |
| MLP Regressor | 3.1 | 2.6 | $[0.0020, 0.0033]$ | 0.9998 | 0.2515 (n.s.) | 5.8 | 0.7199 (n.s.) |
| Poly Swing Surrogate | 3.4 | 4.1 | $[0.0031, 0.0051]$ | 0.9995 | 0.1146 (n.s.) | 6.3 | 0.7199 (n.s.) |
| SVR (RBF) | 10.9 | 4.0 | $[0.0025, 0.0060]$ | 0.9990 | 0.3125 (n.s.) | 65.9 | **0.0018** |
| Gradient Boosting (GBDT) | 9.7 | 8.1 | $[0.0060, 0.0108]$ | 0.9976 | **0.0018** | 19.0 | **0.0018** |
| HistGradientBoosting (sklearn) | 14.2 | 8.6 | $[0.0066, 0.0107]$ | 0.9979 | **0.0018** | 27.7 | **0.0018** |
| Random Forest | 10.2 | 8.9 | $[0.0065, 0.0117]$ | 0.9973 | **0.0018** | 22.4 | **0.0018** |
| Decision Tree (CART) | 13.1 | 10.9 | $[0.0082, 0.0138]$ | 0.9964 | **0.0018** | 23.0 | **0.0018** |
| Physics SFR (Zero-Fit) | 111.9 | 124.6 | $[0.1030, 0.1503]$ | 0.6299 | **0.0018** | 170.7 | **0.0018** |
| Constant Mean Baseline | 231.9 | 210.4 | $[0.1759, 0.2517]$ | -0.0117 | **0.0018** | 280.4 | **0.0018** |

*(n.s. = not statistically significant at $\alpha = 0.05$ after Holm step-down FWER adjustment.)*

![Regressor benchmark comparison](../results/figures/fig06_regression_model_comparison.png)
*Fig. 4: Held-out ID test MAE, RMSE, P95 $|e|$, and 95% paired bootstrap confidence intervals across all benchmarked regressors ($N = 52$).*

![OOD generalization and split conformal intervals](../results/figures/fig10_ood_generalization.png)
*Fig. 5: Cross-regime OOD generalization ($N = 480$): (a) GBDT continuous nadir MAE and P95 $|e|$ across ID and OOD regimes, (b) Calibrated GBDT (Platt) security $F_1$ and missed-insecure rate, (c) Calibrated GBDT (Platt) Brier/ECE stability, and (d) genuine 95% locally-weighted/unweighted split conformal (Ridge and GBDT) and GBDT CQR interval widths and coverage.*

### C. Regress-Then-Calibrate Security Classification, Reliability and Validation-Locked $\tau$

Table V compares the two-stage `Calibrated Ridge` and `Calibrated GBDT` models against all five direct binary classifiers on held-out ID test ($N = 52$; MCE intentionally omitted). Both `Calibrated Ridge (Platt)` (Val Brier $0.0049$, Test Brier $0.0070$, $F_1 = 1.0000$, $0/31$ missed) and `Calibrated Ridge (Isotonic)` (Val Brier $0.0049$, Test Brier $0.0000$, $F_1 = 1.0000$, $0/31$ missed) outperform every direct classifier and calibrated GBDT variant on both validation and test Brier scores. Under Holm-adjusted paired tests on $N = 52$ [31], `Calibrated Ridge (Isotonic)` significantly reduces Brier loss relative to `Calibrated GBDT (Platt)` ($p_{\text{Holm}} = 0.0016$), whereas differences among `Calibrated GBDT (Platt)` and the direct classifiers are not statistically significant at $N = 52$ ($p_{\text{Holm}} \ge 0.5627$). On `OOD-All` ($N = 480$), `Calibrated Ridge (Platt)` achieves Brier $0.0074$, ECE $0.0191$, $F_1 = 0.9944$ ($2$ missed at $\tau = 0.50$), and `Calibrated Ridge (Isotonic)` achieves Brier $0.0037$, ECE $0.0046$, $F_1 = 0.9915$ with $0/303$ missed. Fig. 6 displays the learned calibration curves and 10-bin reliability diagram across all $N = 532$ held-out scenarios with explicit per-bin sample counts.

**Table V: Regress-Then-Calibrate vs. Direct Security Classifiers on Held-Out ID Test ($N = 52$, $\tau = 0.50$)**

| Classifier Model | Val Brier | Test Brier | Test ECE | Test $F_1$ | PR-AUC | ROC-AUC | Missed Insec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Calibrated Ridge (Platt)** | **0.0049** | 0.0070 | 0.0290 | **1.0000** | **1.0000** | **1.0000** | **0/31** |
| **Calibrated Ridge (Isotonic)** | **0.0049** | **0.0000** | **0.0000** | **1.0000** | **1.0000** | **1.0000** | **0/31** |
| Calibrated GBDT (Platt) | 0.0065 | 0.0170 | 0.0282 | 0.9767 | 0.9955 | 0.9969 | 1/31 |
| Calibrated GBDT (Isotonic) | 0.0143 | 0.0209 | 0.0271 | 0.9767 | 0.9728 | 0.9823 | 1/31 |
| Random Forest (Direct) | 0.0084 | 0.0077 | 0.0228 | 0.9767 | 1.0000 | 1.0000 | 1/31 |
| HistGradientBoosting (Direct) | 0.0143 | 0.0106 | 0.0063 | 0.9767 | 0.9989 | 0.9992 | 1/31 |
| Uncalibrated GBDT (Direct) | 0.0138 | 0.0191 | 0.0196 | 0.9767 | 0.9773 | 0.9839 | 1/31 |
| Decision Tree (Direct) | 0.0063 | 0.0192 | 0.0192 | 0.9767 | 0.9773 | 0.9839 | 1/31 |
| Logistic Regression (Direct) | 0.0078 | 0.0219 | 0.0238 | 0.9767 | 0.9930 | 0.9954 | 1/31 |

**Validation-Only Locked Safety Threshold $\tau$ (Fig. 7c):** Selecting $\tau$ strictly on OOF `train + val` ($N = 218$, $113$ insecure) via `Val_Zero_Missed_Safe` chooses **$\tau = 0.66$** for `Calibrated Ridge (Platt)` (OOF $0$ missed, 95% Clopper-Pearson upper FNR $\le 2.62\%$, $3$ FA). Evaluated once on locked held-out splits, this single threshold achieves **$0/52$ ID missed ($F_1 = 1.0000$)** and **$0/480$ OOD-All missed ($4$ FA, $F_1 = 0.9886$)**. For `Calibrated GBDT (Platt)`, OOF `Val_Zero_Missed_Safe` selects $\tau = 0.70$ ($1$ ID missed, $0$ OOD missed, $F_1 = 0.9798$), while theoretical Bayes cost ratios $C_{\text{FN}}/C_{\text{FP}} \in \{5, 10, 20\}$ ($\tau = 0.8333, 0.9091, 0.9524$) achieve $0$ ID and $0$ OOD missed at the cost of $15\text{–}20$ OOD false alarms [16].

![Calibration curves and 10-bin reliability diagram](../results/figures/fig08_calibration_reliability.png)
*Fig. 6: (a) Learned 5-fold cross-fit Calibrated GBDT Platt and 6-knot PAVA Isotonic curves; (b) 10-bin reliability diagram across Calibrated Ridge, Calibrated GBDT, and direct GBDT on $N = 532$ held-out scenarios with per-bin counts; (c) bin sample histogram; (d) Val vs. ID Test Brier and ECE.*

![Classification comparison and OOF validation safety sweep](../results/figures/fig07_classification_and_safety.png)
*Fig. 7: (a) Calibrated GBDT (Platt) held-out ID confusion matrix at $\tau = 0.50$ (1/31 missed; cf. Table V 0/31 for Calibrated Ridge); (b) 9-classifier comparison; (c) Calibrated GBDT (Platt) validation-only OOF safety threshold sweep ($N = 218$, zero test-set threshold tuning).*

### D. Distribution-Free Split Conformal Uncertainty Quantification

Table VI benchmarks all five distribution-free conformal predictors calibrated strictly on disjoint `val` ($N_{\text{cal}} = 70$, finite-sample ID guarantee $95.77\%$) [29], [30]. **Locally-Weighted Split Conformal Ridge** delivers the sharpest valid intervals: **$0.0179\text{ Hz}$** mean ID width at **$96.2\%$** coverage ($100.0\%$ within $\pm 0.10\text{ Hz}$ of $49.50\text{ Hz}$, $n = 14$)—**$3.2\times$ narrower** than Locally-Weighted GBDT ($0.0568\text{ Hz}$) and **$16.5\times$ narrower** than GBDT CQR ($0.2946\text{ Hz}$). Under OOD shift, constant-width Unweighted Split Ridge drops to $81.2\%$ coverage, whereas Locally-Weighted Split Ridge automatically expands $+44.1\%$ to **$0.0258\text{ Hz}$** ($+61.9\%$ on `OOD-RES`), lifting OOD-All coverage back to **$90.6\%$** ($93.0\%$ near $49.50\text{ Hz}$, $n = 115$).

**Table VI: Genuine 95% Split Conformal & CQR Uncertainty Quantification ($N_{\text{cal}} = 70$, Guarantee $95.77\%$)**

| Conformal Predictor | ID Width (Hz) | ID Cov. (%) | ID $\pm 0.10\text{ Hz}$ Cov. | OOD-All Width (Hz) | OOD $\Delta$Width | OOD-All Cov. (%) | OOD $\pm 0.10\text{ Hz}$ Cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Locally-Weighted Split Ridge** | **0.0179** | **96.2** | 100.0% | **0.0258** | $+44.1\%$ | **90.6** | 93.0% |
| Unweighted Split Ridge | 0.0207 | 96.2 | 100.0% | 0.0207 | $0.0\%$ | 81.2 | 93.9% |
| Locally-Weighted Split GBDT | 0.0568 | 96.2 | 100.0% | 0.0818 | $+44.1\%$ | 90.0 | 99.1% |
| Unweighted Split GBDT | 0.0957 | 98.1 | 100.0% | 0.0957 | $0.0\%$ | 90.2 | 100.0% |
| GBDT CQR [30] | 0.2946 | 96.2 | 92.9% | 0.3378 | $+14.7\%$ | 88.1 | 97.4% |

---

## VI. Reserve-Adequacy Sweep: Explaining Model-Class Selection Physically

To determine *why* linear Ridge dominates tree ensembles at $20\%$ spinning reserve—and to identify the exact physical threshold where nonlinear ML becomes necessary—we re-simulated the complete $750$-scenario grid across four spinning-reserve margins: **$10\%$** (reserve-starved, below the $16.1\%$ $N-1$ floor), **$15\%$** (borderline), **$20\%$** (primary $N-1$ adequate), and **Unlimited** (zero valve clipping), re-tuning every model strictly on `train -> val` at each margin (Table VII, Fig. 8).

**Table VII: Reserve-Adequacy Sweep Across All $N = 750$ Scenarios ($T_{\text{obs}} = 1.0\text{ s}$; MAE in mHz)**

| Reserve Margin | Sat. / $750$ | Non-Arrest | Lowest Nadir (Hz) | Ridge ID / OOD | Poly ID / OOD | GBDT ID / OOD | RF ID / OOD | HGB ID / OOD | MLP ID / OOD | Physics SFR ID / OOD | Ridge / GBDT ID Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$10\%$ (Starved)** | 541 | 65 | 45.3096 | 105.5 / 152.1 | 86.2 / 207.9 | **38.1** / 156.8 | **35.3** / 159.8 | **35.1** / 161.1 | **34.7** / **99.4** | 153.6 / 208.5 | **2.77** |
| $15\%$ (Borderline) | 343 | 3 | 47.7003 | **3.3** / **10.9** | 4.2 / 11.0 | 8.0 / 24.3 | 8.8 / 27.2 | 8.3 / 32.4 | 2.8 / 11.2 | 124.4 / 168.7 | 0.41 |
| **$20\%$ (Primary $N-1$)** | 185 | 0 | 48.2096 | **3.1** / **6.0** | 4.1 / 6.3 | 8.1 / 19.0 | 8.6 / 22.0 | 8.6 / 27.7 | 2.8 / 7.9 | 124.6 / 170.7 | 0.38 |
| Unlimited ($0\%$ sat.) | 0 | 0 | 48.2556 | **3.1** / **5.6** | 4.1 / 5.8 | 8.4 / 18.5 | 8.6 / 21.5 | 8.5 / 27.4 | 2.0 / 6.6 | 124.6 / 171.2 | 0.37 |

**Physical Explanation of the Regime Crossover:** At $20\%$ and Unlimited reserve margins, the closed-loop swing-governor dynamics operate predominantly in the linear regime; as established in Section II-B, uniform RES scaling preserves aggregate $(\omega_n, \zeta)$, making $f_{\text{nadir}}$ a nearly affine functional of early causal trajectories (`freq_dev_integral`, `freq_drop_end`, `rocof_mean`) [24], [26]. Consequently, Ridge beats GBDT by a ratio of $0.38$ ID ($0.32$ OOD), while trees pay a discretization penalty. At borderline $15\%$ reserve, $343$ scenarios saturate and $3$ severe OOD events fail to arrest, nudging Ridge OOD MAE from $6.0$ to $10.9\text{ mHz}$ while keeping linear models ahead. Once reserve drops below the $N-1$ adequacy floor to **$10\%$**, however, $541/750$ contingencies hit valve ceilings across up to $10$ generators and $65$ trajectories fail to arrest within $10\text{ s}$ (nadirs down to $45.3096\text{ Hz}$). These hard saturation kinks [7] shatter linear superposition: Ridge ID MAE jumps from $3.1$ to **$105.5\text{ mHz}$** (OOD $152.1\text{ mHz}$), and **every nonlinear model decisively overtakes Ridge on ID test** (`MLP` $34.7\text{ mHz}$, `HGB` $35.1\text{ mHz}$, `RF` $35.3\text{ mHz}$, `GBDT` $38.1\text{ mHz}$; Ridge/GBDT ID ratio reverses from $0.38$ to **$2.77$**). Rather than universally advocating deep or tree-based models, model complexity should be selected according to whether the grid's operating envelope crosses governor saturation limits.

![Reserve-adequacy sweep regime crossover](../results/figures/fig15_reserve_adequacy_sweep.png)
*Fig. 8: Reserve-adequacy sweep across $10\%, 15\%, 20\%$, and Unlimited spinning-reserve margins ($N = 750$ each): (a) ID and OOD MAE crossover between Ridge and nonlinear models as saturation activates; (b) saturated contingency count, non-arresting count, and worst-case nadir.*

---

## VII. Operational Stress Testing and Sensitivity Analyses

### A. Unconfounded Matched-Noise vs. Clean-Mismatch PMU Study ($0\text{–}20\text{ mHz}$)

Evaluating a clean-trained Ridge model on noisy test PMU streams confounds model capacity with train/test distribution mismatch. Table VIII and Fig. 9 separate these effects across $5$ independent noise trials ($\sigma_f \in \{0, 2, 5, 10, 20\}\text{ mHz}$, with IEEE C37.118 / IEC/IEEE 60255-118-1 $5\text{ mHz}$ steady-state compliance [4], [32]) using disjoint scenario-grouped training and test noise seeds. Under clean-mismatched evaluation at $20\text{ mHz}$, Ridge degrades to $18.1 \pm 1.3\text{ mHz}$ ID / $17.5 \pm 0.2\text{ mHz}$ OOD (and unregularized $\alpha = 10^{-4}$ clean Ridge degrades to $209.0\text{ mHz}$). When trained with matched noise, **Matched-Noise Ridge cuts $20\text{ mHz}$ error by $3.9\times$ ID and $3.0\times$ OOD**—achieving **$3.6 \pm 0.2\text{ mHz}$ ID / $5.6 \pm 0.0\text{ mHz}$ OOD at $5\text{ mHz}$** and **$4.7 \pm 0.3\text{ mHz}$ ID / $5.8 \pm 0.1\text{ mHz}$ OOD at $20\text{ mHz}$**, outperforming Matched-Noise GBDT at every noise level while holding ID $F_1 = 1.0000$ and OOD Platt Brier $\le 0.0078$ (Isotonic Brier $0.0032$ at $5\text{ mHz}$).

**Table VIII: Matched-Noise vs. Clean-Mismatched PMU Stress Study (5 Trials, MAE Mean $\pm$ SD in mHz)**

| Noise $\sigma_f$ | Matched Ridge ID / OOD | Mismatched Ridge ID / OOD | Matched GBDT ID / OOD | Matched Ridge OOD Platt Brier / $F_1$ | Matched GBDT OOD Platt Brier / $F_1$ |
|---:|---|---|---|---|---|
| $0\text{ mHz}$ | $3.4$ / $5.9$ | $3.4$ / $5.9$ | $8.1$ / $19.0$ | $0.0073$ / $0.9944$ | $0.0083$ / $0.9860$ |
| **$5\text{ mHz}$ (C37.118)** | **$3.6 \pm 0.2$** / **$5.6 \pm 0.0$** | $4.7 \pm 0.3$ / $6.4 \pm 0.1$ | $7.4 \pm 0.3$ / $18.7 \pm 0.1$ | **$0.0073$** / **$0.9944$** | $0.0089$ / $0.9860$ |
| $10\text{ mHz}$ | **$3.8 \pm 0.3$** / **$5.5 \pm 0.0$** | $8.3 \pm 0.4$ / $9.0 \pm 0.2$ | $7.7 \pm 0.2$ / $18.1 \pm 0.1$ | **$0.0075$** / **$0.9944$** | $0.0093$ / $0.9832$ |
| **$20\text{ mHz}$ (Stress)** | **$4.7 \pm 0.3$** / **$5.8 \pm 0.1$** | $18.1 \pm 1.3$ / $17.5 \pm 0.2$ | $6.6 \pm 0.6$ / $17.7 \pm 0.1$ | $0.0078$ / $0.9910$ | $0.0075$ / $0.9932$ |

![Matched-noise vs clean-mismatch PMU robustness](../results/figures/fig11_pmu_noise_robustness.png)
*Fig. 9: Unconfounded PMU noise robustness ($\sigma_f \in [0, 20]\text{ mHz}$, 5 trials): matched-noise training completely resolves clean-mismatch degradation for Ridge across both ID and OOD splits.*

### B. Disturbance Detection-Delay ($0\text{–}200\text{ ms}$) and Pre-Event Baseline Sensitivity

Because online deployments detect fault onset with finite latency $\delta_{\text{det}} > 0$ rather than oracle $t_0$, Fig. 10 sweeps detection delays $\delta_{\text{det}} \in \{0, 40, 80, 120, 160, 200\}\text{ ms}$ ($0\text{–}10$ frames at $50\text{ fps}$) with $T_{\text{obs}} = 1.0\text{ s}$ under both nominal $50.000\text{ Hz}$ referencing and a $1\text{ s}$ pre-event moving-average baseline. Across all $750$ scenarios up to $200\text{ ms}$ delay, **$0$ ID and $0$ OOD causal exclusions** occur, retaining minimum pre-nadir lead times of $0.8727\text{ s}$ (ID) and $0.5757\text{ s}$ (OOD). Anchoring frequency drops to the $1\text{ s}$ pre-event baseline halves Ridge's $200\text{ ms}$-delay MAE—from $227.2$ to **$113.6\text{ mHz}$** clean ID, and at $5\text{ mHz}$ noise from $194.3$ to **$91.8\text{ mHz}$** ID and $192.5$ to **$96.3\text{ mHz}$** OOD, slashing OOD missed insecure from $109.0$ to $32.6$. Notably, Calibrated GBDT maintains **$0.0$ OOD missed emergencies** across $40\text{–}200\text{ ms}$ because shifted windows capture deeper late-window excursions that bias tree predictions conservatively downward—highlighting that onset-delay augmentation is essential if Ridge is deployed without low-latency disturbance triggering.

![Detection-delay and pre-event baseline sensitivity](../results/figures/fig17_detection_delay_sweep.png)
*Fig. 10: Disturbance detection-delay sweep ($\delta_{\text{det}} \in [0, 200]\text{ ms}$): (a) clean MAE with nominal 50 Hz vs. 1 s pre-event baseline; (b) OOD Brier and $F_1$ at $5\text{ mHz}$ noise; (c) remaining pre-nadir lead time.*

### C. Observation Window, Feature Interpretability, Sparse PMU and 25-fps Sensitivity

- **Observation Window ($T_{\text{obs}} \in \{0.5, 1.0, 1.5, 2.0\}\text{ s}$, Fig. 11):** Ridge MAE improves monotonically from $6.3 \to 3.1 \to 3.0 \to 2.6\text{ mHz}$ ID and $12.4 \to 6.0 \to 5.6 \to 4.8\text{ mHz}$ OOD, while GBDT shifts from $12.3 \to 8.1 \to 7.1 \to 7.4\text{ mHz}$ ID. Because $T_{\text{obs}} = 2.0\text{ s}$ incurs $6$ non-causal OOD exclusions ($t_{\text{lead,min}} = -0.224\text{ s}$), **$T_{\text{obs}} = 1.0\text{ s}$** provides the best earliness-accuracy operating point ($100\%$ causal, $1.28\text{ s}$ mean / $0.78\text{ s}$ min lead time).
- **Physical Feature Hierarchy:** Held-out permutation importance (5-seed rank Spearman $\rho = 0.8466$) ranks cumulative kinetic-energy deficit `freq_dev_integral` first ($+168.4 \pm 14.2\text{ mHz}$ $\Delta\text{MAE}$, $73.6\%$ impurity), followed by `freq_drop_max` ($+35.3\text{ mHz}$), `freq_drop_end` ($+25.3\text{ mHz}$), and `rocof_mean` ($+14.5\text{ mHz}$)—consistent with locational interpretability analyses [17]. Dropping aggregate frequency features (`no_freq_level`) raises `train`-only GBDT ID MAE from $9.0$ to $14.4\text{ mHz}$, whereas spatial/angle features alone (`spatial_angle_only`, 5 features) still attain $F_1 = 0.9302$ ($31.2\text{ mHz}$ MAE).
- **Sparse PMU Observability & Reduced Reporting Rate:** Restricting instrumentation to the canonical **$13/39$-bus PMU subset ($33.3\%$ spatial coverage)** [13] preserves $11.1\text{ mHz}$ ID MAE ($F_1 = 1.0000$, $\text{FNR}_{\text{insecure}} = 0.0000$) and $24.3\text{ mHz}$ OOD MAE ($F_1 = 0.9858$). Halving the synchrophasor rate to **$25\text{ fps}$** shifts ID MAE by only $+0.3\text{ mHz}$ ($9.3\text{ mHz}$ ID, $24.3\text{ mHz}$ OOD, $F_1 = 0.9888$).

![Observation-window sensitivity](../results/figures/fig09_window_sensitivity.png)
*Fig. 11: Unsmoothed observation-window trade-off across $T_{\text{obs}} \in \{0.5, 1.0, 1.5, 2.0\}\text{ s}$ showing MAE/RMSE, security $F_1$, calibration Brier/ECE, and warning lead time.*

### D. Frame-Budget Online Latency Profiling

Desktop algorithmic execution was profiled via `time.perf_counter_ns()` ($10$ warmup + $100$ timed repetitions) on an `Intel Core i7-9750H CPU @ 2.60GHz` (Python `3.9.6`, NumPy `2.0.2`, scikit-learn `1.6.1`; Fig. 12). End-to-end online screening (window slicing $0.20\text{ ms}$, 14-feature extraction $0.92\text{ ms}$, regression $1.05\text{ ms}$, classification $0.95\text{ ms}$, calibration/decision $0.04\text{ ms}$) executes in **$3.29\text{ ms}$ median ($16.4\%$ of one $20\text{ ms}$ 50-fps PMU frame)**, **$4.29\text{ ms}$ P95 ($21.4\%$)**, and **$4.71\text{ ms}$ P99 ($23.6\%$)**; the Ridge + calibrated variant executes in **$2.75\text{ ms}$ median ($13.8\%$ of one frame)**. For reference only, a single 10-s numerical ODE simulation requires $159.38\text{ ms}$ median on the same CPU. These figures document desktop user-space Python computational overhead within a single PMU frame interval and do not constitute RTOS or relay certification.

![Online compute latency and scenario learning curve](../results/figures/fig13_latency_and_learning_curve.png)
*Fig. 12: (a) Six-stage desktop online compute latency in milliseconds and as percentage of one $20\text{ ms}$ (50 fps) PMU frame budget; (b) disjoint scenario-level learning curve ($20\%\text{–}100\%$ of `train`).*

---

## VIII. Threats to Validity, Limitations and Future Work

### A. Threats to Validity and Limitations

Seven specific methodological simplifications bound the external validity of this study and are reported candidly alongside their measured impacts:
1. **Electro-Mechanical Model Order:** Generators use classical 2nd-order swing dynamics (constant $E'$) with 1st-order lag governors ($T_g = 4.20\text{ s}$, no reheat) and Kron-reduced constant-impedance loads, omitting AVR/PSS flux decay, governor deadbands, boiler ramp limits [7], and dynamic induction-motor loads.
2. **Single Event Class:** All $750$ contingencies model under-frequency active-power generation loss; $N-2$ transmission-line outages, three-phase short circuits, load rejections, and over-frequency excursions are not simulated.
3. **Deterministic Grid and Uniform Governors:** Scenarios span a deterministic Cartesian grid with uniform governor parameters ($R = 5\%$, $T_g = 4.20\text{ s}$), creating $42/52$ neighbor overlap in the MD5 ID test split—mitigated here by elevating grouped CV (`LOGO`/`LOLO`/`LORO`) to primary generalization evidence.
4. **Oracle Disturbance Time in Training:** Models are trained using exact fault inception $t_0 = 1.0\text{ s}$; practical sensitivity to finite onset-detection latency is bounded by the $0\text{–}200\text{ ms}$ sweep in Section VII-B.
5. **Nominal $50.000\text{ Hz}$ Pre-Event Reference in Training:** Training assumes an exact $50.000\text{ Hz}$ pre-fault steady state; sensitivity to pre-event frequency drift and delayed windows is quantified via the $1\text{ s}$ pre-event baseline sweep in Section VII-B.
6. **Bus-Count PMU vs. Inertia-Weighted COI Frequency:** Because online PMUs lack real-time generator inertia weights, area-weighted bus frequency incurs a $3.41\text{ mHz}$ mean RMSE gap relative to true COI frequency (up to $4.78\text{ mHz}$ under `OOD-RES`) [25].
7. **Simulation-Only PMU Emulation:** Additive Gaussian phasor noise and wrap-safe interpolation exclude physical PDC packet jitter, GPS phase jumps, CT/PT transients, bursty communication dropouts [11], and utility field recordings; desktop Python timing is not RTOS or hardware-in-the-loop (HIL) protection certification.

### B. Future Work

Building directly on the declared scope and physical crossover identified in this benchmark, the natural next study spans two targeted extensions:
1. **Reheat Turbine Dynamics (`TGOV1` or `IEEEG1`):** Incorporating standard multi-stage reheat turbine-governor models (`TGOV1` or `IEEEG1`) with realistic deadbands and valve rate limits to quantify how delayed secondary mechanical power delivery extends pre-nadir warning lead times and shifts the linear-to-nonlinear model-selection boundary.
2. **Randomised Scenario Sampling and Explicit Inverter-Based Resource (IBR) Modelling with Redispatched Power Flow:** Replacing the deterministic uniform-derating grid with randomized Monte Carlo / Latin-hypercube contingency sampling over heterogeneous generator fleets and spatially placed converter-interfaced wind/solar plants—including full AC power-flow redispatch, grid-forming virtual inertia, and converter current-limiting behavior.

---

## IX. Conclusion

This study evaluated strictly causal pre-nadir PMU-based frequency-security assessment across $750$ verified 50.0 Hz IEEE 39-bus contingencies under an $N-1$-adequate $20\%$ spinning-reserve floor and CERC IEGC 2023's $49.50\text{ Hz}$ security criterion. Rather than validating indiscriminate use of complex nonlinear learners, primary grouped cross-validation (`LOGO`/`LOLO`/`LORO`) and unseen OOD evaluations demonstrate a clear physical negative result: under adequate reserves, physics-informed **Calibrated Ridge** outperforms GBDT, HistGradientBoosting, and Random Forest across every structural transfer and OOD shift axis ($4.1\text{ mHz}$ LOGO, $3.9\text{ mHz}$ LOLO, $3.1\text{ mHz}$ LORO, $6.0\text{ mHz}$ OOD-All), while MLP collapses under leave-one-generator-out transfer ($32.5\text{ mHz}$, worst bus $141.4\text{ mHz}$). Sweeping spinning reserve from Unlimited down to $10\%$ resolves the mechanism physically: reserve starvation triggers widespread valve saturation ($541/750$ saturated, $65$ non-arresting) that reverses the ranking in favor of nonlinear models. Coupling Calibrated Ridge with a validation-locked threshold ($\tau = 0.66$; $0/52$ ID and $0/480$ OOD missed), locally-weighted split conformal intervals ($0.0179\text{ Hz}$ ID / $0.0258\text{ Hz}$ OOD), and matched-noise training delivers fast ($3.29\text{ ms}$, $16.4\%$ of one $20\text{ ms}$ frame), calibrated, and physically transparent pre-nadir screening with $1.28\text{ s}$ mean warning lead time.

---

## References

1. P. Kundur, *Power System Stability and Control*. New York, NY, USA: McGraw-Hill, 1994, ISBN 978-0-07-035958-1.
2. M. A. Pai, *Energy Function Analysis for Power System Stability*. Boston, MA, USA: Kluwer Academic Publishers, 1989, ISBN 978-0-7923-9035-3.
3. T. Athay, R. Podmore, and S. Virmani, "A practical method for the direct analysis of transient stability," *IEEE Trans. Power App. Syst.*, vol. PAS-98, no. 2, pp. 573–584, Mar./Apr. 1979, doi: 10.1109/TPAS.1979.319407.
4. *IEEE Standard for Synchrophasor Measurements for Power Systems*, IEEE Std C37.118.1-2011, Dec. 2011, doi: 10.1109/IEEESTD.2011.6111219.
5. *IEEE Standard for Synchrophasor Data Transfer for Power Systems*, IEEE Std C37.118.2-2024, Dec. 2024, doi: 10.1109/IEEESTD.2024.10794635.
6. Central Electricity Regulatory Commission (CERC), *Central Electricity Regulatory Commission (Indian Electricity Grid Code) Regulations, 2023*, Notification No. L-1/265/2022/CERC, New Delhi, India, May 29, 2023 (effective Oct. 1, 2023).
7. Y. Zhang, Q. Guo, Y. Zhou, and H. Sun, "Online frequency security assessment based on analytical model considering limiting modules," *CSEE J. Power Energy Syst.*, vol. 8, no. 5, pp. 1363–1372, Sep. 2022, doi: 10.17775/CSEEJPES.2020.05350.
8. H. Li, C. Li, and Y. Liu, "Machine learning-based frequency security early warning considering uncertainty of renewable generation," *Int. J. Electr. Power Energy Syst.*, vol. 134, Art. no. 107403, Jan. 2022, doi: 10.1016/j.ijepes.2021.107403.
9. C. Wang, B. Li, C. Liu, and P. Li, "Convolutional neural network-based power system frequency security assessment," *IET Energy Syst. Integr.*, vol. 3, no. 3, pp. 250–262, Sep. 2021, doi: 10.1049/esi2.12021.
10. M. J. Jiménez-Navarro, J. M. Riquelme-Domínguez, M. Carranza-García, and F. M. González-Longatt, "A real-time machine learning-based methodology for short-term frequency nadir prediction in low-inertia power systems," *Neurocomputing*, vol. 626, Art. no. 129583, Apr. 2025, doi: 10.1016/j.neucom.2025.129583.
11. F. Boronuosi, S. Azad, M.-T. Ameli, and M. R. Shadi, "Dynamic security assessment of power systems using a deep learning and GAIN-based approach for addressing missing data," *Results Eng.*, vol. 27, Art. no. 106585, Sep. 2025, doi: 10.1016/j.rineng.2025.106585.
12. G. M. Paldino, R. Petit, S. Iuliano, A. Vaccaro, and G. Bontempi, "Topology-aware feature engineering for data-driven Dynamic Security Assessment using electricity market data," *Int. J. Electr. Power Energy Syst.*, vol. 177, Art. no. 111865, Apr. 2026, doi: 10.1016/j.ijepes.2026.111865.
13. W. He, X.-P. Pan, J.-P. Guo, X.-R. Sun, and P. Zhou, "Frequency stability assessment under partial observability: A mixed Gramian Angular Field and ConvNeXt approach," *Sustain. Energy Grids Netw.*, vol. 46, Art. no. 102272, Apr. 2026, doi: 10.1016/j.segan.2026.102272.
14. K. Aygul, N. Aksoy, F. Kucuktezcan, and I. Genc, "From black box to decision support: An interpretable clustering-based ensemble for dynamic security assessment in modern power systems," *Knowledge-Based Systems*, vol. 338, Art. no. 115490, Apr. 2026, doi: 10.1016/j.knosys.2026.115490.
15. J. Wu, J. Li, F. Shi, L. Li, and Z. Zhang, "Data-driven integrated method for frequency security assessment and control in power systems," *Int. J. Electr. Power Energy Syst.*, vol. 176, Art. no. 111687, Mar. 2026, doi: 10.1016/j.ijepes.2026.111687.
16. M. Shamseldein, "DSA-SafetyBench: A safety-aware benchmark for artificial-intelligence-based dynamic security assessment in energy systems," *Energy AI*, vol. 25, Art. no. 100811, Jun. 2026, doi: 10.1016/j.egyai.2026.100811.
17. A. B. Kilembe, R. I. Hamilton, and P. N. Papadopoulos, "Explainable machine learning: A SHAP value-based approach to locational frequency stability," *Int. J. Electr. Power Energy Syst.*, vol. 170, Art. no. 110885, Sep. 2025, doi: 10.1016/j.ijepes.2025.110885.
18. L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324.
19. J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Ann. Statist.*, vol. 29, no. 5, pp. 1189–1232, Oct. 2001, doi: 10.1214/aos/1013203451.
20. J. C. Platt, "Probabilities for SV machines," in *Advances in Large-Margin Classifiers*, A. J. Smola et al., Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74, ISBN 978-0-262-19448-8.
21. B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in *Proc. 8th ACM SIGKDD Int. Conf. Knowl. Discov. Data Mining*, Edmonton, AB, Canada, Jul. 2002, pp. 694–699, doi: 10.1145/775047.775151.
22. A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd Int. Conf. Mach. Learn. (ICML)*, Bonn, Germany, Aug. 2005, pp. 625–632, doi: 10.1145/1102351.1102430.
23. G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, Jan. 1950, doi: 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2.
24. P. M. Anderson and M. Mirheydar, "A low-order system frequency response model," *IEEE Trans. Power Syst.*, vol. 5, no. 3, pp. 720–729, Aug. 1990, doi: 10.1109/59.65898.
25. F. Milano and Á. Ortega, "Frequency divider," *IEEE Trans. Power Syst.*, vol. 32, no. 2, pp. 1493–1501, Mar. 2017, doi: 10.1109/TPWRS.2016.2569563.
26. L. Liu, W. Li, Y. Ba, J. Shen, C. Jin, and K. Wen, "An analytical model for frequency nadir prediction following a major disturbance," *IEEE Trans. Power Syst.*, vol. 35, no. 4, pp. 2527–2536, Jul. 2020, doi: 10.1109/TPWRS.2019.2963706.
27. Dhanuja Lekshmi J., Z. H. Rather, and B. C. Pal, "Online estimation of disturbance size and frequency nadir prediction in renewable energy integrated power systems," *IEEE Trans. Power Syst.*, vol. 39, no. 1, pp. 1126–1137, Jan. 2024, doi: 10.1109/TPWRS.2023.3267744.
28. X. Liu, J. Xie, X. Fang, H. Yuan, B. Wang, H. Wu, and J. Tan, "A comparison of machine learning methods for frequency nadir estimation in power systems," in *Proc. IEEE Kansas Power Energy Conf. (KPEC)*, Manhattan, KS, USA, Apr. 2022, pp. 1–5, doi: 10.1109/KPEC54747.2022.9814724.
29. J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," *J. Amer. Statist. Assoc.*, vol. 113, no. 523, pp. 1094–1111, Jul. 2018, doi: 10.1080/01621459.2017.1307116.
30. Y. Romano, E. Patterson, and E. J. Candès, "Conformalized quantile regression," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, pp. 3543–3553, Dec. 2019.
31. S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979, doi: 10.2307/4615733.
32. *IEEE/IEC International Standard—Measuring Relays and Protection Equipment—Part 118-1: Synchrophasor for Power Systems—Measurements*, IEC/IEEE 60255-118-1-2018, Dec. 2018, doi: 10.1109/IEEESTD.2018.8577045.
