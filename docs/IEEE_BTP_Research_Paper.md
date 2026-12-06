# Early PMU-Based Prediction of Frequency Nadir and Security Status in Renewable-Integrated Multi-Area Power Systems Under Limited Observation

**Aditya Jha, Akshat Jain, Arshdeep Singh, and Raj Bathla**  
*Department of Electrical Engineering — Supervised by Dr. Deepak Kumar Gupta*  
*Benchmark Standard: IEEE 39-Bus, 10-Machine Multi-Area System (50.0 Hz Nominal; 49.50 Hz Security Threshold = CERC IEGC 2023 Stage-1 UFLS + 0.10 Hz)*

---

## Abstract

Displacing synchronous thermal and hydro generation with converter-interfaced renewable energy sources (RES) lowers rotational inertia, steepens post-disturbance rate of change of frequency (ROCOF), and shrinks the pre-nadir decision window available to avoid Under-Frequency Load Shedding (UFLS). This paper investigates strictly causal, pre-nadir frequency-security assessment (FSA) from wide-area Phasor Measurement Unit (PMU) streams on a Newton-Raphson-initialized 50.0 Hz IEEE 39-bus, 10-machine benchmark ($N = 750$ generation-loss contingencies spanning $10\%\text{–}50\%$ RES and $0.70\text{–}1.10\times$ load scaling, $N_{\text{ID}} = 270$ in-distribution and $N_{\text{OOD}} = 480$ out-of-distribution). **Our primary empirical finding is a physically grounded negative result for complex nonlinear models under ample reserves:** at a $20\%$ dispatch-relative spinning-reserve margin capped at each unit's nameplate rating, a physics-informed L2-regularized linear model (Calibrated Ridge) paired with 5-fold cross-fitted Platt/isotonic calibration and locally-weighted split conformal prediction outperforms gradient-boosted trees (GBDT, HistGradientBoosting) and Random Forest across every grouped cross-validation and OOD generalization axis—achieving $4.3\text{ mHz}$ Leave-One-Generator-Out (LOGO), $4.4\text{ mHz}$ Leave-One-Loss-Out (LOLO), $3.3\text{ mHz}$ Leave-One-RES-Out (LORO), and $5.6\text{ mHz}$ OOD-All MAE versus $11.6$ / $22.0$ / $8.8$ / $17.2\text{ mHz}$ for GBDT—while a tuned multilayer perceptron (MLP) collapses under LOGO transfer ($52.5\text{ mHz}$ pooled, $245.5\text{ mHz}$ worst bus). Sweeping the spinning-reserve margin from nameplate-only down to $10\%$ physically explains this behavior: reducing reserve to $10\%$ triggers widespread governor valve saturation ($564/750$ contingencies saturated, $95$ non-arresting) and reverses the model ranking (GBDT $43.2\text{ mHz}$, RF $38.9\text{ mHz}$, MLP $33.9\text{ mHz}$ vs. Ridge $108.6\text{ mHz}$ ID MAE). Under $20\%$ reserve at $T_{\text{obs}} = 1.0\text{ s}$ ($100\%$ strictly pre-nadir causal; $1.29\text{ s}$ mean lead time), Calibrated Ridge (Platt) with a validation-locked threshold ($\tau = 0.66$, zero test tuning) achieves $0/52$ ID and $1/480$ OOD missed emergencies, while locally-weighted split conformal intervals maintain $0.0208\text{ Hz}$ ID width ($96.2\%$ coverage) and adapt to $0.0246\text{ Hz}$ OOD width ($91.5\%$ coverage). Matched-noise training eliminates Ridge's noise-mismatch penalty under $5\text{–}20\text{ mHz}$ PMU noise, and end-to-end desktop execution requires $0.90\text{ ms}$ median ($4.5\%$ of one $20\text{ ms}$ 50-fps PMU frame).

**Index Terms—** Phasor Measurement Unit (PMU), frequency nadir prediction, frequency security assessment, low-inertia power systems, probability calibration, split conformal prediction, governor saturation, IEEE 39-bus system.

---

## I. Introduction and Related Work

Instantaneous grid frequency tracks the active-power equilibrium between prime-mover mechanical torque and electrical load [1]. Following a sudden generator outage, stored synchronous kinetic energy supplies the immediate deficit prior to turbine speed-governor response, driving steep frequency decay before arrest at the frequency nadir $f_{\text{nadir}}$ [1], [6]. As converter-interfaced solar and wind resources operating in constant-power grid-following mode displace synchronous units, aggregate inertia drops and identical megawatt trips yield faster ROCOF and deeper excursions, compressing the warning margin before UFLS relays actuate [6], [8], [10].

Conventional SCADA polling ($2\text{–}4\text{ s}$) cannot resolve sub-second post-fault trajectories, whereas GPS-synchronized PMU networks governed by IEEE Std C37.118.1-2011 [4], its dual-logo successor IEC/IEEE 60255-118-1-2018 [32], and IEEE Std C37.118.2-2024 [5] stream bus voltage phasors and frequency at $50\text{ frames/s}$ ($20\text{ ms}$ per frame). Analytical System Frequency Response (SFR) formulations pioneered by Anderson and Mirheydar [24]—and extended to multi-machine closed-form models [26], governor deadband/limiter dynamics [7], and online disturbance-size estimation in renewable-integrated grids [27]—provide transparent physical approximations, while frequency-divider theory [25] links local bus frequencies to generator rotor speeds. However, analytical models require accurate online knowledge of aggregate inertia and governor parameters and incur steady bias when multi-area oscillations or turbine saturation depart from single-machine aggregation.

Data-driven FSA methods span tabular ensembles (Random Forests [18], Gradient Boosted Decision Trees [19]) [8], [10], [28], convolutional neural networks [9], partial-observability architectures using Gramian Angular Fields and ConvNeXt [13] or GAIN missing-data imputation [11], topology-aware market-data pipelines [12], SHAP- and clustering-based explainable DSA [14], [17], and integrated security-control frameworks [15]. Yet comparative benchmarks such as X. Liu et al. [28] and safety-focused audits such as `DSA-SafetyBench` [16] highlight recurring methodological pitfalls: (i) random train/test splits over structured contingency grids inflate interpolation scores while hiding structural transfer failure across unseen contingencies; (ii) direct binary classifiers discard continuous physical margin and yield miscalibrated probabilities [20], [21], [22]; (iii) heuristic uncertainty bands lack finite-sample coverage guarantees provided by split conformal prediction [29] and Conformalized Quantile Regression (CQR) [30]; and (iv) complex nonlinear models are routinely preferred without verifying whether the underlying physics actually exhibit strong nonlinearity under adequate spinning reserves.

To resolve these gaps jointly within a single leak-free, reproducible benchmark, this work makes four specific contributions:
1. **Physical Characterization of Model-Class Selection via Reserve-Adequacy Sweep:** We demonstrate—and explain physically—that under a $20\%$ nameplate-capped spinning reserve, physics-informed Ridge regression outperforms tree ensembles across every grouped CV and OOD axis while MLP fails under unseen-generator transfer; tightening reserve to $10\%$ induces widespread governor valve saturation that reverses the model ranking, establishing when linear versus nonlinear surrogates are physically justified.
2. **Leak-Free 50 Hz IEEE 39-Bus Benchmark, Dense Nadir Labels & COI-Gap Quantification:** We construct a Newton-Raphson-initialized $750$-scenario benchmark with anti-windup turbine limits capped at nameplate rating (applied $P_m$ never exceeds $S_i$: $0.0\text{ MW}$ maximum excess, checked against the network data rather than the simulator's own limits), continuous dense-integrator nadir refinement, strict `raw_sim`/`raw` channel isolation verified by 15/15 automated checks, and exact quantification of the bus-count PMU versus inertia-weighted COI frequency discrepancy ($3.17\text{ mHz}$ mean RMSE).
3. **Regress-Then-Calibrate Screening & Distribution-Free Locally-Weighted Split Conformal UQ:** We compare two-stage Calibrated Ridge and Calibrated GBDT (5-fold cross-fitted Platt [20] and 6-knot pooled PAVA isotonic [21] calibration) against five direct classifiers, introduce validation-only locked safety threshold selection ($\tau$) with Clopper-Pearson bounds, and evaluate locally-weighted split conformal intervals [29] against unweighted split conformal and GBDT CQR [30].
4. **Unconfounded Operational Stress Testing & Frame-Budget Profiling:** We establish grouped CV (`LOGO`/`LOLO`/`LORO`) as primary generalization evidence and evaluate matched-noise versus clean-mismatch PMU stress ($0\text{–}20\text{ mHz}$), disturbance detection delay ($0\text{–}200\text{ ms}$) with pre-event $1\text{ s}$ baseline correction, observation windows ($0.5\text{–}2.0\text{ s}$), sparse $13/39$-bus PMU observability, $25\text{ fps}$ reporting, and online desktop latency expressed directly as a fraction of one $20\text{ ms}$ 50-fps PMU frame.

---

## II. Problem Formulation and Study Scope

### A. Formal Early Frequency-Security Problem and Regulatory Floor

Consider a multi-area 50.0 Hz AC power network ($N_b = 39$ buses, $A = 3$ coherent areas, $N_g = 10$ synchronous plants, $\omega_0 = 2\pi f_0 = 314.159\text{ rad/s}$). Each contingency $s \in \mathcal{S}$ ($|\mathcal{S}| = 750$) is indexed by pre-fault operating vector $\xi_s = (g_s, \eta_s, p_{\text{ren},s}, \lambda_s)$: tripped generator bus $g_s \in \{30,\dots,39\}$, outage fraction $\eta_s \in \{0.40, 0.70, 1.00\}$, load-referenced renewable share $p_{\text{ren},s} \in [0.10, 0.50]$, and PQ load scale $\lambda_s \in [0.70, 1.10]$. Following outage inception at $t_0 = 1.0\text{ s}$ over horizon $[0, T_{\max}]$ ($T_{\max} = 10.0\text{ s}$), the post-fault ground-truth Center-of-Inertia (COI) frequency is

$$f_{\text{COI}}^{(s)}(t) = f_0 \left( 1 + \frac{\sum_{i \in \mathcal{G}_{\text{post}}} H_{\text{post},i}\,\Delta\omega_i^{(s)}(t)}{\sum_{i \in \mathcal{G}_{\text{post}}} H_{\text{post},i}} \right), \qquad t \ge t_0,$$

where $\mathcal{G}_{\text{post}}$ excludes completely disconnected units ($\eta_s = 1.0$). Continuous nadir regression, calibrated security probability estimation, and binary security classification target:

$$f_{\text{nadir}}^{(s)} = \min_{t \in [t_0, T_{\max}]} f_{\text{COI}}^{(s)}(t), \qquad t_{\text{nadir}}^{(s)} = \arg\min_{t \in [t_0, T_{\max}]} f_{\text{COI}}^{(s)}(t), \qquad y_{\text{sec}}^{(s)} = \mathbb{I}\!\left(f_{\text{nadir}}^{(s)} \ge f_{\text{secure}}\right).$$

**Regulatory Basis for $f_{\text{secure}} = 49.50\text{ Hz}$:** Under the Central Electricity Regulatory Commission (CERC) Indian Electricity Grid Code (IEGC) Regulations, 2023 [6], Reg. 30 defines the nominal frequency as $50.000\text{ Hz}$ with normal allowable operating band $49.900\text{–}50.050\text{ Hz}$. Reg. 29(12) sets default Stage-1 UFLS at $49.40\text{ Hz}$ (Stages 2–4: $49.20, 49.00, 48.80\text{ Hz}$), with Note 2 mandating automatic disconnection of pumped-storage hydro pumping and energy storage charging prior to Stage-1 UFR. The final code does not fix a nadir margin; Reg. 30 makes NLDC responsible for the minimum inertia that keeps the reference-contingency nadir above UFLS. We adopt the $0.10\text{ Hz}$ margin above Stage-1 that CERC proposed in its 2022 draft Explanatory Memorandum, giving the **$f_{\text{secure}} = 49.50\text{ Hz}$** security threshold used throughout this study. A wider margin (e.g. the $0.20\text{ Hz}$ used in a WRPC load-shedding report) would relabel more contingencies as insecure.

**Strict Pre-Nadir Causality Rule:** An online screening engine observes *only* synchronized bus PMU channels $\mathcal{M}_s(T_{\text{obs}}) = \{f_{\text{bus}}(t_k, b), |V(t_k, b)|, \theta(t_k, b)\}_{t_k \in [t_0, t_0 + T_{\text{obs}}],\, b \in \mathcal{B}_{\text{obs}}}$ over causal window $W = [t_0, t_0 + T_{\text{obs}}]$, subject to strict pre-nadir causality $t_0 + T_{\text{obs}} < t_{\text{nadir}}^{(s)} - 10^{-6}\text{ s}$ (yielding warning lead time $t_{\text{lead}}^{(s)} = t_{\text{nadir}}^{(s)} - (t_0 + T_{\text{obs}}) > 0$). From causal feature vector $\mathbf{x}_s \in \mathbb{R}^{14}$, the engine emits point estimate $\hat{f}_{\text{nadir}}^{(s)}$, distribution-free $95\%$ prediction interval $[L_{0.95}^{(s)}, U_{0.95}^{(s)}]$, calibrated security probability $\hat{P}(y_{\text{sec}}^{(s)} = 1 \mid \mathbf{x}_s)$, and binary decision $\hat{y}_{\text{sec}}^{(s)} = \mathbb{I}(\hat{P} \ge \tau)$.

### B. Declared Modeling Scope and Physical Abstractions

To isolate the physics of early pre-nadir predictability and model-class selection cleanly, two standard power-system abstractions are declared upfront as intentional modeling choices with established literature precedent:

1. **Classical 2nd-Order Synchronous Machine with 1st-Order Lag Governor and Anti-Windup Turbine Limits Capped at Nameplate:** Following canonical multi-area electro-mechanical stability formulations [1], [2], [3], [24], [7], each synchronous plant is represented by $3$ coupled differential states $(\delta_i, \Delta\omega_i, P_{m,i})$—a classical constant-transient-EMF ($E'_i$) 2nd-order swing equation paired with a 1st-order speed-governor lag ($T_{g,i} = 4.20\text{ s}$, machine-base droop $R_i = 0.05$, no reheat stage) and turbine ceiling $P_{\max,i} = \min\{(1 + 0.20)|P_{m0,i}|,\ S_i\}$—dispatch-relative reserve that never exceeds the unit's nameplate rating $S_i$ (MVA, used as the MW limit)—enforced with integrator anti-windup. Because single-lag prime-mover dynamics lack the delayed secondary power recovery of multi-stage reheat turbines, simulated frequency nadirs occur $1.94\text{–}3.07\text{ s}$ post-trip ($t_{\text{nadir}} \in [2.94, 4.07]\text{ s}$), earlier than in reheat-dominated thermal fleets.
2. **Uniform Co-Located Renewable Displacement ("Approach B"):** Consistent with analytical and ML low-inertia sensitivity benchmarks [8], [10], [27], converter-interfaced grid-following RES penetration ($H_{\text{vir}} = 0$, zero converter droop) is represented by uniformly scaling synchronous inertia $H_i$, damping $D_i$, and inverse governor droop $R_{\text{sys},i}^{-1}$ by $(1 - \alpha)$ across the nine non-slack generator buses while keeping pre-fault AC power-flow dispatch, transmission line flows, and disturbance megawatt size fixed. This choice has a direct, analytically traceable dynamical consequence: in the unsaturated linear regime, scaling $H_{\text{tot}}$, $D_{\text{tot}}$, and $R_{\text{eq}}^{-1}$ by the same factor $(1-\alpha)$ leaves the aggregate SFR natural frequency $\omega_n$ and damping ratio $\zeta$ invariant to RES penetration while scaling steady-state and nadir deviations proportionally to $(1-\alpha)^{-1}$—until individual governors hit their $P_{\max,i}$ ceiling and inject piecewise nonlinearity.

---

## III. System Model, Dataset Generation, Validation and Causal PMU Features

### A. IEEE 39-Bus 50 Hz Benchmark, Reserve Sizing Within Ratings and Dense Nadir Labels

The IEEE 39-bus New England test network [2], [3] is implemented on $S_{\text{base}} = 100.0\text{ MVA}$, $f_0 = 50.0\text{ Hz}$ across $39$ substations, $46$ branches ($34$ lines, $12$ transformers), $19$ PQ loads ($6,150.1\text{ MW}$, $1,408.9\text{ MVAR}$ at $\lambda = 1.00$), and three coherent areas (Area 1 South: $9$ buses; Area 2 Central: $15$ buses; Area 3 North: $15$ buses; inter-area tie-lines `4–5`, `1–39`, `16–17`; Fig. 1a). Nominal generation totals $6,192.8\text{ MW}$. To study realistic regional frequency excursions rather than an infinite external intertie ($H_{39} = 500.0\text{ s}$), Bus 39 ($1,000\text{ MW}$, $1,200\text{ MVA}$) is parameterized as a regional thermal station ($H_{39} = 42.0\text{ s}$, $X'_d = 0.0400\text{ pu}$), yielding base synchronous inertia $H_{\text{tot}} = 324.7\text{ s}$ on the $100\text{ MVA}$ base ($H_{\text{tot}}$ decreases from $292.5\text{ s}$ at $10\%$ RES to $163.6\text{ s}$ at $50\%$ RES across the $5,620.0\text{ MW}$ displaced non-slack fleet, with realized generation-referenced penetration $9.93\%\text{–}49.66\%$).

**Spinning-Reserve Sizing Within Unit Ratings:** The largest single-unit outage ($1,000\text{ MW}$ on Bus 39) is $1,000 / 6192.8 = 16.1\%$ of nominal generation, so a $20\%$ dispatch-relative margin covers it at nominal load. Capping every ceiling at nameplate shrinks the usable headroom as load rises: the rated headroom is $865\text{ MW}$ at $0.70\times$, $1,230\text{ MW}$ at $1.00\times$ and $813\text{ MW}$ at $1.10\times$ load. Excluding the tripped unit's own headroom, a full trip of the largest unit ($1,100\text{ MW}$ at $1.10\times$) is fully replaceable in megawatts only up to $1.00\times$ load; above that, arrest relies on frequency- and voltage-dependent load relief rather than on governor reserve. At $1.20\times$ load the dispatch itself is infeasible within ratings (1 unit above nameplate, rated headroom only $216\text{ MW}$), so the benchmark stops at $1.10\times$. Within this envelope all $750$ contingencies arrest before the $10\text{ s}$ horizon ($0$ non-arresting) and $272/750$ hit a turbine ceiling (reserve or nameplate).

Prior to each simulation, vectorized Newton-Raphson AC power flow converges to $< 10^{-11}\text{ pu}$ mismatch ($0.0000\text{ Hz}$ flat-run drift). Coupled differential equations ($30$ states total) are integrated over two exact segments ($[0, t_0]$ pre-fault and $[t_0, 10.0\text{ s}]$ post-fault) via adaptive Dormand-Prince `RK45` (`rtol = 1e-6`, `atol = 1e-8`) with Schur-complement Kron reduction $\mathbf{Y}_{\text{red}} = \mathbf{Y}_{GG} - \mathbf{Y}_{GN}\mathbf{Y}_{NN}^{-1}\mathbf{Y}_{NG}$ and bus-voltage reconstruction $\mathbf{V}_{\text{bus}}(t) = \mathbf{K}\mathbf{E}'(t)$. Complete unit outages ($\eta = 1.0$) disconnect tripped unit $j$'s Norton admittance from $\mathbf{Y}_{NN,\text{post}}$ and remove $H_j$ from COI weighting; partial multi-unit plant outages ($\eta \in \{0.40, 0.70\}$) scale $y_{g,j}, H_j, D_j, P_{m0,j}, R_{\text{sys},j}^{-1}, P_{m,j}(t_0^+)$ by $(1-\eta)$ (Fig. 2).

**Continuous Dense-Integrator Nadir Labels:** Rather than taking discrete $50\text{ fps}$ samples of $f_{\text{COI}}(t)$, ground-truth $(f_{\text{nadir}}, t_{\text{nadir}})$ are refined via the continuous quartic `RK45` dense output (`solve_ivp(..., dense_output=True)`) plus bounded Brent minimization around the coarse minimum. Across all $750$ scenarios, the $50\text{ fps}$ versus dense-output amplitude difference is tiny (mean $0.0056\text{ mHz}$, P95 $0.0194\text{ mHz}$, max $0.0893\text{ mHz}$), whereas the discrete sampling time offset averages $5.01\text{ ms}$ (max $10.20\text{ ms}$, half a $20\text{ ms}$ frame).

![IEEE 39-bus topology and causal screening architecture](../results/figures/fig01_system_and_architecture.png)
*Fig. 1: (a) IEEE 39-bus, 10-machine, 46-branch 50.0 Hz benchmark ($H_{\text{tot}} = 324.7\text{ s}$) showing Areas 1–3, tie-lines, and the sparse 13-bus PMU subset. (b) Five-stage strictly causal PMU-to-decision screening pipeline.*

![Generation loss and renewable inertia displacement trajectories](../results/figures/fig02_generation_loss_response.png)
*Fig. 2: Simulated 50.0 Hz trajectories showing (a) complete ($100\%$) vs. partial ($70\%, 40\%$) outages, (b) renewable inertia displacement ($10\%, 30\%, 50\%$ RES) crossing $49.50\text{ Hz}$, and (c) 3-area swings versus true COI and PMU-reconstructed $f_{\text{sys,pmu}}(t)$.*

### B. 750-Scenario Dataset, Channel Isolation and 15 Automated Validation Checks

Sweeping $10\text{ generator buses} \times 3\text{ outage fractions } \{0.40, 0.70, 1.00\} \times 5\text{ RES levels } \{10\%\text{–}50\%\} \times 5\text{ load scales } \{0.70\text{–}1.10\}$ yields **750 unique contingencies** spanning $70.0\text{–}1,100.0\text{ MW}$ active power loss, COI nadirs in $[48.1983, 49.9201]\text{ Hz}$ (mean $49.3956\text{ Hz}$, median $49.4442\text{ Hz}$), and $329$ Secure ($43.9\%$) versus $421$ Insecure ($56.1\%$) outcomes (Table I). By convention, the `loss{MW}` token inside `scenario_id` denotes nominal $1.00\times$-load generator loss, whereas the exact load-scaled tripped power is archived in `active_loss_mw` (e.g., nominal `loss830` at $1.10\times$ load trips $1.10\times$ nominal dispatch).

**Strict Channel Isolation:** Internal rotor ODE states (`generator_angles`, `generator_speeds`, `generator_powers`, `coi_frequency`) are confined exclusively to `data/raw_sim/*.npz`. Top-level waveform arrays in `data/raw/*.npz` contain strictly observable PMU channels (`timestamps`, `soc`, `fracsec`, `bus_frequencies`, `bus_rocof`, `voltage_magnitudes`, `voltage_angles`, `pmu_sys_frequency`), while a separate `metadata` dictionary retains scenario provenance and evaluation audit fields (`effective_H_pre`, `active_loss_mw`, `ground_truth_nadir`) that `FeatureExtractor` is programmatically blocked from accessing.

**Automated Verification:** `dataset_validator.py` passes **15/15** checks (`all_passed = True`, SHA-256 `dad710b5233e19831871bbb6812b6629589fbd200ace867e221a2f72421f7a1c`): zero duplicate IDs, zero channel leaks, uniform $\Delta t$, COI label consistency, zero partition overlap, canonical 14-column ordering, Check 14 pre-nadir causality (**$750/750$ [$100.0\%$]** strictly causal for $T_{\text{obs}} \in \{0.5, 1.0, 1.5\}\text{ s}$; **$749/750$ [$99.9\%$]** at $T_{\text{obs}} = 2.0\text{ s}$ with **1** documented heavy-load exclusions reaching $t_{\text{nadir}} \le 3.00\text{ s}$), and Check 15 turbine limits and arrest (applied $P_m$ versus nameplate from the network data: $0.0\text{ MW}$ maximum excess, $0$ violations; pre-clip governor-state overshoot $0.0079\text{ pu}$ against a $0.01\text{ pu}$ tolerance, $0$ violations; $272$ saturated, $0$ non-arresting). The full codebase is backed by **304 automated `pytest` tests** (155 unit/integration + 149 end-to-end).

**Table I: Disjoint Scenario-Level Partitioning and Operating Regimes ($N = 750$)**

| Partition | Regime | Operating Domain | $N$ | Share | Secure ($\ge 49.50\text{ Hz}$) | Insecure ($< 49.50\text{ Hz}$) | Mean / Min Nadir (Hz) |
|---|---|---|---:|---:|---:|---:|---|
| `train` | `id` | $\text{RES} \le 30\%$, $\lambda \in \{0.90, 1.00, 1.10\}$ | 148 | 19.7% | 71 (48.0%) | 77 (52.0%) | $49.4610$ / $48.7016$ |
| `val` | `id` | $\text{RES} \le 30\%$, $\lambda \in \{0.90, 1.00, 1.10\}$ | 70 | 9.3% | 34 (48.6%) | 36 (51.4%) | $49.4392$ / $48.7358$ |
| `test` | `id` | Held-Out ID ($\text{RES} \le 30\%$, $\lambda \in [0.90, 1.10]$) | 52 | 6.9% | 21 (40.4%) | 31 (59.6%) | $49.4269$ / $48.8165$ |
| `ood_test` | `ood_res` | Unseen High RES ($40\text{–}50\%$), $\lambda \in [0.90, 1.10]$ | 180 | 24.0% | 49 (27.2%) | 131 (72.8%) | $49.2042$ / $48.1983$ |
| `ood_test` | `ood_load` | $\text{RES} \le 30\%$, Unseen Light Load $\lambda \in \{0.70, 0.80\}$ | 180 | 24.0% | 109 (60.6%) | 71 (39.4%) | $49.5439$ / $48.7262$ |
| `ood_test` | `ood_combined` | High RES ($40\text{–}50\%$) + Light Load $\{0.70, 0.80\}$ | 120 | 16.0% | 45 (37.5%) | 75 (62.5%) | $49.3408$ / $48.2096$ |
| **Total** | **All** | **Full Combinatorial Grid** | **750** | **100.0%** | **329 (43.9%)** | **421 (56.1%)** | **$49.3956$ / $48.1983$** |

### C. PMU Emulation, COI-vs.-PMU Gap and 14 Canonical Causal Features

`PMURecorder` emulates IEEE C37.118.1/.2 [4], [5], [32] streams at $50\text{ fps}$ ($\Delta t = 20\text{ ms}$) or $25\text{ fps}$ with wrap-safe phase-angle interpolation (`[-180, 180)` deg). Without accessing internal rotor speeds or $H_{\text{eff}}$, wide-area frequency is reconstructed from observed bus frequencies via bus-count area weighting:

$$f_{\text{sys,pmu}}(t_k) = \frac{1}{39}\sum_{a=1}^{3} w_a \left(\frac{1}{|\mathcal{B}_{\text{obs},a}|}\sum_{b \in \mathcal{B}_{\text{obs},a}} f_{\text{bus}}(t_k, b)\right), \qquad (w_1, w_2, w_3) = (9, 15, 15).$$

**Bus-Count PMU vs. Inertia-Weighted COI Discrepancy:** Because network bus frequencies follow an electrical-distance-weighted frequency divider [25] rather than exact generator inertia weights, $f_{\text{sys,pmu}}(t)$ differs slightly from true $f_{\text{COI}}(t)$. Over the primary $[1, 2]\text{ s}$ window across all $750$ scenarios, the waveform RMSE averages **$3.17\text{ mHz}$** (ID-All $2.53\text{ mHz}$, OOD-All $3.53\text{ mHz}$, OOD-RES $4.78\text{ mHz}$, max $13.59\text{ mHz}$), and the absolute nadir difference averages $2.15\text{ mHz}$ (max $15.57\text{ mHz}$). This quantified structural floor explains why clean Ridge errors stabilize near $3.0\text{–}5.6\text{ mHz}$.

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

Direct binary classifiers discard continuous physical severity ($49.49\text{ Hz}$ vs. $48.20\text{ Hz}$). Our proposed screening pipeline separates continuous physical nadir regression from probability calibration and conformal uncertainty quantification:

1. **Physics-Informed Regularized Linear Nadir Regressor (`Ridge`):** Fits a train-standardized L2-regularized linear model (`StandardScaler` + `Ridge`, $\alpha$ selected strictly on `val` or inner CV) over the 14 causal PMU features, bounded to physical limits $[45.0, 50.5]\text{ Hz}$. Because early single-lag swing trajectories obey an approximately linear map from initial ROCOF, cumulative frequency integral, and boundary drop to $f_{\text{nadir}}$, global linear weights avoid tree-leaf quantization and extrapolate smoothly beyond training-set nadir floors.
2. **Leak-Free Two-Stage Probability Calibration (`Platt` & Pooled `PAVA Isotonic`):** Using 5-fold stratified out-of-fold (OOF) predictions $s_{\text{oof}} = \hat{f}_{\text{nadir}}(\mathbf{x})$ across `train + val` ($N_{\text{cal}} = 218$, zero `test`/`ood_test` access), continuous nadir scores map monotonically to calibrated probabilities $\hat{P}(y_{\text{sec}} = 1 \mid s)$ via: (i) **Platt scaling** [20] $(1 + \exp(-(As + B)))^{-1}$ subject to physical monotonicity $A > 0$ (learned $A = 74.5693$, $B = -3690.9075$, midpoint $-B/A = 49.4963\text{ Hz}$); and (ii) **PAVA isotonic regression** [21], [22] (`6` knots, `fallback_used = False`).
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

Table III and Fig. 3 establish the central generalization result across all three disjoint structural transfer axes ($N = 270$ ID scenarios, $T_{\text{obs}} = 1.0\text{ s}$). **Ridge ranks first on every grouped CV axis**, achieving pooled MAE of **$4.3\text{ mHz}$** in LOGO (worst bus `gen_38` = $14.4\text{ mHz}$, $R^2 = 0.9993$), **$4.4\text{ mHz}$** in LOLO (worst `loss_1.00` = $6.2\text{ mHz}$, $R^2 = 0.9994$), and **$3.3\text{ mHz}$** in LORO (worst `res_30pct` = $4.2\text{ mHz}$, $R^2 = 0.9997$), followed closely by Poly Swing Surrogate ($4.7$ / $5.8$ / $3.7\text{ mHz}$).

By contrast, tree ensembles incur substantially larger transfer errors (GBDT: $11.6$ / $22.0$ / $8.8\text{ mHz}$; RF: $13.0$ / $26.4$ / $10.0\text{ mHz}$; HistGradientBoosting: $14.3$ / $30.3$ / $12.1\text{ mHz}$) due to step-function leaf boundaries across unseen contingency magnitudes (`gen_30`, `loss_1.00`). Most strikingly, **MLP collapses under unseen-generator transfer**, surging to **$52.5\text{ mHz}$ LOGO MAE** (worst fold `gen_39` = **$245.5\text{ mHz}$**, $R^2 = 0.5806$) and **$32.8\text{ mHz}$ LOLO MAE** (worst `loss_0.70` = $48.3\text{ mHz}$)—a classic structural extrapolation failure hidden by random splits, echoing cautionary findings in [28]. On grouped classification (Fig. 3c), `Calibrated Ridge (Isotonic)` achieves $1/270$ missed insecure in LOGO ($F_1 = 0.9921$, Brier $0.0090$) and $1/270$ in LOLO (Brier $0.0159$), outperforming `Calibrated GBDT (Platt)` ($3$ LOGO / $2$ LOLO missed) and direct `Logistic Regression` ($9$ LOGO / $5$ LOLO missed).

**Table III: Primary Generalization — Grouped Cross-Validation Across All $N = 270$ ID Scenarios ($T_{\text{obs}} = 1.0\text{ s}$)**

| Regressor | LOGO Pooled MAE (mHz) | LOGO Fold 95% CI (mHz) | LOGO Worst Fold (mHz) | LOGO $R^2$ | LOLO Pooled / Worst (mHz) | LORO Pooled / Worst (mHz) |
|---|---:|---|---:|---:|---:|---:|
| **Ridge Linear** | **4.3** | $[1.5, 7.0]$ | **14.4** (`gen_38`) | **0.9993** | **4.4** / **6.2** | **3.3** / **4.2** |
| Poly Swing Surrogate | 4.7 | $[2.5, 6.9]$ | 10.9 (`gen_38`) | 0.9993 | 5.8 / 8.8 | 3.7 / 4.3 |
| Gradient Boosting (GBDT) | 11.6 | $[2.7, 20.6]$ | 42.6 (`gen_30`) | 0.9907 | 22.0 / 42.3 | 8.8 / 11.9 |
| Random Forest | 13.0 | $[3.4, 22.7]$ | 45.5 (`gen_30`) | 0.9881 | 26.4 / 55.4 | 10.0 / 14.6 |
| HistGradientBoosting (sklearn) | 14.3 | $[4.0, 24.5]$ | 47.9 (`gen_30`) | 0.9836 | 30.3 / 52.5 | 12.1 / 17.1 |
| Decision Tree (CART) | 14.4 | $[5.5, 23.4]$ | 44.1 (`gen_30`) | 0.9873 | 26.5 / 42.0 | 12.2 / 15.3 |
| SVR (RBF) | 19.6 | $[1.3, 38.0]$ | 73.5 (`gen_39`) | 0.9731 | 59.1 / 141.5 | 9.3 / 20.4 |
| MLP Regressor | 52.5 | $[0.0, 108.6]$ | 245.5 (`gen_39`) | 0.5806 | 32.8 / 48.3 | 9.0 / 12.2 |
| Physics SFR (Zero-Fit) | 109.5 | $[68.5, 150.6]$ | 257.4 (`gen_39`) | 0.7080 | 109.5 / 144.0 | 109.5 / 127.7 |

![Grouped CV generalization across LOGO, LOLO, and LORO](../results/figures/fig16_grouped_cv_generalization.png)
*Fig. 3: Primary grouped cross-validation ($N = 270$ ID scenarios): (a) pooled MAE across LOGO, LOLO, and LORO; (b) per-bus LOGO MAE revealing MLP's severe collapse on Bus 39 ($245.5\text{ mHz}$); (c) grouped classification Brier score and missed-insecure counts.*

### B. Held-Out ID Interpolation and Out-of-Distribution Generalization

Table IV reports secondary held-out ID interpolation ($N = 52$) and unseen OOD domain-shift performance ($N = 480$) with Holm-adjusted permutation $p$-values [31] against Ridge (Figs. 4–5). On ID test, Ridge ($3.0\text{ mHz}$, $R^2 = 0.9998$) significantly outperforms GBDT ($7.9\text{ mHz}$), HistGradientBoosting ($9.0\text{ mHz}$), RF ($8.7\text{ mHz}$), CART ($13.0\text{ mHz}$), zero-fit Physics SFR ($124.5\text{ mHz}$), and Mean ($210.6\text{ mHz}$), all with $p_{\text{Holm}} = 0.0018$. Ridge is also significantly better than the Poly Swing surrogate on ID test ($4.2\text{ mHz}$, $p_{\text{Holm}} = 0.0318$). Against MLP ($3.2\text{ mHz}$, $p_{\text{Holm}} = 0.6239$) the ID difference is not statistically significant, and against SVR ($4.0\text{ mHz}$, $p_{\text{Holm}} = 0.4335$) it is not statistically significant. On OOD-All, MLP stays within a few mHz of Ridge ($5.8$ vs. $5.6\text{ mHz}$, $p_{\text{Holm}} = 0.4933$, not statistically significant; practical effect: negligible (<5 mHz; below typical PMU frequency noise floor)) because all 10 generator buses appear in `train`; LOGO (Table III) shows that MLP does not transfer to unseen buses. The Poly Swing surrogate is the one model that beats Ridge on OOD-All ($5.2$ vs. $5.6\text{ mHz}$, $p_{\text{Holm}} = 0.0336$). The gap is statistically significant but practically negligible ($0.5\text{ mHz}$, below PMU noise). Both models remain far ahead of every tree ensemble.

Across unseen OOD regimes ($N = 480$, Fig. 5), Ridge maintains **$5.6\text{ mHz}$** OOD-All MAE ($6.4\text{ mHz}$ `OOD-RES`, $3.9\text{ mHz}$ `OOD-Load`, $7.1\text{ mHz}$ `OOD-Combined`, $R^2 = 0.9993$), significantly beating GBDT ($17.2\text{ mHz}$), RF ($20.7\text{ mHz}$), HistGradientBoosting ($24.5\text{ mHz}$), CART ($25.3\text{ mHz}$), SVR ($48.2\text{ mHz}$), and Physics SFR ($116.7\text{ mHz}$, all $p_{\text{Holm}} = 0.0018$). Under `OOD-RES` ($40\%\text{–}50\%$ RES), extreme low-inertia nadirs fall to $48.1983\text{ Hz}$—below the minimum training leaf ($48.7016\text{ Hz}$)—inducing leaf-floor clipping that raises GBDT MAE to $26.8\text{ mHz}$ ($\text{P95 }|e| = 112.1\text{ mHz}$) whereas Ridge extrapolates smoothly at $6.4\text{ mHz}$.

**Table IV: Continuous Nadir Regression on Held-Out ID ($N = 52$) and OOD-All ($N = 480$) with Holm-Adjusted Tests vs. Ridge ($T_{\text{obs}} = 1.0\text{ s}$)**

| Regressor | Val MAE (mHz) | ID MAE (mHz) | ID 95% CI (Hz) | ID $R^2$ | ID $p_{\text{Holm}}$ vs. Ridge | OOD-All MAE (mHz) | OOD $p_{\text{Holm}}$ vs. Ridge |
|---|---:|---:|---|---:|---:|---:|---:|
| **Ridge Linear** | **3.6** | **3.0** | $[0.0022, 0.0037]$ | **0.9998** | — | **5.6** | — |
| MLP Regressor | 3.3 | 3.2 | $[0.0025, 0.0040]$ | 0.9997 | 0.6239 (n.s.) | 5.8 | 0.4933 (n.s.) |
| Poly Swing Surrogate | 3.7 | 4.2 | $[0.0032, 0.0053]$ | 0.9995 | **0.0318** | 5.2 | **0.0336** |
| SVR (RBF) | 10.8 | 4.0 | $[0.0025, 0.0061]$ | 0.9990 | 0.4335 (n.s.) | 48.2 | **0.0018** |
| Gradient Boosting (GBDT) | 9.3 | 7.9 | $[0.0059, 0.0105]$ | 0.9978 | **0.0018** | 17.2 | **0.0018** |
| HistGradientBoosting (sklearn) | 14.0 | 9.0 | $[0.0070, 0.0111]$ | 0.9978 | **0.0018** | 24.5 | **0.0018** |
| Random Forest | 10.8 | 8.7 | $[0.0063, 0.0116]$ | 0.9973 | **0.0018** | 20.7 | **0.0018** |
| Decision Tree (CART) | 15.3 | 13.0 | $[0.0093, 0.0183]$ | 0.9930 | **0.0018** | 25.3 | **0.0018** |
| Physics SFR (Zero-Fit) | 111.7 | 124.5 | $[0.1030, 0.1501]$ | 0.6311 | **0.0018** | 116.7 | **0.0018** |
| Constant Mean Baseline | 232.1 | 210.6 | $[0.1761, 0.2517]$ | -0.0116 | **0.0018** | 275.2 | **0.0018** |

*(n.s. = not statistically significant at $\alpha = 0.05$ after Holm step-down FWER adjustment.)*

![Regressor benchmark comparison](../results/figures/fig06_regression_model_comparison.png)
*Fig. 4: Held-out ID test MAE, RMSE, P95 $|e|$, and 95% paired bootstrap confidence intervals across all benchmarked regressors ($N = 52$).*

![OOD generalization and split conformal intervals](../results/figures/fig10_ood_generalization.png)
*Fig. 5: Cross-regime OOD generalization ($N = 480$): (a) GBDT continuous nadir MAE and P95 $|e|$ across ID and OOD regimes, (b) Calibrated GBDT (Platt) security $F_1$ and missed-insecure rate, (c) Calibrated GBDT (Platt) Brier/ECE stability, and (d) 95% locally-weighted/unweighted split conformal (Ridge and GBDT) and GBDT CQR interval widths and coverage.*

### C. Regress-Then-Calibrate Security Classification, Reliability and Validation-Locked $\tau$

Table V compares the two-stage `Calibrated Ridge` and `Calibrated GBDT` models against all five direct binary classifiers on held-out ID test ($N = 52$; MCE intentionally omitted). Both `Calibrated Ridge (Platt)` (Val Brier $0.0048$, Test Brier $0.0069$, $F_1 = 1.0000$, $0/31$ missed) and `Calibrated Ridge (Isotonic)` (Val Brier $0.0047$, Test Brier $0.0000$, $F_1 = 1.0000$, $0/31$ missed) have the lowest test Brier scores of all classifiers; on validation, `Calibrated GBDT (Isotonic)` is lower (Val Brier $0.0036$). The isotonic test Brier of $0.0000$ means the $52$ ID-test cases are perfectly separated and isotonic regression outputs probabilities of exactly 0 or 1. That is zero errors on $52$ cases, not evidence of perfect calibration, and a probability of exactly 1 is not a defensible risk estimate for a safety decision; Platt scaling, which never outputs 0 or 1, is the variant we recommend for operational use. Under Holm-adjusted paired tests on $N = 52$ [31], `Calibrated Ridge (Isotonic)` significantly reduces Brier loss relative to `Calibrated GBDT (Platt)` ($p_{\text{Holm}} = 0.0016$), whereas differences among `Calibrated GBDT (Platt)` and the direct classifiers are not statistically significant at $N = 52$ ($p_{\text{Holm}} \ge 0.3233$). On `OOD-All` ($N = 480$), `Calibrated Ridge (Platt)` achieves Brier $0.0105$, ECE $0.0208$, $F_1 = 0.9831$ ($7$ missed at $\tau = 0.50$), and `Calibrated Ridge (Isotonic)` achieves Brier $0.0038$, ECE $0.0059$, $F_1 = 0.9926$ with $1/277$ missed. Fig. 6 displays the learned calibration curves and 10-bin reliability diagram across all $N = 532$ held-out scenarios with explicit per-bin sample counts.

**Table V: Regress-Then-Calibrate vs. Direct Security Classifiers on Held-Out ID Test ($N = 52$, $\tau = 0.50$)**

| Classifier Model | Val Brier | Test Brier | Test ECE | Test $F_1$ | PR-AUC | ROC-AUC | Missed Insec. |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Calibrated Ridge (Platt)** | **0.0048** | 0.0069 | 0.0291 | **1.0000** | **1.0000** | **1.0000** | **0/31** |
| **Calibrated Ridge (Isotonic)** | **0.0047** | **0.0000** | **0.0000** | **1.0000** | **1.0000** | **1.0000** | **0/31** |
| Calibrated GBDT (Platt) | 0.0058 | 0.0156 | 0.0282 | 0.9767 | 0.9955 | 0.9969 | 1/31 |
| Calibrated GBDT (Isotonic) | 0.0036 | 0.0145 | 0.0161 | 0.9767 | 0.9955 | 0.9969 | 1/31 |
| Random Forest (Direct) | 0.0084 | 0.0077 | 0.0228 | 0.9767 | 1.0000 | 1.0000 | 1/31 |
| HistGradientBoosting (Direct) | 0.0143 | 0.0106 | 0.0063 | 0.9767 | 0.9989 | 0.9992 | 1/31 |
| Uncalibrated GBDT (Direct) | 0.0138 | 0.0191 | 0.0196 | 0.9767 | 0.9773 | 0.9839 | 1/31 |
| Decision Tree (Direct) | 0.0063 | 0.0192 | 0.0192 | 0.9767 | 0.9773 | 0.9839 | 1/31 |
| Logistic Regression (Direct) | 0.0078 | 0.0219 | 0.0238 | 0.9767 | 0.9930 | 0.9954 | 1/31 |

**Validation-Only Locked Safety Threshold $\tau$ (Fig. 7c):** Selecting $\tau$ strictly on OOF `train + val` ($N = 218$, $113$ insecure) via `Val_Zero_Missed_Safe` chooses **$\tau = 0.66$** for `Calibrated Ridge (Platt)` (OOF $0$ missed, 95% Clopper-Pearson upper FNR $\le 2.62\%$, $3$ FA). Evaluated once on locked held-out splits, this single threshold achieves **$0/52$ ID missed ($F_1 = 1.0000$)** and **$1/480$ OOD-All missed ($2$ FA, $F_1 = 0.9926$)**. For `Calibrated GBDT (Platt)`, OOF `Val_Zero_Missed_Safe` selects $\tau = 0.70$ ($1$ ID missed, $0$ OOD missed, $F_1 = 0.9900$), while theoretical Bayes cost ratios $C_{\text{FN}}/C_{\text{FP}} \in \{5, 10, 20\}$ ($\tau = 0.8333, 0.9091, 0.9524$) achieve $0$ ID and $0$ OOD missed at the cost of $14\text{–}17$ OOD false alarms [16].

![Calibration curves and 10-bin reliability diagram](../results/figures/fig08_calibration_reliability.png)
*Fig. 6: (a) Learned 5-fold cross-fit Calibrated GBDT Platt and 6-knot PAVA Isotonic curves; (b) 10-bin reliability diagram across Calibrated Ridge, Calibrated GBDT, and direct GBDT on $N = 532$ held-out scenarios with per-bin counts; (c) bin sample histogram; (d) Val vs. ID Test Brier and ECE.*

![Classification comparison and OOF validation safety sweep](../results/figures/fig07_classification_and_safety.png)
*Fig. 7: (a) Calibrated GBDT (Platt) held-out ID confusion matrix at $\tau = 0.50$ (1/31 missed; cf. Table V 0/31 for Calibrated Ridge); (b) 9-classifier comparison; (c) Calibrated GBDT (Platt) validation-only OOF safety threshold sweep ($N = 218$, zero test-set threshold tuning).*

### D. Distribution-Free Split Conformal Uncertainty Quantification

Table VI benchmarks all five distribution-free conformal predictors calibrated strictly on disjoint `val` ($N_{\text{cal}} = 70$, finite-sample ID guarantee $95.77\%$) [29], [30]. **Locally-Weighted Split Conformal Ridge** delivers the sharpest valid intervals: **$0.0208\text{ Hz}$** mean ID width at **$96.2\%$** coverage ($100.0\%$ within $\pm 0.10\text{ Hz}$ of $49.50\text{ Hz}$, $n = 14$)—**$3.2\times$ narrower** than Locally-Weighted GBDT ($0.0670\text{ Hz}$) and **$16.5\times$ narrower** than GBDT CQR ($0.3441\text{ Hz}$). Under OOD shift, constant-width Unweighted Split Ridge drops to $88.1\%$ coverage, whereas Locally-Weighted Split Ridge automatically expands $+18.3\%$ to **$0.0246\text{ Hz}$** ($+61.9\%$ on `OOD-RES`), lifting OOD-All coverage back to **$91.5\%$** ($94.9\%$ near $49.50\text{ Hz}$, $n = 117$).

**Table VI: 95% Split Conformal & CQR Uncertainty Quantification ($N_{\text{cal}} = 70$, Guarantee $95.77\%$)**

| Conformal Predictor | ID Width (Hz) | ID Cov. (%) | ID $\pm 0.10\text{ Hz}$ Cov. | OOD-All Width (Hz) | OOD $\Delta$Width | OOD-All Cov. (%) | OOD $\pm 0.10\text{ Hz}$ Cov. |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Locally-Weighted Split Ridge** | **0.0208** | **96.2** | 100.0% | **0.0246** | $+18.3\%$ | **91.5** | 94.9% |
| Unweighted Split Ridge | 0.0248 | 100.0 | 100.0% | 0.0248 | $0.0\%$ | 88.1 | 97.4% |
| Locally-Weighted Split GBDT | 0.0670 | 100.0 | 100.0% | 0.0793 | $+18.3\%$ | 92.7 | 100.0% |
| Unweighted Split GBDT | 0.1084 | 100.0 | 100.0% | 0.1084 | $0.0\%$ | 93.8 | 100.0% |
| GBDT CQR [30] | 0.3441 | 96.2 | 92.9% | 0.3597 | $+4.5\%$ | 92.3 | 100.0% |

---

## VI. Reserve-Adequacy Sweep: Explaining Model-Class Selection Physically

To determine *why* linear Ridge dominates tree ensembles at $20\%$ spinning reserve—and to identify the exact physical threshold where nonlinear ML becomes necessary—we re-simulated the complete $750$-scenario grid across four spinning-reserve margins: **$10\%$** (reserve-starved, below the $16.1\%$ largest-unit share), **$15\%$** (borderline), **$20\%$** (primary), and **nameplate only** (no dispatch-relative cap) (zero valve clipping), re-tuning every model strictly on `train -> val` at each margin (Table VII, Fig. 8).

**Table VII: Reserve-Adequacy Sweep Across All $N = 750$ Scenarios ($T_{\text{obs}} = 1.0\text{ s}$; MAE in mHz)**

| Reserve Margin | Sat. / $750$ | Non-Arrest | Lowest Nadir (Hz) | Ridge ID / OOD | Poly ID / OOD | GBDT ID / OOD | RF ID / OOD | HGB ID / OOD | MLP ID / OOD | Physics SFR ID / OOD | Ridge / GBDT ID Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **$10\%$ (Starved)** | 564 | 95 | 45.3096 | 108.6 / 167.8 | 88.9 / 189.1 | **43.2** / 147.0 | **38.9** / 154.4 | **37.9** / 158.1 | **33.9** / **183.3** | 152.8 / 192.1 | **2.51** |
| $15\%$ (Borderline) | 404 | 8 | 47.4263 | **3.3** / **17.8** | 4.4 / 17.0 | 8.0 / 28.5 | 8.5 / 31.7 | 8.8 / 35.9 | 3.1 / 17.6 | 124.3 / 118.9 | 0.41 |
| **$20\%$ (Primary)** | 272 | 0 | 48.1983 | **3.0** / **5.6** | 4.2 / 5.1 | 7.9 / 17.2 | 8.3 / 20.1 | 9.0 / 24.5 | 2.7 / 5.7 | 124.5 / 116.7 | 0.38 |
| Nameplate only (no reserve cap) | 92 | 0 | 48.1983 | **3.0** / **5.0** | 4.2 / 4.5 | 7.7 / 16.6 | 8.4 / 19.5 | 8.9 / 23.9 | 3.3 / 5.3 | 124.5 / 117.4 | 0.39 |

**Physical Explanation of the Regime Crossover:** At $20\%$ reserve and with only the nameplate cap, the closed-loop swing-governor dynamics operate predominantly in the linear regime; as established in Section II-B, uniform RES scaling preserves aggregate $(\omega_n, \zeta)$, making $f_{\text{nadir}}$ a nearly affine functional of early causal trajectories (`freq_dev_integral`, `freq_drop_end`, `rocof_mean`) [24], [26]. Consequently, Ridge beats GBDT by a ratio of $0.38$ ID ($0.33$ OOD), while trees pay a discretization penalty. At borderline $15\%$ reserve, $404$ scenarios saturate and $8$ severe OOD events fail to arrest, nudging Ridge OOD MAE from $5.6$ to $17.8\text{ mHz}$ while keeping linear models ahead. Once reserve drops below the largest-unit share to **$10\%$**, however, $564/750$ contingencies hit valve ceilings across up to $10$ generators and $95$ trajectories fail to arrest within $10\text{ s}$ (nadirs down to $45.3096\text{ Hz}$). These hard saturation kinks [7] shatter linear superposition: Ridge ID MAE jumps from $3.0$ to **$108.6\text{ mHz}$** (OOD $167.8\text{ mHz}$), and **every nonlinear model decisively overtakes Ridge on ID test** (`MLP` $33.9\text{ mHz}$, `HGB` $37.9\text{ mHz}$, `RF` $38.9\text{ mHz}$, `GBDT` $43.2\text{ mHz}$; Ridge/GBDT ID ratio reverses from $0.38$ to **$2.51$**). Rather than universally advocating deep or tree-based models, model complexity should be selected according to whether the grid's operating envelope crosses governor saturation limits.

![Reserve-adequacy sweep regime crossover](../results/figures/fig15_reserve_adequacy_sweep.png)
*Fig. 8: Reserve-adequacy sweep across $10\%, 15\%, 20\%$ reserve margins and the nameplate-only case ($N = 750$ each): (a) ID and OOD MAE crossover between Ridge and nonlinear models as saturation activates; (b) saturated contingency count, non-arresting count, and worst-case nadir.*

---

## VII. Operational Stress Testing and Sensitivity Analyses

### A. Unconfounded Matched-Noise vs. Clean-Mismatch PMU Study ($0\text{–}20\text{ mHz}$)

Evaluating a clean-trained Ridge model on noisy test PMU streams confounds model capacity with train/test distribution mismatch. Table VIII and Fig. 9 separate these effects across $5$ independent noise trials ($\sigma_f \in \{0, 2, 5, 10, 20\}\text{ mHz}$, with IEEE C37.118 / IEC/IEEE 60255-118-1 $5\text{ mHz}$ steady-state compliance [4], [32]) using disjoint scenario-grouped training and test noise seeds. Under clean-mismatched evaluation at $20\text{ mHz}$, Ridge degrades to $20.9 \pm 1.5\text{ mHz}$ ID / $19.8 \pm 0.3\text{ mHz}$ OOD (and unregularized $\alpha = 10^{-4}$ clean Ridge degrades to $262.0\text{ mHz}$). When trained with matched noise, **Matched-Noise Ridge cuts $20\text{ mHz}$ error by $4.5\times$ ID and $4.0\times$ OOD**—achieving **$3.5 \pm 0.2\text{ mHz}$ ID / $5.2 \pm 0.1\text{ mHz}$ OOD at $5\text{ mHz}$** and **$4.6 \pm 0.3\text{ mHz}$ ID / $5.0 \pm 0.0\text{ mHz}$ OOD at $20\text{ mHz}$**, outperforming Matched-Noise GBDT at every noise level while holding ID $F_1 = 1.0000$ and OOD Platt Brier $\le 0.0102$ (Isotonic Brier $0.0036$ at $5\text{ mHz}$).

**Table VIII: Matched-Noise vs. Clean-Mismatched PMU Stress Study (5 Trials, MAE Mean $\pm$ SD in mHz)**

| Noise $\sigma_f$ | Matched Ridge ID / OOD | Mismatched Ridge ID / OOD | Matched GBDT ID / OOD | Matched Ridge OOD Platt Brier / $F_1$ | Matched GBDT OOD Platt Brier / $F_1$ |
|---:|---|---|---|---|---|
| $0\text{ mHz}$ | $3.4$ / $5.5$ | $3.4$ / $5.5$ | $7.9$ / $17.2$ | $0.0100$ / $0.9854$ | $0.0111$ / $0.9760$ |
| **$5\text{ mHz}$ (C37.118)** | **$3.5 \pm 0.2$** / **$5.2 \pm 0.1$** | $4.9 \pm 0.3$ / $5.6 \pm 0.1$ | $7.6 \pm 0.3$ / $17.0 \pm 0.1$ | **$0.0101$** / **$0.9826$** | $0.0112$ / $0.9783$ |
| $10\text{ mHz}$ | **$3.8 \pm 0.3$** / **$5.0 \pm 0.1$** | $9.3 \pm 0.4$ / $9.0 \pm 0.2$ | $7.8 \pm 0.2$ / $16.0 \pm 0.1$ | **$0.0097$** / **$0.9893$** | $0.0118$ / $0.9750$ |
| **$20\text{ mHz}$ (Stress)** | **$4.6 \pm 0.3$** / **$5.0 \pm 0.0$** | $20.9 \pm 1.5$ / $19.8 \pm 0.3$ | $6.5 \pm 0.5$ / $15.7 \pm 0.1$ | $0.0102$ / $0.9840$ | $0.0104$ / $0.9831$ |

![Matched-noise vs clean-mismatch PMU robustness](../results/figures/fig11_pmu_noise_robustness.png)
*Fig. 9: Unconfounded PMU noise robustness ($\sigma_f \in [0, 20]\text{ mHz}$, 5 trials): matched-noise training completely resolves clean-mismatch degradation for Ridge across both ID and OOD splits.*

### B. Disturbance Detection-Delay ($0\text{–}200\text{ ms}$) and Pre-Event Baseline Sensitivity

Because online deployments detect fault onset with finite latency $\delta_{\text{det}} > 0$ rather than oracle $t_0$, Fig. 10 sweeps detection delays $\delta_{\text{det}} \in \{0, 40, 80, 120, 160, 200\}\text{ ms}$ ($0\text{–}10$ frames at $50\text{ fps}$) with $T_{\text{obs}} = 1.0\text{ s}$ under both nominal $50.000\text{ Hz}$ referencing and a $1\text{ s}$ pre-event moving-average baseline. Across all $750$ scenarios up to $200\text{ ms}$ delay, **$0$ ID and $0$ OOD causal exclusions** occur, retaining minimum pre-nadir lead times of $0.8727\text{ s}$ (ID) and $0.7400\text{ s}$ (OOD). Anchoring frequency drops to the $1\text{ s}$ pre-event baseline reduces Ridge's $200\text{ ms}$-delay MAE—from $272.4$ to **$164.1\text{ mHz}$** clean ID, and at $5\text{ mHz}$ noise from $231.4$ to **$132.5\text{ mHz}$** ID and $200.4$ to **$111.7\text{ mHz}$** OOD, slashing OOD missed insecure from $117.8$ to $50.0$. Notably, Calibrated GBDT maintains **$0.0$ OOD missed emergencies** across $40\text{–}200\text{ ms}$ because shifted windows capture deeper late-window excursions that bias tree predictions conservatively downward. **Why Ridge degrades so sharply:** every model in this sweep is trained only on windows that start exactly at $t_0$ and is then evaluated on windows shifted by $\delta_{\text{det}}$, so the error is a train/serve misalignment rather than a loss of information. With the nominal reference at $200\text{ ms}$, Calibrated Ridge (Platt) misses $26$ of the $31$ insecure ID-test cases and $141$ of the $277$ insecure OOD cases. The pre-event baseline lowers this to $17$ and $74$, which is still unacceptable for a safety screen. We therefore retrained Calibrated Ridge (Platt) on train-split windows at every swept delay ($0\text{–}200\text{ ms}$) and calibrated it on val-split windows at the same delays; test and OOD windows are untouched. With the nominal reference, this delay-augmented model has a $200\text{ ms}$ MAE of **$4.2\text{ mHz}$** ID and $5.2\text{ mHz}$ OOD and misses $1$ ID and $5$ OOD insecure cases ($9.2$ / $10.6\text{ mHz}$ at $5\text{ mHz}$ noise). The cost is a small loss at zero delay ($5.5$ vs. $3.0\text{ mHz}$ ID). The degradation is therefore a training-protocol artefact that delay-augmented training removes, not a limit of the feature set.

![Detection-delay and pre-event baseline sensitivity](../results/figures/fig17_detection_delay_sweep.png)
*Fig. 10: Disturbance detection-delay sweep ($\delta_{\text{det}} \in [0, 200]\text{ ms}$): (a) clean MAE with nominal 50 Hz vs. 1 s pre-event baseline; (b) OOD Brier and $F_1$ at $5\text{ mHz}$ noise; (c) remaining pre-nadir lead time.*

### C. Observation Window, Feature Interpretability, Sparse PMU and 25-fps Sensitivity

- **Observation Window ($T_{\text{obs}} \in \{0.5, 1.0, 1.5, 2.0\}\text{ s}$, Fig. 11):** Ridge MAE improves monotonically from $6.3 \to 3.0 \to 3.0 \to 2.6\text{ mHz}$ ID and $9.0 \to 5.6 \to 4.4 \to 3.8\text{ mHz}$ OOD, while GBDT shifts from $11.9 \to 7.9 \to 6.2 \to 6.4\text{ mHz}$ ID. Because $T_{\text{obs}} = 2.0\text{ s}$ incurs $1$ non-causal OOD exclusions ($t_{\text{lead,min}} = -0.060\text{ s}$), **$T_{\text{obs}} = 1.0\text{ s}$** provides the best earliness-accuracy operating point ($100\%$ causal, $1.29\text{ s}$ mean / $0.94\text{ s}$ min lead time).
- **Physical Feature Hierarchy:** Held-out permutation importance (5-seed rank Spearman $\rho = 0.8580$) ranks cumulative kinetic-energy deficit `freq_dev_integral` first ($+168.7 \pm 14.2\text{ mHz}$ $\Delta\text{MAE}$, $75.7\%$ impurity), followed by `freq_drop_max` ($+28.8\text{ mHz}$), `freq_drop_end` ($+34.2\text{ mHz}$), and `rocof_mean` ($+15.0\text{ mHz}$)—consistent with locational interpretability analyses [17]. Dropping aggregate frequency features (`no_freq_level`) raises `train`-only GBDT ID MAE from $7.8$ to $13.4\text{ mHz}$, whereas spatial/angle features alone (`spatial_angle_only`, 5 features) still attain $F_1 = 0.9302$ ($29.8\text{ mHz}$ MAE).
- **Sparse PMU Observability & Reduced Reporting Rate:** Restricting instrumentation to the canonical **$13/39$-bus PMU subset ($33.3\%$ spatial coverage)** [13] preserves $10.2\text{ mHz}$ ID MAE ($F_1 = 1.0000$, $\text{FNR}_{\text{insecure}} = 0.0000$) and $22.1\text{ mHz}$ OOD MAE ($F_1 = 0.9854$). Halving the synchrophasor rate to **$25\text{ fps}$** shifts ID MAE by only $+0.2\text{ mHz}$ ($8.0\text{ mHz}$ ID, $19.8\text{ mHz}$ OOD, $F_1 = 0.9831$).

![Observation-window sensitivity](../results/figures/fig09_window_sensitivity.png)
*Fig. 11: Unsmoothed observation-window trade-off across $T_{\text{obs}} \in \{0.5, 1.0, 1.5, 2.0\}\text{ s}$ showing MAE/RMSE, security $F_1$, calibration Brier/ECE, and warning lead time.*

### D. Frame-Budget Online Latency Profiling

Desktop algorithmic execution was profiled via `time.perf_counter_ns()` ($10$ warmup + $100$ timed repetitions) on an `unknown` (Python `3.9.25`, NumPy `2.0.2`, scikit-learn `1.6.1`; Fig. 12). End-to-end online screening (window slicing $0.05\text{ ms}$, 14-feature extraction $0.33\text{ ms}$, regression $0.28\text{ ms}$, classification $0.24\text{ ms}$, calibration/decision $0.02\text{ ms}$) executes in **$0.90\text{ ms}$ median ($4.5\%$ of one $20\text{ ms}$ 50-fps PMU frame)**, **$1.47\text{ ms}$ P95 ($7.3\%$)**, and **$1.79\text{ ms}$ P99 ($9.0\%$)**; the Ridge + calibrated variant executes in **$0.80\text{ ms}$ median ($4.0\%$ of one frame)**. For reference only, a single 10-s numerical ODE simulation requires $52.31\text{ ms}$ median on the same CPU. These figures document desktop user-space Python computational overhead within a single PMU frame interval and do not constitute RTOS or relay certification.

![Online compute latency and scenario learning curve](../results/figures/fig13_latency_and_learning_curve.png)
*Fig. 12: (a) Six-stage desktop online compute latency in milliseconds and as percentage of one $20\text{ ms}$ (50 fps) PMU frame budget; (b) disjoint scenario-level learning curve ($20\%\text{–}100\%$ of `train`).*

---

## VIII. Threats to Validity, Limitations and Future Work

### A. Threats to Validity and Limitations

Eight specific methodological simplifications bound the external validity of this study and are reported candidly alongside their measured impacts:
1. **Electro-Mechanical Model Order:** Generators use classical 2nd-order swing dynamics (constant $E'$) with 1st-order lag governors ($T_g = 4.20\text{ s}$, no reheat) and Kron-reduced constant-impedance loads, omitting AVR/PSS flux decay, governor deadbands, boiler ramp limits [7], and dynamic induction-motor loads.
2. **Single Event Class:** All $750$ contingencies model under-frequency active-power generation loss; $N-2$ transmission-line outages, three-phase short circuits, load rejections, and over-frequency excursions are not simulated.
3. **Deterministic Grid and Uniform Governors:** Scenarios span a deterministic Cartesian grid with uniform governor parameters ($R = 5\%$, $T_g = 4.20\text{ s}$), creating $42/52$ neighbor overlap in the MD5 ID test split—mitigated here by elevating grouped CV (`LOGO`/`LOLO`/`LORO`) to primary generalization evidence.
4. **Oracle Disturbance Time in Training:** The headline models are trained using exact fault inception $t_0 = 1.0\text{ s}$; at $200\text{ ms}$ onset-detection delay this train/serve misalignment makes Calibrated Ridge miss most insecure cases (Section VII-B), training on delay-augmented windows removes most of this loss (Section VII-B), and a deployment should use that model, at a small cost in zero-delay accuracy.
5. **Nominal $50.000\text{ Hz}$ Pre-Event Reference in Training:** Training assumes an exact $50.000\text{ Hz}$ pre-fault steady state; sensitivity to pre-event frequency drift and delayed windows is quantified via the $1\text{ s}$ pre-event baseline sweep in Section VII-B.
6. **Bus-Count PMU vs. Inertia-Weighted COI Frequency:** Because online PMUs lack real-time generator inertia weights, area-weighted bus frequency incurs a $3.17\text{ mHz}$ mean RMSE gap relative to true COI frequency (up to $4.78\text{ mHz}$ under `OOD-RES`) [25].
7. **Simulation-Only PMU Emulation:** Additive Gaussian phasor noise and wrap-safe interpolation exclude physical PDC packet jitter, GPS phase jumps, CT/PT transients, bursty communication dropouts [11], and utility field recordings; desktop Python timing is not RTOS or hardware-in-the-loop (HIL) protection certification.
8. **Operating Envelope Bounded by Unit Ratings:** Turbine ceilings are capped at nameplate MVA, used as the MW limit (unity power factor). A sensitivity run with the stricter MW capability at each unit's pre-fault reactive output, $\sqrt{S^2 - Q_0^2}$, leaves every load level feasible pre-fault but saturates $351$ instead of $272$ scenarios at the design reserve margin, makes $17$ scenarios at $1.10\times$ load non-arresting within the horizon ($0$ at other loads), and flips $6$ security labels ($2$ in the ID split); the shipped results therefore assume reactive output does not reduce active-power headroom. Above about $1.00\times$ load the other units' rated headroom cannot replace a full trip of the largest unit ($713\text{ MW}$ available vs. $1,100\text{ MW}$ lost at $1.10\times$), so arrest there relies on load relief. At $1.20\times$ load the pre-fault dispatch itself exceeds a unit rating, so heavy-load extrapolation is outside this study; `OOD-Load` tests light-load extrapolation ($0.70\text{–}0.80\times$) only.

### B. Future Work

Building directly on the declared scope and physical crossover identified in this benchmark, the natural next study spans two targeted extensions:
1. **Reheat Turbine Dynamics (`TGOV1` or `IEEEG1`):** Incorporating standard multi-stage reheat turbine-governor models (`TGOV1` or `IEEEG1`) with realistic deadbands and valve rate limits to quantify how delayed secondary mechanical power delivery extends pre-nadir warning lead times and shifts the linear-to-nonlinear model-selection boundary.
2. **Randomised Scenario Sampling and Explicit Inverter-Based Resource (IBR) Modelling with Redispatched Power Flow:** Replacing the deterministic uniform-derating grid with randomized Monte Carlo / Latin-hypercube contingency sampling over heterogeneous generator fleets and spatially placed converter-interfaced wind/solar plants—including full AC power-flow redispatch, grid-forming virtual inertia, and converter current-limiting behavior.

---

## IX. Conclusion

This study evaluated strictly causal pre-nadir PMU-based frequency-security assessment across $750$ verified 50.0 Hz IEEE 39-bus contingencies under a nameplate-capped $20\%$ spinning-reserve margin and the $49.50\text{ Hz}$ security threshold ($0.10\text{ Hz}$ above the CERC IEGC 2023 Stage-1 UFLS setting). Rather than validating indiscriminate use of complex nonlinear learners, primary grouped cross-validation (`LOGO`/`LOLO`/`LORO`) and unseen OOD evaluations demonstrate a clear physical negative result: under adequate reserves, physics-informed **Calibrated Ridge** outperforms GBDT, HistGradientBoosting, and Random Forest across every structural transfer and OOD shift axis ($4.3\text{ mHz}$ LOGO, $4.4\text{ mHz}$ LOLO, $3.3\text{ mHz}$ LORO, $5.6\text{ mHz}$ OOD-All), while MLP collapses under leave-one-generator-out transfer ($52.5\text{ mHz}$, worst bus $245.5\text{ mHz}$). Sweeping spinning reserve from nameplate-only down to $10\%$ resolves the mechanism physically: reserve starvation triggers widespread valve saturation ($564/750$ saturated, $95$ non-arresting) that reverses the ranking in favor of nonlinear models. Coupling Calibrated Ridge with a validation-locked threshold ($\tau = 0.66$; $0/52$ ID and $1/480$ OOD missed), locally-weighted split conformal intervals ($0.0208\text{ Hz}$ ID / $0.0246\text{ Hz}$ OOD), and matched-noise training delivers fast ($0.90\text{ ms}$, $4.5\%$ of one $20\text{ ms}$ frame), calibrated, and physically transparent pre-nadir screening with $1.29\text{ s}$ mean warning lead time.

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
31. S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979. [Online]. Available: https://www.jstor.org/stable/4615733
32. *IEEE/IEC International Standard—Measuring Relays and Protection Equipment—Part 118-1: Synchrophasor for Power Systems—Measurements*, IEC/IEEE 60255-118-1-2018, Dec. 2018, doi: 10.1109/IEEESTD.2018.8577045.
