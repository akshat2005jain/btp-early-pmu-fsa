# NSUT B.Tech Project Final Presentation — Presenter Guide & Defense Playbook

- **Presentation Deck (Editable PPTX + Native Speaker Notes):** [BTP_Final_Presentation_NSUT.pptx](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/BTP_Final_Presentation_NSUT.pptx) (25 slides, 16:9 widescreen NSUT template)
- **Slide PDF (Visual-QA Verified, 25 pages):** [BTP_Final_Presentation_NSUT.pdf](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/BTP_Final_Presentation_NSUT.pdf)
- **Dynamic Build Script:** [build_nsut_deck.py](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/build_nsut_deck.py) + [speaker_notes.py](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/speaker_notes.py) + [presentation_config.json](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/presentation_config.json)
- **Data & Citation Single Sources of Truth:** [summary.json](file:///Users/akshat/Desktop/btp-early-pmu-fsa/results/summary.json) and [references_verified.json](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/references_verified.json) (34 verified citations; 28 DOI + 6 ISBN/URL/Regulatory)
- **Verified Code Anchor:** Branch `master-audit`, commit `91f097c` (`source_tree_sha256` verified by `tests/test_provenance.py`; `314/314` passing tests)
- **Status:** **`PROVISIONAL`** (awaiting 4 institutional confirmations listed below)

---

## 1. Provisional Fields Checklist (`PROVISIONAL` → `FINAL`)

Four institutional metadata items were intentionally kept provisional rather than fabricated. Confirm these four items with the team and **Dr. Deepak Kumar Gupta**, update [presentation_config.json](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/presentation_config.json) (or pass CLI overrides below), and re-run `build_nsut_deck.py`:

| # | Institutional Field | Current Provisional Value in Deck | Slides Affected | Action to Finalize |
|---|---|---|---|---|
| **1** | **Review Title & Course Code** | `Mid Term Review` / `EEEEC22 B. Tech Project - I` *(preserved verbatim from NSUT template)* | Slides 1, 25 (footer) | Confirm exact final review title (e.g., `End Term Review` / `Final Viva`) and course code (e.g., B.Tech Project - II code). |
| **2** | **4 Official NSUT Roll Numbers** | `[ROLL NO. — CONFIRM]` for `ADITYA JHA`, `AKSHAT JAIN`, `ARSHDEEP SINGH`, `RAJ BATHLA` | Slides 1, 25 (Table 4) | Enter all 4 verified NSUT roll numbers in alphabetical team order. |
| **3** | **Presentation Duration** | **15 min talk + 5 min Q&A** *(20 min total)* | Pacing table & speaker notes | Confirm allocated panel slot; adjust pacing table below if given 10, 12, or 20 min talk time. |
| **4** | **Target IEEE Publication Venue** | `"Publication plan: Target IEEE venue to be confirmed by team and supervisor (Dr. Deepak Kumar Gupta)."` | Slide 19 (Card 4) | Replace only after team & supervisor confirm target journal/conference. |

> **PDF Export Transparency Note:** Direct Microsoft PowerPoint AppleScript export (`osascript`) hit macOS App Sandbox / Grant Access timeout error `-1712`. Consequently, [BTP_Final_Presentation_NSUT.pdf](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/BTP_Final_Presentation_NSUT.pdf) was rendered directly from the actual `.pptx` OOXML geometry via [export_pptx_pdf.py](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/export_pptx_pdf.py) using Microsoft PowerPoint's own bundled `Calibri` and `Calibri Light` TrueType fonts (`/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/`). Every page (1–25) was rasterized and visually inspected with zero clipping, overlap, or stray tokens. After updating the 4 provisional fields, you may either re-run `export_pptx_pdf.py` or open `BTP_Final_Presentation_NSUT.pptx` in Microsoft PowerPoint and click **File → Save As → PDF**.

---

## 2. 4-Speaker Allocation & Pacing Plan (Assumed `15:00` Talk + `5:00` Q&A)

Speaker ownership mirrors [CONTRIBUTIONS.md](file:///Users/akshat/Desktop/btp-early-pmu-fsa/CONTRIBUTIONS.md) so each member presents and defends the exact subsystems they engineered:

| Speaker | Subsystem Ownership (`CONTRIBUTIONS.md`) | Assigned Slides | Total Talk Time |
|---|---|---|---:|
| **Speaker 1 — Aditya Jha** | Power-System Modelling, Dynamic Simulation & Reserve Sweeps | Slides **1, 2, 3, 4, 10, 15** | **4:15** |
| **Speaker 2 — Arshdeep Singh** | PMU Emulation, Causal Features & Deliverable Synthesis | Slides **5, 9, 11, 20, 21–24** | **2:50** |
| **Speaker 3 — Akshat Jain** | Pipeline Architecture, Calibration, Conformal UQ & Future Work | Slides **6, 7, 8, 12, 16, 19** | **4:20** |
| **Speaker 4 — Raj Bathla** | Grouped CV, Operational Stress Tests, Statistics & Frame Latency | Slides **13, 14, 17, 18** | **3:25** |
| **All 4 Members** | Closing & Interactive Panel Defense | Slide **25** + Q&A | **0:10 + 5:00 Q&A** |

*(Exact active delivery sum across Slides 1–25 = `15:00` [900 s] + `5:00` Q&A = `20:00` total; adjust smoothly using the three timing checkpoints below.)*

### Pacing Checkpoints
- **Checkpoint 1 (`04:00`):** Finish **Slide 6** (Literature Survey complete). If behind by `> 30 s`, condense Slides 4–6 to headline takeaway rows rather than reading every paper aloud.
- **Checkpoint 2 (`09:30`):** Finish **Slide 13** (Methodology & Validation complete). Never rush Slides 14–16 — those carry the primary scientific discoveries.
- **Checkpoint 3 (`13:30`):** Finish **Slide 18** (All 5 Results slides complete), leaving `1:30` for Future Work (19), Estimated Outputs (20), brief References overview (21–24), and Thank You (25).

---

## 3. Slide-by-Slide Delivery Script, Timing & Evidence Map

Every slide in [BTP_Final_Presentation_NSUT.pptx](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/presentation/BTP_Final_Presentation_NSUT.pptx) already embeds full native PowerPoint Presenter View speaker notes (`[WHAT TO SAY]`, `[WHY IT MATTERS]`, `[QUALIFICATIONS]`, `[LIKELY Q&A]`, `[TRANSITION]`, `[EVIDENCE]`). Use this quick reference sheet during rehearsal:

| Slide | Section / Title | Speaker | Target | Elapsed | Core Message & Must-Mention Qualification | Primary Evidence |
|---:|---|---|---:|---:|---|---|
| **1** | Title Slide | Aditya | 0:30 | 0:30 | Introduce team, supervisor Dr. Deepak Kumar Gupta, and strictly causal pre-nadir PMU framing. | `CONTRIBUTIONS.md` |
| **2** | Contents | Aditya | 0:20 | 0:50 | Quick 10-section roadmap; highlight completed Problem/Method/Results sections. | `build_nsut_deck.py` |
| **3** | Introduction | Aditya | 0:50 | 1:40 | RES inertia drop (`324.7 → 163.6 s`), gazetted CERC IEGC 2023 `49.50 Hz` floor (Annexure-2 Cl. 6(b), `0.10 Hz` above `49.40 Hz` Reg. 29(12) Table 2 Stage-1 UFLS), why `50 fps` PMUs beat `2–4 s` SCADA. | `fig02`, `references_verified.json [cerc_iegc_2023]` |
| **4** | Lit Survey (1/3): Analytical SFR | Aditya | 0:40 | 2:20 | Anderson & Mirheydar (reheat SFR vs. our `F_H=0` baseline), Milano frequency divider (`3.17 mHz` gap), L. Liu iterative solver, Zhang limiters, Lekshmi two-stage hybrid. | `stage_b5_literature_matrix.md` |
| **5** | Lit Survey (2/3): ML/DL Early FSA | Arshdeep | 0:40 | 3:00 | CNN/ML WAMS screening; highlight X. Liu et al. WECC 240-bus GBDT/XGBoost finding as contrast motivating our reserve-regime analysis; 2025–2026 HIL, partial observability & SHAP works. | `stage_b5_literature_matrix.md` |
| **6** | Lit Survey (3/3): Calibration & UQ | Akshat | 0:40 | 3:40 | Credit `DSA-SafetyBench` for validation-calibrated thresholds; anchor Platt/PAVA/Brier, Lei split conformal & CQR, Clopper–Pearson, Holm, CERC & C37.118 standards. | `references_verified.json` |
| **7** | Gaps Identified | Akshat | 0:40 | 4:20 | State 5 literature gaps cleanly separated from our own declared modeling boundaries (non-reheat `Tg=4.20 s`, Approach B, gen-loss only, MVA-as-MW cap, desktop timing). | `IEEE_BTP_Research_Paper.md §I, §VIII-A` |
| **8** | Aims/Objectives of the Project | Akshat | 0:40 | 5:00 | Present research question and 4 measurable objectives (`O1–O4`) mapped 1:1 to repository artifacts. | `objective1_fixes_and_claim_evidence_map.md` |
| **9** | Problem Statement (1/2) | Arshdeep | 0:45 | 5:45 | 750-scenario combinatorial space (`329` Secure / `421` Insecure), strict pre-nadir causality firewall (`750/750` = `100%` causal at `1.0 s`, `1.29 s` mean / `0.94 s` min lead time). | `fig03`, `summary.json (dataset)` |
| **10** | Governing Equations (2/2) | Aditya | 0:55 | 6:40 | NR AC PF + 6-iter `t0+` constant-P conductance (`|V|^2 >= 0.65`) Kron reduction; 3-state swing + post-lag non-windup governor (`P_max = min(1.2|Pm0|, S_rated)`, `0.0 MW` excess); Approach B `(<0.3%` `ω_n, ζ` invariance); `3.17 mHz` PMU–COI floor. | `dynamic_engine.py`, `coi_vs_pmu_gap.csv` |
| **11** | Methodology (1/3): Pipeline & Features | Arshdeep | 0:45 | 7:25 | IEEE 39-bus 3-area network (`H39=42 s`), ID `270` / OOD `480` split, `15/15` validator checks + `314` tests, 14 causal features & 5-pt OLS ROCOF (`95.00%` / `20×` variance cut; 26-pt: `99.97%`). | `fig01`, `dataset_quality_report.md` |
| **12** | Methodology (2/3): Models & UQ | Akshat | 0:45 | 8:10 | Proposed 3-stage `Calibrated Ridge (Platt / 6-knot PAVA)` + `LW-Split Conformal` (`N_cal=70`, `95.77%` guarantee, 5-NN distance scaling) vs. 10 regressors, 9 classifiers, 5 conformal baselines. | `calibrated_gb.py`, `conformal.py` |
| **13** | Methodology (3/3): Validation Protocol | Raj | 0:40 | 8:50 | Why Nested Grouped CV (`LOGO`/`LOLO`/`LORO`) is primary (`42/52` = `80.8%` ID neighbor overlap), OOF-locked `τ=0.66` (Clopper–Pearson `≤2.62%` FNR), Holm–Bonferroni tests, unconfounded stress audits. | `grouped_cv.py`, `threshold_validation.py` |
| **14** | Results (1/5): Grouped CV & ID/OOD | Raj | 1:00 | 9:50 | **Headline result:** Ridge #1 on every CV axis (`4.3/4.4/3.3 mHz`, `R² ≥ 0.9993`) & OOD (`5.6` vs. GBDT `17.2 mHz`, `p_Holm = 0.0018`); target-scaled MLP beats trees (`6.8/11.9/3.3 mHz`) yet trails Ridge on worst fold (`15.7 mHz @ gen_38`) & OS determinism. | `fig16`, `fig06`, `grouped_cv_summary.csv` |
| **15** | Results (2/5): Reserve Crossover | Aditya | 1:00 | 10:50 | **Physical explanation:** At `10%` starved reserve (`564` sat., `95` non-arrest, `45.31 Hz`), trees overtake Ridge (`RF 36.4 / HGB 37.9 / GBDT 43.2` vs. Ridge `108.6 mHz`, `2.51×` reversal). Explicitly state MVA vs. `√(S²−Q₀²)` capability caveat (`351` sat., `17` non-arrest at `1.10×`, `6` flips). | `fig15`, `reserve_adequacy_models.csv`, `rating_basis_sensitivity.csv` |
| **16** | Results (3/5): Calibration & Conformal | Akshat | 0:55 | 11:45 | OOF-locked `τ=0.66` gives `0/31` ID & `1/277` OOD missed (`2` FA); recommend smooth Platt over 0/1-saturated Isotonic; LW-Split Ridge `0.0208 Hz` ID (`96.2%`, `100%` near `49.50`) / `0.0246 Hz` OOD (`+18.3%`, `91.5%`, `94.9%` near `49.50`) — `3.2×` sharper than LW-GBDT & `16.5×` sharper than CQR. | `fig08`, `fig10`, `uncertainty_coverage.csv` |
| **17** | Results (4/5): Stress & Sensitivity | Raj | 1:00 | 12:45 | Matched-noise Ridge cuts `20 mHz` error `57×` ID / `52×` OOD (`3.5/4.6 mHz` ID vs. `61.3/262.0 mHz` clean-mismatch); Delay-Augmented Ridge fixes `200 ms` delay (`272.4 → 4.2 mHz` ID / `5.2 mHz` OOD); `1.0 s` Pareto optimum; sparse `13/39` PMU & `25 fps` (`train`-only GBDT explicitly noted). | `fig11`, `fig17`, `fig09`, `measurement_noise_matched.csv`, `detection_delay_sweep.csv` |
| **18** | Results (5/5): Latency & Scorecard | Raj | 0:45 | 13:30 | Pure `Calibrated Ridge (Platt)` `2.04 ms` (`10.2%` of `20 ms` frame), `+LW-Conformal` `4.24 ms` (`21.2%`), `GBDT+Cal.GBDT` `3.50 ms` (`17.5%`) on `Intel Core i7-9750H` — explicitly qualified as desktop user-space timing, not RTOS certification. All `O1–O4` PASS. | `fig13`, `latency_model_comparison.csv` |
| **19** | Future work to be done | Akshat | 0:40 | 14:10 | `TGOV1`/`IEEEG1` reheat dynamics, randomized Monte Carlo + explicit GFL/GFM IBRs with AC redispatch, `√(S²−Q₀²)` reserve co-design + live triggers/HIL, provisional publication note. | `IEEE_BTP_Research_Paper.md §VIII-B` |
| **20** | Estimated Outputs | Arshdeep | 0:30 | 14:40 | Side-by-side honesty: Delivered verified outputs (knowledge, `pmu_fsa` code, `314` tests, prototype) vs. prospective untested outcomes (EMS screen, FFR/UFLS arming, field impact). | `summary.json (artifacts)` |
| **21–24** | References (`[1]`–`[34]`) | Arshdeep | 0:10 | 14:50 | Glance smoothly across the 4 slides noting 34 CrossRef/primary-PDF verified IEEE references strictly ordered by first slide citation. | `references_verified.json` |
| **25** | Thank You. | All | 0:10 | 15:00 | Acknowledge Dr. Deepak Kumar Gupta and invite panel Q&A (`+5:00`). | `CONTRIBUTIONS.md` |

---

## 4. Examiner / Viva Panel Q&A Preparation Bank

1. **Q: Why does a simple linear model (Ridge) beat GBDT, Random Forest, and HistGBDT — didn't you expect nonlinear ML to win?**
   - **A:** Under `20%` nameplate-capped spinning reserve, `0/750` scenarios fail to arrest and our Approach B uniform RES scaling keeps aggregate $(\omega_n, \zeta)$ invariant within `< 0.3%` in the linear regime. Thus $f_{\text{nadir}}$ is nearly an affine functional of early cumulative frequency deficit and ROCOF, so tree leaf quantization hurts extrapolation (`17.2–24.5 mHz` OOD vs. Ridge `5.6 mHz`, `p_Holm = 0.0018`). Tightening reserve to `10%` triggers `564/750` saturated and `95` non-arresting cases, shattering linear superposition and causing trees (`RF 36.4`, `HGB 37.9`, `GBDT 43.2 mHz`) to beat Ridge (`108.6 mHz`) by `2.51×` on ID test.

2. **Q: How did your MLP perform after proper target scaling, and why do you still recommend Ridge?**
   - **A:** Wrapping `MLPRegressor` in `TransformedTargetRegressor` with nested inner-group tuning makes MLP generalize strongly (`6.8/11.9/3.3 mHz` LOGO/LOLO/LORO, `7.0 mHz` OOD), clearly beating all tree ensembles (`11.6–30.2 mHz`). However, Ridge still beats MLP on LOGO (`4.3` vs `6.8 mHz`), LOLO (`4.4` vs `11.9 mHz`), worst LOGO fold (`14.4` vs `15.7 mHz` on `gen_38`), and OOD (`5.6` vs `7.0 mHz`, `p_Holm = 0.0018`), while being strictly convex and 100% OS-deterministic (non-convex L-BFGS in MLP shows mild cross-OS BLAS sensitivity).

3. **Q: Is `49.50 Hz` genuinely mandated by CERC IEGC 2023, or is it an arbitrary cutoff?**
   - **A:** It is verbatim in the final gazetted CERC (IEGC) Regulations, 2023 (`Notification L-1/265/2022/CERC`, Gazette No. 488, `180-Regulations.pdf` pp. 70–77 & 176–177): Reg. 30(1)–(2) sets the normal band `49.900–50.050 Hz`; Reg. 29(12) Table 2 sets Stage-1 UFLS at `49.40 Hz` (with Note 2 disconnecting PSP pumping/ESS charging prior to Stage-1); and Reg. 30(10)(f) incorporates Annexure-2, whose Clause 6(b) explicitly requires reference-contingency nadir `>= 49.5 Hz` (`0.10 Hz` above Stage-1 UFLS). Confirmed unchanged in the 2024 First Amendment.

4. **Q: What happens if you enforce reactive power capability `sqrt(S^2 - Q0^2)` instead of treating nameplate MVA as MW?**
   - **A:** We explicitly audited that in `rating_basis_sensitivity.csv`: enforcing `P_cap = sqrt(S^2 - Q0^2)` keeps all pre-fault dispatches feasible, but increases saturated contingencies at `20%` margin from `272` to `351`, causes `17` non-arresting trajectories exclusively at `1.10x` heavy load (`0` at `<= 1.00x`), deepens worst nadir from `48.20` to `45.90 Hz`, and flips `6` security labels (`2` in ID). We disclose this openly on Slides 15 and 19.

5. **Q: Why recommend Platt scaling when Isotonic regression scored `0.0000` Brier on ID test?**
   - **A:** `0.0000` ID Brier on `N=52` means the 6-knot PAVA step function output exact `0.0` and `1.0` probabilities on perfectly separated test points — not perfect calibration. Reporting `P(Secure) = 1.0000` is indefensible for a safety decision; Platt sigmoid scaling (`A=74.57`, midpoint `49.4963 Hz`) stays smooth, never saturates to 0 or 1, and achieves `0/31` ID and `1/277` OOD missed emergencies at OOF-locked `tau = 0.66`.

6. **Q: Why did GBDT CQR produce `0.3441 Hz` wide intervals compared to `0.0208 Hz` for LW-Split Ridge?**
   - **A:** Not because CQR is flawed in general — our CQR baseline fits `HistGradientBoostingRegressor(loss="quantile")` on only `N_train = 148` proper training points, producing noisy tail quantile estimates. Meanwhile, Locally-Weighted Split Conformal Ridge leverages a `3.0 mHz` accurate linear base model plus a 1-parameter 5-NN distance scale (`sigma_hat = 1 + gamma * d5 / median_train(d5)`), achieving `16.5×` tighter ID intervals (`96.2%` cov., `100%` near `49.50 Hz`) that automatically expand `+18.3%` OOD (`+61.9%` on OOD-RES).

7. **Q: Clean-trained Ridge blew up to `262.0 mHz` under `20 mHz` PMU noise and `272.4 mHz` at `200 ms` detection delay — isn't Ridge too fragile for real grids?**
   - **A:** Both failures are **train/serve distribution mismatches**, not intrinsic limits of Ridge or the 14 features. Because clean features have rank 13/14 (mild collinearity), clean-trained `alpha = 1e-4` Ridge amplifies mismatched noise and shifted window offsets. Training with matched noise reduces `20 mHz` error `57×` ID / `52×` OOD to `4.6 / 5.0 mHz` (`3.5 / 5.2 mHz` at `5 mHz` C37.118 stress, beating GBDT everywhere). Similarly, training Ridge on `0–200 ms` delay-augmented train windows cuts `200 ms` error from `272.4` down to `4.2 mHz` ID / `5.2 mHz` OOD at a tiny `+2.5 mHz` zero-delay trade-off.

8. **Q: How do you ensure zero data leakage between internal generator states and PMU features?**
   - **A:** Internal rotor angles, speeds, mechanical powers, and COI frequency are stored exclusively in `data/raw_sim/*.npz`. Observable `data/raw/*.npz` contains strictly PMU arrays (`f_bus`, `|V|`, `theta`, `f_sys_pmu`). `FeatureExtractor` is programmatically blocked from reading `raw_sim/` or metadata labels, verified by automated `pytest` tests and Validator Check 4 (`4_nan_inf_and_channel_separation`; `15/15` checks PASS, SHA-256 manifest).

9. **Q: Why is there a `3.17 mHz` gap between PMU system frequency and true COI frequency?**
   - **A:** True COI weights generator rotor speeds by post-fault inertia `H_post,i`, which is unobservable from bus PMUs alone. Our bus-count area weighting `(9, 15, 15)/39` reflects network electrical distances via Milano & Ortega's frequency divider rather than inertia weights, creating a `3.17 mHz` mean window RMSE (`4.78 mHz` under high-RES OOD) that explains clean Ridge's `~3–5 mHz` irreducible floor.

10. **Q: Were the sparse `13/39` PMU and `25 fps` ablations run on Calibrated Ridge?**
    - **A:** No — we state explicitly on Slide 17 and in the paper that sparse `13/39`-bus PMU (`10.2/22.1 mHz`) and `25 fps` (`8.0/19.8 mHz`, `+0.2 mHz` delta) were evaluated on `train`-only GBDT ablations, not Ridge.

11. **Q: Does `2.04–4.24 ms` latency mean this code is ready for substation protection relays?**
    - **A:** Definitely not — we explicitly qualify these measurements as uncontended user-space desktop Python benchmarks (`Intel Core i7-9750H`, 100 reps) demonstrating algorithmic feasibility within a `20 ms` 50-fps frame (`10.2%–21.2%`). Real deployment requires compiled C/C++ implementation, live PDC ingestion, and RTOS / Typhoon HIL certification as an advisory EMS screen before any closed-loop protection use.

12. **Q: What are the top two engineering upgrades needed for a full IEEE journal submission?**
    - **A:** (1) Replacing single-lag non-reheat governors (`T_g = 4.20 s`) with `TGOV1`/`IEEEG1` multi-stage reheat turbines, deadbands, and AVR/PSS; and (2) replacing deterministic Approach B scaling with Monte Carlo heterogeneous fleets and explicit grid-forming/grid-following IBRs with full AC power-flow redispatch.

---

## 5. Exact Reproduction Commands

All slide metrics and IEEE references regenerate deterministically from `results/summary.json` and `docs/references_verified.json` using an isolated helper venv (`/tmp/pptx_venv`, keeping the project's scientific `.venv` and `requirements.lock` 100% untouched):

```bash
# 1. Create isolated presentation build venv (once)
python3 -m venv /tmp/pptx_venv
/tmp/pptx_venv/bin/pip install python-pptx pillow

# 2. Rebuild 25-slide NSUT PPTX from presentation_config.json + results/summary.json
/tmp/pptx_venv/bin/python docs/presentation/build_nsut_deck.py

# 3. Optional: finalize provisional institutional fields directly via CLI overrides
/tmp/pptx_venv/bin/python docs/presentation/build_nsut_deck.py \
  --review-title "End Term Review" \
  --course-label "EEEECXX B. Tech Project - II" \
  --roll-numbers 2022UEE0001 2022UEE0002 2022UEE0003 2022UEE0004 \
  --pub-plan "Publication plan: Target IEEE Transactions on Power Systems (confirmed)."

# 4. Export PDF directly from PPTX OOXML using Microsoft PowerPoint bundled Calibri fonts
/tmp/pptx_venv/bin/python docs/presentation/export_pptx_pdf.py \
  docs/presentation/BTP_Final_Presentation_NSUT.pptx \
  docs/presentation/BTP_Final_Presentation_NSUT.pdf
```
