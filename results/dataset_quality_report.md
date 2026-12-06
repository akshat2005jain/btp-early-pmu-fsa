# IEEE 39-Bus PMU-FSA Dataset Quality & Causality Validation Report

- **Generated (UTC)**: `2026-12-06T16:14:13.928713+00:00`
- **Overall Validation Status**: **PASS**
- **Total Scenarios**: `750`
- **Nominal Frequency / Threshold**: `50.0 Hz` / `49.5 Hz`
- **Raw PMU Directory**: `data/raw`
- **Raw Simulation Directory**: `data/raw_sim`
- **Processed Feature Directory**: `data/processed`
- **Aggregate Dataset SHA-256**: `dad710b5233e19831871bbb6812b6629589fbd200ace867e221a2f72421f7a1c`

## 1. Scenario-Level Partition & Class Balance Summary

| Partition | Total Scenarios | Secure (`>= 49.50 Hz`) | Insecure (`< 49.50 Hz`) | Secure Fraction |
| :--- | ---: | ---: | ---: | ---: |
| `train` | 148 | 71 | 77 | 0.480 |
| `val` | 70 | 34 | 36 | 0.486 |
| `test` | 52 | 21 | 31 | 0.404 |
| `ood_test` | 480 | 203 | 277 | 0.423 |

### OOD Regime Breakdown

| Regime (`ood_type`) | Total Scenarios | Secure (`1`) | Insecure (`0`) |
| :--- | ---: | ---: | ---: |
| `id` | 270 | 126 | 144 |
| `ood_res` | 180 | 49 | 131 |
| `ood_load` | 180 | 109 | 71 |
| `ood_combined` | 120 | 45 | 75 |

## 2. Phase 5 Quality & Integrity Checklist (15 Automated Checks)

| Check | Status | Summary |
| :--- | :---: | :--- |
| `1_duplicate_scenario_ids` | **PASS** | 0 violations |
| `2_missing_scenarios` | **PASS** | 0 violations |
| `3_duplicate_feature_rows` | **PASS** | 0 violations |
| `4_nan_inf_and_channel_separation` | **PASS** | 0 violations |
| `5_frequency_angle_rocof_units` | **PASS** | 0 violations |
| `6_uniform_sampling_intervals` | **PASS** | 0 violations |
| `7_expected_window_sample_counts` | **PASS** | 0 violations |
| `8_valid_coi_nadir_labels` | **PASS** | 0 violations |
| `9_security_label_consistency` | **PASS** | 0 violations |
| `10_renewable_penetration_consistency` | **PASS** | 0 violations |
| `11_zero_partition_overlap_and_window_consistency` | **PASS** | 0 violations |
| `12_canonical_14_feature_ordering` | **PASS** | 0 violations |
| `13_physical_target_bounds` | **PASS** | 0 violations |
| `14_pre_nadir_causality_audit` | **PASS** | PASS with 1 documented exclusion at T_obs=2.0s |
| `15_turbine_limits_and_nadir_arrest` | **PASS** | 0 violations across 750 raw_sim: max(Pm - S_rated) = 0.00 MW vs. nameplate; max pre-clip governor overshoot = 7.94e-03 pu (tol 1e-02); all arrest < horizon |

## 3. Pre-Nadir Causality & Lead-Time Audit (`t_0 + T_obs < t_nadir`)

| Window `T_obs` (s) | Total | Strictly Causal | Violating | Causal Rate | Mean Lead (s) | Median Lead (s) | Min Lead (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 750 | 750 | 0 | 100.00% | 1.790 | 1.786 | 1.440 |
| 1.0 | 750 | 750 | 0 | 100.00% | 1.290 | 1.286 | 0.940 |
| 1.5 | 750 | 750 | 0 | 100.00% | 0.790 | 0.786 | 0.440 |
| 2.0 | 750 | 749 | 1 | 99.87% | 0.290 | 0.286 | -0.060 |

### Scenarios Violating Pre-Nadir Causality
- **`T_obs = 2.0s`** (1 non-causal): `scen_gen39_loss1000_ren40_ld110_000`

## 4. COI Frequency Nadir Distribution

- **Nadir Range (Hz)**: `[48.1983, 49.9201]` (Mean: `49.3956 Hz`, Median: `49.4442 Hz`)
- **Time-to-Nadir Range (s)**: `[2.94, 4.0666]` (Median: `3.2864 s`)
- **Manifest File**: `data/manifest.json`

## 5. Scenario ID, Physics, Standards & Storage Provenance Notes

- **Scenario ID `loss{MW}` Convention (D22)**: The loss{MW} token in scenario_id denotes nominal 1.0x-load generator loss (GEN_CAPACITIES_MW[bus] * loss_fraction); actual load-scaled tripped active power is stored in active_loss_mw (e.g., scen_gen38_loss830_ren10_ld110_000 has nominal loss830 and actual load-scaled active_loss_mw = 913.0 MW at 1.10x load).
- **Generator & Governor Model (D13/D14)**: Classical 2nd-order synchronous machine (constant transient EMF `E'`) with 1st-order lag governor (`T_g = 4.20 s`, no reheat; 3 states per unit) and dispatch-relative spinning-reserve ceiling `P_max = (1 + reserve_margin) * P_m0`.
- **49.50 Hz Threshold Basis (D17)**: `49.50 Hz` = CERC IEGC 2023 Reg. 29(12) Stage-1 UFLS at `49.40 Hz` + `0.10 Hz` nadir margin (proposed in CERC's 2022 draft IEGC Explanatory Memorandum; the final code leaves the reference-contingency inertia requirement to NLDC under Reg. 30). Reg. 29(12) Note 2 mandates PSP/ESS charging disconnect before Stage-1 UFR.
- **Raw PMU Storage & Channel Isolation (D15)**: Top-level arrays in `data/raw/*.npz` contain strictly observable PMU waveform channels (zero rotor angle/speed/power arrays), while `metadata` intentionally retains scenario provenance and evaluation audit fields (`effective_H_pre`, `effective_H_post`, `effective_H_sum`, `active_loss_mw`, `nominal_loss_mw`, `ground_truth_nadir`, `ground_truth_t_nadir`) that `FeatureExtractor` never accesses when computing the 14 PMU features.
