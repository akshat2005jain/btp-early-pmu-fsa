| Stage | Median (ms) | Mean (ms) | Std (ms) | P95 (ms) | P99 (ms) | Pct of 20 ms Frame (Median %) | Pct of 20 ms Frame (P99 %) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Causal Window Slicing | 0.1971 | 0.2225 | 0.1045 | 0.3786 | 0.4865 | 0.9900 | 2.4300 |
| 2. 14-Feature Extraction | 1.0370 | 1.1234 | 0.2476 | 1.7212 | 2.0791 | 5.1800 | 10.4000 |
| 3. Nadir Regression Inference | 1.1214 | 1.1754 | 0.2597 | 1.6124 | 1.8789 | 5.6100 | 9.3900 |
| 4. Security Classification Inference | 0.9848 | 1.0489 | 0.2060 | 1.5127 | 1.6018 | 4.9200 | 8.0100 |
| 5. Probability Calibration & Decision | 0.0400 | 0.0436 | 0.0128 | 0.0657 | 0.0761 | 0.2000 | 0.3800 |
| 6. Total End-to-End Online Prediction | 3.5198 | 3.6588 | 0.5874 | 4.5627 | 5.2118 | 17.6000 | 26.0600 |
| Reference: 10s Time-Domain ODE Simulation | 212.6210 | 209.7534 | 40.6153 | 254.0646 | 256.9621 | 1063.1000 | 1284.8100 |

| Metric | Value | Budget |
| --- | --- | --- |
| End-to-End Median Online Latency | 3.520 ms (17.60% of 20 ms 50-fps frame) | < 10.0 ms (50% of 20 ms frame) |
| End-to-End P95 / P99 Tail Latency | 4.563 / 5.212 ms (22.81% / 26.06% of 20 ms frame) | < 10.0 ms (50% of 20 ms frame) |
| Nominal PMU Reporting Frame Budget (50 fps) | 20.0 ms | IEEE C37.118 50 fps |
| Repetitions / Warm-up Runs | 100 / 10 | >= 100 / 10 |
| Sub-Frame Latency Compliant (< 10 ms) | True | PASS |

- **Hardware / OS**: `Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz` (12 cores), `macOS-26.6.1-x86_64-i386-64bit`
- **Software Stack**: Python `3.9.6`, NumPy `2.0.2`, SciPy `1.13.1`, scikit-learn `1.6.1`