| Stage | Median (ms) | Mean (ms) | Std (ms) | P95 (ms) | P99 (ms) | Pct of 20 ms Frame (Median %) | Pct of 20 ms Frame (P99 %) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Causal Window Slicing | 0.0535 | 0.0571 | 0.0153 | 0.0708 | 0.1483 | 0.2700 | 0.7400 |
| 2. 14-Feature Extraction | 0.3269 | 0.3447 | 0.0686 | 0.4222 | 0.6484 | 1.6300 | 3.2400 |
| 3. Nadir Regression Inference | 0.2838 | 0.2942 | 0.0517 | 0.3681 | 0.5111 | 1.4200 | 2.5600 |
| 4. Security Classification Inference | 0.2377 | 0.2496 | 0.0446 | 0.3281 | 0.4705 | 1.1900 | 2.3500 |
| 5. Probability Calibration & Decision | 0.0191 | 0.0205 | 0.0044 | 0.0307 | 0.0341 | 0.1000 | 0.1700 |
| 6. Total End-to-End Online Prediction | 0.9032 | 0.9647 | 0.1889 | 1.4684 | 1.7928 | 4.5200 | 8.9600 |
| Reference: 10s Time-Domain ODE Simulation | 52.3130 | 54.9208 | 11.5116 | 68.9599 | 69.6684 | 261.5600 | 348.3400 |

| Metric | Value | Budget |
| --- | --- | --- |
| End-to-End Median Online Latency | 0.903 ms (4.51% of 20 ms 50-fps frame) | < 10.0 ms (50% of 20 ms frame) |
| End-to-End P95 / P99 Tail Latency | 1.468 / 1.793 ms (7.34% / 8.96% of 20 ms frame) | < 10.0 ms (50% of 20 ms frame) |
| Nominal PMU Reporting Frame Budget (50 fps) | 20.0 ms | IEEE C37.118 50 fps |
| Repetitions / Warm-up Runs | 100 / 10 | >= 100 / 10 |
| Sub-Frame Latency Compliant (< 10 ms) | True | PASS |

- **Hardware / OS**: `` (12 cores), `Windows-10-10.0.26200-SP0`
- **Software Stack**: Python `3.9.25`, NumPy `2.0.2`, SciPy `1.13.1`, scikit-learn `1.6.1`