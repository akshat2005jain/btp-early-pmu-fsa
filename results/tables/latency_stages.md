| Stage | Median (ms) | Mean (ms) | Std (ms) | P95 (ms) | P99 (ms) | Pct of 20 ms Frame (Median %) | Pct of 20 ms Frame (P99 %) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Causal Window Slicing | 0.1901 | 0.2187 | 0.0662 | 0.3694 | 0.3968 | 0.9500 | 1.9800 |
| 2. 14-Feature Extraction | 1.0583 | 1.1132 | 0.2084 | 1.4776 | 1.9323 | 5.2900 | 9.6600 |
| 3. Nadir Regression Inference | 1.1223 | 1.2173 | 0.2790 | 1.7611 | 2.1067 | 5.6100 | 10.5300 |
| 4. Security Classification Inference | 1.0072 | 1.0843 | 0.2363 | 1.4905 | 1.7418 | 5.0400 | 8.7100 |
| 5. Probability Calibration & Decision | 0.0392 | 0.0437 | 0.0128 | 0.0733 | 0.0865 | 0.2000 | 0.4300 |
| 6. Total End-to-End Online Prediction | 3.4998 | 3.6098 | 0.5095 | 4.5634 | 5.4132 | 17.5000 | 27.0700 |
| Reference: 10s Time-Domain ODE Simulation | 197.6156 | 207.7512 | 50.8135 | 279.2174 | 297.6815 | 988.0800 | 1488.4100 |