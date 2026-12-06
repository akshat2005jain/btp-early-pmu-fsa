| Stage | Median (ms) | Mean (ms) | Std (ms) | P95 (ms) | P99 (ms) | Pct of 20 ms Frame (Median %) | Pct of 20 ms Frame (P99 %) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Causal Window Slicing | 0.1961 | 0.2212 | 0.0866 | 0.4176 | 0.5146 | 0.9800 | 2.5700 |
| 2. 14-Feature Extraction | 0.9248 | 0.9870 | 0.1942 | 1.3502 | 1.5607 | 4.6200 | 7.8000 |
| 3. Nadir Regression Inference | 1.0507 | 1.1841 | 0.3345 | 1.7348 | 2.3981 | 5.2500 | 11.9900 |
| 4. Security Classification Inference | 0.9456 | 1.0506 | 0.3673 | 1.9479 | 2.2046 | 4.7300 | 11.0200 |
| 5. Probability Calibration & Decision | 0.0388 | 0.0435 | 0.0147 | 0.0708 | 0.0885 | 0.1900 | 0.4400 |
| 6. Total End-to-End Online Prediction | 3.2861 | 3.3643 | 0.5601 | 4.2888 | 4.7131 | 16.4300 | 23.5700 |
| Reference: 10s Time-Domain ODE Simulation | 159.3776 | 165.3774 | 29.9955 | 206.9282 | 213.0117 | 796.8900 | 1065.0600 |