| Regime | N | MAE (Hz) | RMSE (Hz) | Bias (Hz) | P95 AE (Hz) | R2 | F1 | PR-AUC | Brier | ECE | FNR_insecure | Missed_Insecure | Interval_Hz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ID Held-Out Test | 52 | 0.0081 | 0.0122 | 0.0014 | 0.0178 | 0.9976 | 0.9767 | 0.9955 | 0.0170 | 0.0282 | 0.0323 | 1 | 0.0568 |
| OOD-RES (40-50%) | 180 | 0.0279 | 0.0754 | 0.0196 | 0.1307 | 0.9558 | 1.0000 | 1.0000 | 0.0057 | 0.0219 | 0.0000 | 0 | 0.0919 |
| OOD-Load (0.80, 1.20) | 180 | 0.0078 | 0.0105 | 0.0004 | 0.0205 | 0.9981 | 0.9792 | 0.9997 | 0.0110 | 0.0301 | 0.0353 | 3 | 0.0617 |
| OOD-Combined (RES + Load) | 120 | 0.0226 | 0.0630 | 0.0124 | 0.0663 | 0.9664 | 0.9851 | 1.0000 | 0.0082 | 0.0246 | 0.0115 | 1 | 0.0968 |
| OOD-All | 480 | 0.0190 | 0.0563 | 0.0106 | 0.0604 | 0.9726 | 0.9860 | 0.9999 | 0.0083 | 0.0239 | 0.0132 | 4 | 0.0818 |

| Metric | ID Held-Out Test (10-30%) | OOD Test (40-50% / Load Shift) | Generalization Gap |
| --- | --- | --- | --- |
| MAE | 0.0081 | 0.0190 | 0.0109 |
| RMSE | 0.0122 | 0.0563 | 0.0441 |
| BIAS | 0.0014 | 0.0106 | 0.0092 |
| P95_AE | 0.0178 | 0.0604 | 0.0426 |
| R2 | 0.9976 | 0.9726 | -0.0250 |
| F1 | 0.9767 | 0.9860 | -0.0093 |
| PR_AUC | 0.9955 | 0.9999 | 0.0044 |
| ECE | 0.0282 | 0.0239 | -0.0043 |
| BRIER_SCORE | 0.0170 | 0.0083 | -0.0087 |
| FNR_INSECURE | 0.0323 | 0.0132 | -0.0191 |

- **Partition Protocol**: `metadata_partitions` (train=148, val=70, held-out test=52)
- **ID Scenarios**: 270 (evaluated strictly on 52 held-out test)
- **OOD Scenarios**: 480 (RES=180, Load=180, Combined=120)
- **Distribution Shift Detected**: True
- **Generalization Gap (Delta MAE)**: 0.0109 Hz