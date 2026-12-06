| Regime | N | MAE (Hz) | RMSE (Hz) | Bias (Hz) | P95 AE (Hz) | R2 | F1 | PR-AUC | Brier | ECE | FNR_insecure | Missed_Insecure | Interval_Hz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ID Held-Out Test | 52 | 0.0079 | 0.0119 | 0.0007 | 0.0205 | 0.9978 | 0.9767 | 0.9955 | 0.0145 | 0.0161 | 0.0323 | 1 | 0.0670 |
| OOD-RES (40-50%) | 180 | 0.0268 | 0.0738 | 0.0181 | 0.1121 | 0.9579 | 1.0000 | 1.0000 | 0.0054 | 0.0145 | 0.0000 | 0 | 0.1085 |
| OOD-Load (0.70, 0.80) | 180 | 0.0061 | 0.0091 | 0.0036 | 0.0167 | 0.9985 | 0.9646 | 0.9997 | 0.0155 | 0.0285 | 0.1127 | 8 | 0.0509 |
| OOD-Combined (RES + Load) | 120 | 0.0194 | 0.0654 | 0.0176 | 0.0665 | 0.9626 | 0.9783 | 1.0000 | 0.0046 | 0.0112 | 0.0267 | 2 | 0.0781 |
| OOD-All | 480 | 0.0172 | 0.0561 | 0.0125 | 0.0637 | 0.9737 | 0.9760 | 0.9997 | 0.0090 | 0.0128 | 0.0361 | 10 | 0.0793 |

| Metric | ID Held-Out Test (10-30%) | OOD Test (40-50% / Load Shift) | Generalization Gap |
| --- | --- | --- | --- |
| MAE | 0.0079 | 0.0172 | 0.0093 |
| RMSE | 0.0119 | 0.0561 | 0.0442 |
| BIAS | 0.0007 | 0.0125 | 0.0118 |
| P95_AE | 0.0205 | 0.0637 | 0.0432 |
| R2 | 0.9978 | 0.9737 | -0.0241 |
| F1 | 0.9767 | 0.9760 | 0.0007 |
| PR_AUC | 0.9955 | 0.9997 | 0.0042 |
| ECE | 0.0161 | 0.0128 | -0.0033 |
| BRIER_SCORE | 0.0145 | 0.0090 | -0.0055 |
| FNR_INSECURE | 0.0323 | 0.0361 | 0.0038 |

- **Partition Protocol**: `metadata_partitions` (train=148, val=70, held-out test=52)
- **ID Scenarios**: 270 (evaluated strictly on 52 held-out test)
- **OOD Scenarios**: 480 (RES=180, Load=180, Combined=120)
- **Distribution Shift Detected**: True
- **Generalization Gap (Delta MAE)**: 0.0093 Hz