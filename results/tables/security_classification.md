| Model | Val Brier | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier | ECE | FNR_insecure | Missed_Insecure | FPR_secure | Effective_Calibration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.0078 | 0.9545 | 1.0000 | 0.9767 | 0.9930 | 0.9954 | 0.0219 | 0.0238 | 0.0323 | 1 | 0.0000 | none |
| Decision Tree | 0.0063 | 0.9545 | 1.0000 | 0.9767 | 0.9773 | 0.9839 | 0.0192 | 0.0192 | 0.0323 | 1 | 0.0000 | none |
| Random Forest | 0.0084 | 0.9545 | 1.0000 | 0.9767 | 1.0000 | 1.0000 | 0.0077 | 0.0228 | 0.0323 | 1 | 0.0000 | none |
| Uncalibrated GBDT | 0.0138 | 0.9545 | 1.0000 | 0.9767 | 0.9773 | 0.9839 | 0.0191 | 0.0196 | 0.0323 | 1 | 0.0000 | none |
| HistGradientBoosting (sklearn) | 0.0143 | 0.9545 | 1.0000 | 0.9767 | 0.9989 | 0.9992 | 0.0106 | 0.0063 | 0.0323 | 1 | 0.0000 | none |
| Proposed Calibrated GBDT (Platt) | 0.0065 | 0.9545 | 1.0000 | 0.9767 | 0.9955 | 0.9969 | 0.0170 | 0.0282 | 0.0323 | 1 | 0.0000 | platt |
| Proposed Calibrated GBDT (Isotonic) | 0.0143 | 0.9545 | 1.0000 | 0.9767 | 0.9728 | 0.9823 | 0.0209 | 0.0271 | 0.0323 | 1 | 0.0000 | isotonic |
| Calibrated Ridge (Platt) | 0.0049 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0070 | 0.0290 | 0.0000 | 0 | 0.0000 | platt |
| Calibrated Ridge (Isotonic) | 0.0049 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0.0000 | isotonic |