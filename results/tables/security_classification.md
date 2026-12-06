| Model | Val Brier | Precision | Recall | F1 | PR-AUC | ROC-AUC | Brier | ECE | FNR_insecure | Missed_Insecure | FPR_secure | Effective_Calibration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.0078 | 0.9545 | 1.0000 | 0.9767 | 0.9930 | 0.9954 | 0.0219 | 0.0238 | 0.0323 | 1 | 0.0000 | none |
| Decision Tree | 0.0063 | 0.9545 | 1.0000 | 0.9767 | 0.9773 | 0.9839 | 0.0192 | 0.0192 | 0.0323 | 1 | 0.0000 | none |
| Random Forest | 0.0084 | 0.9545 | 1.0000 | 0.9767 | 1.0000 | 1.0000 | 0.0077 | 0.0228 | 0.0323 | 1 | 0.0000 | none |
| Uncalibrated GBDT | 0.0138 | 0.9545 | 1.0000 | 0.9767 | 0.9773 | 0.9839 | 0.0191 | 0.0196 | 0.0323 | 1 | 0.0000 | none |
| HistGradientBoosting (sklearn) | 0.0143 | 0.9545 | 1.0000 | 0.9767 | 0.9989 | 0.9992 | 0.0106 | 0.0063 | 0.0323 | 1 | 0.0000 | none |
| Proposed Calibrated GBDT (Platt) | 0.0058 | 0.9545 | 1.0000 | 0.9767 | 0.9955 | 0.9969 | 0.0156 | 0.0282 | 0.0323 | 1 | 0.0000 | platt |
| Proposed Calibrated GBDT (Isotonic) | 0.0036 | 0.9545 | 1.0000 | 0.9767 | 0.9955 | 0.9969 | 0.0145 | 0.0161 | 0.0323 | 1 | 0.0000 | isotonic |
| Calibrated Ridge (Platt) | 0.0048 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0069 | 0.0291 | 0.0000 | 0 | 0.0000 | platt |
| Calibrated Ridge (Isotonic) | 0.0047 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0.0000 | isotonic |