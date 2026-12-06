| Model | Calibration_Method | Calibration_Protocol | N_Cal | Val_Brier | Val_ECE | Test_Brier | Test_ECE | Test_F1 | Test_FNR_Insecure | Fallback_Used |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Uncalibrated GBDT | uncalibrated | direct_gbdt_deviance | 0 | 0.0138 | 0.0140 | 0.0191 | 0.0196 | 0.9767 | 0.0323 | False |
| Proposed Calibrated GBDT (Platt) | platt | crossfit_cv5_refit_train_val | 218 | 0.0058 | 0.0132 | 0.0156 | 0.0282 | 0.9767 | 0.0323 | False |
| Proposed Calibrated GBDT (Isotonic) | isotonic | crossfit_cv5_refit_train_val | 218 | 0.0036 | 0.0071 | 0.0145 | 0.0161 | 0.9767 | 0.0323 | False |
| Calibrated Ridge (Platt) | platt | crossfit_cv5_refit_train_val | 218 | 0.0048 | 0.0121 | 0.0069 | 0.0291 | 1.0000 | 0.0000 | False |
| Calibrated Ridge (Isotonic) | isotonic | crossfit_cv5_refit_train_val | 218 | 0.0047 | 0.0082 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | False |