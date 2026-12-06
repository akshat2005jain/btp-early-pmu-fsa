| scheme | task | model | model_key | fold_id | n_train | n_test | nested_ridge_alpha | mae_hz | rmse_hz | r2 | brier | ece | f1 | missed_insecure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LOGO | regression | Physics SFR | physics_sfr | gen_30 | 243 | 27 | - | 0.0578 | 0.0612 | 0.6018 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_30 | 243 | 27 | 0.0001 | 0.0063 | 0.0072 | 0.9945 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_30 | 243 | 27 | - | 0.0069 | 0.0082 | 0.9928 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_30 | 243 | 27 | - | 0.0429 | 0.0592 | 0.6276 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_30 | 243 | 27 | - | 0.0480 | 0.0645 | 0.5579 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_30 | 243 | 27 | - | 0.0458 | 0.0628 | 0.5809 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_30 | 243 | 27 | - | 0.0257 | 0.0409 | 0.8219 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_30 | 243 | 27 | - | 0.0461 | 0.0607 | 0.6090 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_30 | 243 | 27 | - | 0.0370 | 0.0406 | 0.8246 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_30 | 243 | 27 | 0.0001 | - | - | - | 0.0000 | 0.0001 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_30 | 243 | 27 | 0.0001 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0002 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0002 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_31 | 243 | 27 | - | 0.0834 | 0.1021 | 0.7364 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_31 | 243 | 27 | 0.0001 | 0.0024 | 0.0028 | 0.9998 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_31 | 243 | 27 | - | 0.0041 | 0.0044 | 0.9995 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_31 | 243 | 27 | - | 0.0082 | 0.0096 | 0.9977 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_31 | 243 | 27 | - | 0.0098 | 0.0119 | 0.9964 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_31 | 243 | 27 | - | 0.0095 | 0.0104 | 0.9973 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_31 | 243 | 27 | - | 0.0096 | 0.0127 | 0.9960 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_31 | 243 | 27 | - | 0.0096 | 0.0118 | 0.9965 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_31 | 243 | 27 | - | 0.0029 | 0.0038 | 0.9996 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_31 | 243 | 27 | 0.0001 | - | - | - | 0.0065 | 0.0295 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_31 | 243 | 27 | 0.0001 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_31 | 243 | 27 | - | - | - | - | 0.0044 | 0.0235 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_31 | 243 | 27 | - | - | - | - | 0.0000 | 0.0012 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_31 | 243 | 27 | - | - | - | - | 0.0236 | 0.0333 | 0.9600 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_31 | 243 | 27 | - | - | - | - | 0.0002 | 0.0043 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_31 | 243 | 27 | - | - | - | - | 0.0000 | 0.0003 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_32 | 243 | 27 | - | 0.0982 | 0.1104 | 0.7584 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_32 | 243 | 27 | 0.0100 | 0.0030 | 0.0045 | 0.9996 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_32 | 243 | 27 | - | 0.0022 | 0.0030 | 0.9998 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_32 | 243 | 27 | - | 0.0035 | 0.0045 | 0.9996 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_32 | 243 | 27 | - | 0.0048 | 0.0064 | 0.9992 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_32 | 243 | 27 | - | 0.0044 | 0.0055 | 0.9994 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_32 | 243 | 27 | - | 0.0083 | 0.0099 | 0.9980 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_32 | 243 | 27 | - | 0.0058 | 0.0084 | 0.9986 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_32 | 243 | 27 | - | 0.0033 | 0.0048 | 0.9995 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_32 | 243 | 27 | 0.0100 | - | - | - | 0.0046 | 0.0160 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_32 | 243 | 27 | 0.0100 | - | - | - | 0.0024 | 0.0093 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_32 | 243 | 27 | - | - | - | - | 0.0038 | 0.0162 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_32 | 243 | 27 | - | - | - | - | 0.0006 | 0.0046 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_32 | 243 | 27 | - | - | - | - | 0.0001 | 0.0026 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_32 | 243 | 27 | - | - | - | - | 0.0000 | 0.0009 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_32 | 243 | 27 | - | - | - | - | 0.0000 | 0.0003 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_33 | 243 | 27 | - | 0.0743 | 0.0819 | 0.8789 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_33 | 243 | 27 | 0.0001 | 0.0024 | 0.0033 | 0.9998 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_33 | 243 | 27 | - | 0.0034 | 0.0051 | 0.9995 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_33 | 243 | 27 | - | 0.0038 | 0.0047 | 0.9996 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_33 | 243 | 27 | - | 0.0057 | 0.0078 | 0.9989 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_33 | 243 | 27 | - | 0.0045 | 0.0055 | 0.9995 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_33 | 243 | 27 | - | 0.0155 | 0.0188 | 0.9936 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_33 | 243 | 27 | - | 0.0051 | 0.0063 | 0.9993 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_33 | 243 | 27 | - | 0.0057 | 0.0071 | 0.9991 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_33 | 243 | 27 | 0.0001 | - | - | - | 0.0017 | 0.0123 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_33 | 243 | 27 | 0.0001 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_33 | 243 | 27 | - | - | - | - | 0.0010 | 0.0102 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_33 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_33 | 243 | 27 | - | - | - | - | 0.0000 | 0.0017 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_33 | 243 | 27 | - | - | - | - | 0.0002 | 0.0057 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_33 | 243 | 27 | - | - | - | - | 0.0000 | 0.0004 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_34 | 243 | 27 | - | 0.0616 | 0.0784 | 0.8056 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_34 | 243 | 27 | 0.1000 | 0.0025 | 0.0031 | 0.9997 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_34 | 243 | 27 | - | 0.0022 | 0.0029 | 0.9997 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_34 | 243 | 27 | - | 0.0032 | 0.0042 | 0.9994 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_34 | 243 | 27 | - | 0.0037 | 0.0047 | 0.9993 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_34 | 243 | 27 | - | 0.0041 | 0.0052 | 0.9991 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_34 | 243 | 27 | - | 0.0123 | 0.0164 | 0.9915 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_34 | 243 | 27 | - | 0.0051 | 0.0059 | 0.9989 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_34 | 243 | 27 | - | 0.0029 | 0.0038 | 0.9995 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_34 | 243 | 27 | 0.1000 | - | - | - | 0.0143 | 0.0383 | 0.9655 | 1.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_34 | 243 | 27 | 0.1000 | - | - | - | 0.0064 | 0.0154 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_34 | 243 | 27 | - | - | - | - | 0.0169 | 0.0442 | 0.9655 | 1.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_34 | 243 | 27 | - | - | - | - | 0.0173 | 0.0316 | 0.9655 | 1.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_34 | 243 | 27 | - | - | - | - | 0.0477 | 0.0582 | 0.9333 | 2.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_34 | 243 | 27 | - | - | - | - | 0.0251 | 0.0369 | 0.9655 | 1.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_34 | 243 | 27 | - | - | - | - | 0.0360 | 0.0380 | 0.9655 | 1.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_35 | 243 | 27 | - | 0.1268 | 0.1427 | 0.6214 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_35 | 243 | 27 | 0.0001 | 0.0018 | 0.0029 | 0.9998 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_35 | 243 | 27 | - | 0.0058 | 0.0073 | 0.9990 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_35 | 243 | 27 | - | 0.0095 | 0.0151 | 0.9957 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_35 | 243 | 27 | - | 0.0110 | 0.0168 | 0.9948 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_35 | 243 | 27 | - | 0.0098 | 0.0152 | 0.9957 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_35 | 243 | 27 | - | 0.0102 | 0.0130 | 0.9969 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_35 | 243 | 27 | - | 0.0126 | 0.0199 | 0.9926 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_35 | 243 | 27 | - | 0.0066 | 0.0108 | 0.9978 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_35 | 243 | 27 | 0.0001 | - | - | - | 0.0067 | 0.0173 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_35 | 243 | 27 | 0.0001 | - | - | - | 0.0058 | 0.0147 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_35 | 243 | 27 | - | - | - | - | 0.0098 | 0.0201 | 0.9474 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_35 | 243 | 27 | - | - | - | - | 0.0208 | 0.0278 | 0.9474 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_35 | 243 | 27 | - | - | - | - | 0.0271 | 0.0317 | 0.9474 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_35 | 243 | 27 | - | - | - | - | 0.0300 | 0.0333 | 0.9474 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_35 | 243 | 27 | - | - | - | - | 0.0370 | 0.0370 | 0.9474 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_36 | 243 | 27 | - | 0.1091 | 0.1167 | 0.6625 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_36 | 243 | 27 | 0.0001 | 0.0020 | 0.0024 | 0.9999 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_36 | 243 | 27 | - | 0.0017 | 0.0022 | 0.9999 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_36 | 243 | 27 | - | 0.0041 | 0.0052 | 0.9993 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_36 | 243 | 27 | - | 0.0042 | 0.0054 | 0.9993 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_36 | 243 | 27 | - | 0.0052 | 0.0065 | 0.9990 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_36 | 243 | 27 | - | 0.0063 | 0.0085 | 0.9982 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_36 | 243 | 27 | - | 0.0072 | 0.0092 | 0.9979 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_36 | 243 | 27 | - | 0.0058 | 0.0064 | 0.9990 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_36 | 243 | 27 | 0.0001 | - | - | - | 0.0079 | 0.0298 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_36 | 243 | 27 | 0.0001 | - | - | - | 0.0033 | 0.0111 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_36 | 243 | 27 | - | - | - | - | 0.0107 | 0.0350 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_36 | 243 | 27 | - | - | - | - | 0.0165 | 0.0247 | 0.9600 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_36 | 243 | 27 | - | - | - | - | 0.0075 | 0.0207 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_36 | 243 | 27 | - | - | - | - | 0.0109 | 0.0228 | 0.9600 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_36 | 243 | 27 | - | - | - | - | 0.0342 | 0.0355 | 0.9600 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_37 | 243 | 27 | - | 0.0996 | 0.1078 | 0.6262 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_37 | 243 | 27 | 0.0001 | 0.0022 | 0.0028 | 0.9997 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_37 | 243 | 27 | - | 0.0020 | 0.0026 | 0.9998 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_37 | 243 | 27 | - | 0.0048 | 0.0065 | 0.9986 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_37 | 243 | 27 | - | 0.0052 | 0.0073 | 0.9983 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_37 | 243 | 27 | - | 0.0054 | 0.0066 | 0.9986 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_37 | 243 | 27 | - | 0.0229 | 0.0291 | 0.9728 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_37 | 243 | 27 | - | 0.0082 | 0.0116 | 0.9957 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_37 | 243 | 27 | - | 0.0039 | 0.0051 | 0.9992 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_37 | 243 | 27 | 0.0001 | - | - | - | 0.0049 | 0.0252 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_37 | 243 | 27 | 0.0001 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_37 | 243 | 27 | - | - | - | - | 0.0094 | 0.0329 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_37 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_37 | 243 | 27 | - | - | - | - | 0.0003 | 0.0053 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_37 | 243 | 27 | - | - | - | - | 0.0008 | 0.0078 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_37 | 243 | 27 | - | - | - | - | 0.0000 | 0.0004 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_38 | 243 | 27 | - | 0.1289 | 0.1498 | 0.7134 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_38 | 243 | 27 | 0.0010 | 0.0129 | 0.0137 | 0.9976 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_38 | 243 | 27 | - | 0.0093 | 0.0104 | 0.9986 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_38 | 243 | 27 | - | 0.0216 | 0.0353 | 0.9841 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_38 | 243 | 27 | - | 0.0268 | 0.0567 | 0.9589 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_38 | 243 | 27 | - | 0.0263 | 0.0487 | 0.9697 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_38 | 243 | 27 | - | 0.0731 | 0.0908 | 0.8946 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_38 | 243 | 27 | - | 0.0248 | 0.0418 | 0.9777 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_38 | 243 | 27 | - | 0.0517 | 0.0785 | 0.9213 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_38 | 243 | 27 | 0.0010 | - | - | - | 0.0138 | 0.0334 | 0.9231 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_38 | 243 | 27 | 0.0010 | - | - | - | 0.0370 | 0.0370 | 0.9231 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_38 | 243 | 27 | - | - | - | - | 0.0052 | 0.0231 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_38 | 243 | 27 | - | - | - | - | 0.0009 | 0.0057 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_38 | 243 | 27 | - | - | - | - | 0.0517 | 0.0604 | 0.8750 | 2.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_38 | 243 | 27 | - | - | - | - | 0.0021 | 0.0181 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_38 | 243 | 27 | - | - | - | - | 0.0000 | 0.0021 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_39 | 243 | 27 | - | 0.2574 | 0.2791 | -0.7414 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_39 | 243 | 27 | 0.0100 | 0.0057 | 0.0086 | 0.9983 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_39 | 243 | 27 | - | 0.0062 | 0.0073 | 0.9988 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_39 | 243 | 27 | - | 0.0103 | 0.0141 | 0.9956 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_39 | 243 | 27 | - | 0.0212 | 0.0406 | 0.9631 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_39 | 243 | 27 | - | 0.0121 | 0.0168 | 0.9937 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_39 | 243 | 27 | - | 0.1414 | 0.2669 | -0.5928 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_39 | 243 | 27 | - | 0.0171 | 0.0344 | 0.9735 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_39 | 243 | 27 | - | 0.0731 | 0.0918 | 0.8114 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_39 | 243 | 27 | 0.0100 | - | - | - | 0.0335 | 0.0644 | 0.8571 | 2.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_39 | 243 | 27 | 0.0100 | - | - | - | 0.0416 | 0.0501 | 0.9231 | 1.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_39 | 243 | 27 | - | - | - | - | 0.0326 | 0.0610 | 0.8571 | 2.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_39 | 243 | 27 | - | - | - | - | 0.0463 | 0.0556 | 0.8571 | 2.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_39 | 243 | 27 | - | - | - | - | 0.1526 | 0.1666 | 0.7059 | 5.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_39 | 243 | 27 | - | - | - | - | 0.0426 | 0.0759 | 0.8571 | 2.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_39 | 243 | 27 | - | - | - | - | 0.1481 | 0.1482 | 0.7500 | 4.0000 |
| LOLO | regression | Physics SFR | physics_sfr | loss_0.40 | 180 | 90 | - | 0.0538 | 0.0645 | 0.5885 | - | - | - | - |
| LOLO | regression | Ridge | linear | loss_0.40 | 180 | 90 | 0.0100 | 0.0021 | 0.0024 | 0.9994 | - | - | - | - |
| LOLO | regression | Poly Swing Surrogate | analytical | loss_0.40 | 180 | 90 | - | 0.0058 | 0.0062 | 0.9961 | - | - | - | - |
| LOLO | regression | Gradient Boosting (GBDT) | gbdt | loss_0.40 | 180 | 90 | - | 0.0159 | 0.0241 | 0.9425 | - | - | - | - |
| LOLO | regression | GBDT (HGB) | lgbm | loss_0.40 | 180 | 90 | - | 0.0281 | 0.0368 | 0.8664 | - | - | - | - |
| LOLO | regression | Random Forest | rf | loss_0.40 | 180 | 90 | - | 0.0163 | 0.0271 | 0.9272 | - | - | - | - |
| LOLO | regression | MLP | mlp | loss_0.40 | 180 | 90 | - | 0.0338 | 0.0599 | 0.6461 | - | - | - | - |
| LOLO | regression | Decision Tree | dt | loss_0.40 | 180 | 90 | - | 0.0259 | 0.0336 | 0.8884 | - | - | - | - |
| LOLO | regression | SVR | svr | loss_0.40 | 180 | 90 | - | 0.0172 | 0.0286 | 0.9193 | - | - | - | - |
| LOLO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | loss_0.40 | 180 | 90 | 0.0100 | - | - | - | 0.0082 | 0.0204 | 0.9942 | 1.0000 |
| LOLO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | loss_0.40 | 180 | 90 | 0.0100 | - | - | - | 0.0111 | 0.0111 | 0.9942 | 1.0000 |
| LOLO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | loss_0.40 | 180 | 90 | - | - | - | - | 0.0064 | 0.0179 | 0.9942 | 1.0000 |
| LOLO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | loss_0.40 | 180 | 90 | - | - | - | - | 0.0063 | 0.0095 | 0.9942 | 1.0000 |
| LOLO | classification | Logistic Regression | logistic_clf | loss_0.40 | 180 | 90 | - | - | - | - | 0.0452 | 0.0476 | 0.9770 | 4.0000 |
| LOLO | classification | Random Forest Classifier | rf_clf | loss_0.40 | 180 | 90 | - | - | - | - | 0.0083 | 0.0118 | 0.9942 | 1.0000 |
| LOLO | classification | HistGradientBoosting (sklearn) | lgbm_clf | loss_0.40 | 180 | 90 | - | - | - | - | 0.0111 | 0.0108 | 0.9942 | 1.0000 |
| LOLO | regression | Physics SFR | physics_sfr | loss_0.70 | 180 | 90 | - | 0.1309 | 0.1557 | 0.0634 | - | - | - | - |
| LOLO | regression | Ridge | linear | loss_0.70 | 180 | 90 | 0.0010 | 0.0037 | 0.0054 | 0.9989 | - | - | - | - |
| LOLO | regression | Poly Swing Surrogate | analytical | loss_0.70 | 180 | 90 | - | 0.0038 | 0.0054 | 0.9989 | - | - | - | - |
| LOLO | regression | Gradient Boosting (GBDT) | gbdt | loss_0.70 | 180 | 90 | - | 0.0079 | 0.0098 | 0.9963 | - | - | - | - |
| LOLO | regression | GBDT (HGB) | lgbm | loss_0.70 | 180 | 90 | - | 0.0104 | 0.0132 | 0.9933 | - | - | - | - |
| LOLO | regression | Random Forest | rf | loss_0.70 | 180 | 90 | - | 0.0090 | 0.0111 | 0.9952 | - | - | - | - |
| LOLO | regression | MLP | mlp | loss_0.70 | 180 | 90 | - | 0.0284 | 0.0378 | 0.9448 | - | - | - | - |
| LOLO | regression | Decision Tree | dt | loss_0.70 | 180 | 90 | - | 0.0136 | 0.0189 | 0.9862 | - | - | - | - |
| LOLO | regression | SVR | svr | loss_0.70 | 180 | 90 | - | 0.0185 | 0.0382 | 0.9435 | - | - | - | - |
| LOLO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | loss_0.70 | 180 | 90 | 0.0010 | - | - | - | 0.0260 | 0.0739 | 0.9508 | 0.0000 |
| LOLO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | loss_0.70 | 180 | 90 | 0.0010 | - | - | - | 0.0233 | 0.0257 | 0.9677 | 0.0000 |
| LOLO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | loss_0.70 | 180 | 90 | - | - | - | - | 0.0364 | 0.0788 | 0.8571 | 0.0000 |
| LOLO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | loss_0.70 | 180 | 90 | - | - | - | - | 0.0457 | 0.0630 | 0.8364 | 0.0000 |
| LOLO | classification | Logistic Regression | logistic_clf | loss_0.70 | 180 | 90 | - | - | - | - | 0.0966 | 0.1136 | 0.7925 | 0.0000 |
| LOLO | classification | Random Forest Classifier | rf_clf | loss_0.70 | 180 | 90 | - | - | - | - | 0.0316 | 0.0588 | 0.9508 | 0.0000 |
| LOLO | classification | HistGradientBoosting (sklearn) | lgbm_clf | loss_0.70 | 180 | 90 | - | - | - | - | 0.0333 | 0.0332 | 0.9508 | 0.0000 |
| LOLO | regression | Physics SFR | physics_sfr | loss_1.00 | 180 | 90 | - | 0.1445 | 0.1648 | 0.4144 | - | - | - | - |
| LOLO | regression | Ridge | linear | loss_1.00 | 180 | 90 | 0.0100 | 0.0058 | 0.0078 | 0.9987 | - | - | - | - |
| LOLO | regression | Poly Swing Surrogate | analytical | loss_1.00 | 180 | 90 | - | 0.0084 | 0.0107 | 0.9975 | - | - | - | - |
| LOLO | regression | Gradient Boosting (GBDT) | gbdt | loss_1.00 | 180 | 90 | - | 0.0426 | 0.0864 | 0.8388 | - | - | - | - |
| LOLO | regression | GBDT (HGB) | lgbm | loss_1.00 | 180 | 90 | - | 0.0523 | 0.0956 | 0.8029 | - | - | - | - |
| LOLO | regression | Random Forest | rf | loss_1.00 | 180 | 90 | - | 0.0540 | 0.0997 | 0.7856 | - | - | - | - |
| LOLO | regression | MLP | mlp | loss_1.00 | 180 | 90 | - | 0.0880 | 0.1478 | 0.5286 | - | - | - | - |
| LOLO | regression | Decision Tree | dt | loss_1.00 | 180 | 90 | - | 0.0541 | 0.1022 | 0.7748 | - | - | - | - |
| LOLO | regression | SVR | svr | loss_1.00 | 180 | 90 | - | 0.1410 | 0.2208 | -0.0521 | - | - | - | - |
| LOLO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | loss_1.00 | 180 | 90 | 0.0100 | - | - | - | 0.0036 | 0.0067 | 0.9474 | 1.0000 |
| LOLO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | loss_1.00 | 180 | 90 | 0.0100 | - | - | - | 0.0009 | 0.0031 | 1.0000 | 0.0000 |
| LOLO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | loss_1.00 | 180 | 90 | - | - | - | - | 0.0061 | 0.0087 | 0.9474 | 1.0000 |
| LOLO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | loss_1.00 | 180 | 90 | - | - | - | - | 0.0111 | 0.0111 | 0.9474 | 1.0000 |
| LOLO | classification | Logistic Regression | logistic_clf | loss_1.00 | 180 | 90 | - | - | - | - | 0.0111 | 0.0116 | 0.9474 | 1.0000 |
| LOLO | classification | Random Forest Classifier | rf_clf | loss_1.00 | 180 | 90 | - | - | - | - | 0.0065 | 0.0111 | 0.9474 | 1.0000 |
| LOLO | classification | HistGradientBoosting (sklearn) | lgbm_clf | loss_1.00 | 180 | 90 | - | - | - | - | 0.0107 | 0.0112 | 0.9474 | 1.0000 |
| LORO | regression | Physics SFR | physics_sfr | res_10pct | 180 | 90 | - | 0.0938 | 0.1164 | 0.7056 | - | - | - | - |
| LORO | regression | Ridge | linear | res_10pct | 180 | 90 | 0.0100 | 0.0027 | 0.0037 | 0.9997 | - | - | - | - |
| LORO | regression | Poly Swing Surrogate | analytical | res_10pct | 180 | 90 | - | 0.0032 | 0.0044 | 0.9996 | - | - | - | - |
| LORO | regression | Gradient Boosting (GBDT) | gbdt | res_10pct | 180 | 90 | - | 0.0060 | 0.0081 | 0.9986 | - | - | - | - |
| LORO | regression | GBDT (HGB) | lgbm | res_10pct | 180 | 90 | - | 0.0087 | 0.0121 | 0.9968 | - | - | - | - |
| LORO | regression | Random Forest | rf | res_10pct | 180 | 90 | - | 0.0071 | 0.0093 | 0.9981 | - | - | - | - |
| LORO | regression | MLP | mlp | res_10pct | 180 | 90 | - | 0.0117 | 0.0158 | 0.9946 | - | - | - | - |
| LORO | regression | Decision Tree | dt | res_10pct | 180 | 90 | - | 0.0090 | 0.0119 | 0.9969 | - | - | - | - |
| LORO | regression | SVR | svr | res_10pct | 180 | 90 | - | 0.0041 | 0.0074 | 0.9988 | - | - | - | - |
| LORO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | res_10pct | 180 | 90 | 0.0100 | - | - | - | 0.0110 | 0.0319 | 0.9901 | 0.0000 |
| LORO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | res_10pct | 180 | 90 | 0.0100 | - | - | - | 0.0224 | 0.0238 | 0.9800 | 0.0000 |
| LORO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | res_10pct | 180 | 90 | - | - | - | - | 0.0140 | 0.0248 | 0.9703 | 1.0000 |
| LORO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | res_10pct | 180 | 90 | - | - | - | - | 0.0333 | 0.0333 | 0.9703 | 1.0000 |
| LORO | classification | Logistic Regression | logistic_clf | res_10pct | 180 | 90 | - | - | - | - | 0.0231 | 0.0259 | 0.9804 | 1.0000 |
| LORO | classification | Random Forest Classifier | rf_clf | res_10pct | 180 | 90 | - | - | - | - | 0.0205 | 0.0259 | 0.9703 | 1.0000 |
| LORO | classification | HistGradientBoosting (sklearn) | lgbm_clf | res_10pct | 180 | 90 | - | - | - | - | 0.0333 | 0.0331 | 0.9703 | 1.0000 |
| LORO | regression | Physics SFR | physics_sfr | res_20pct | 180 | 90 | - | 0.1074 | 0.1324 | 0.6979 | - | - | - | - |
| LORO | regression | Ridge | linear | res_20pct | 180 | 90 | 0.1000 | 0.0024 | 0.0036 | 0.9998 | - | - | - | - |
| LORO | regression | Poly Swing Surrogate | analytical | res_20pct | 180 | 90 | - | 0.0034 | 0.0044 | 0.9997 | - | - | - | - |
| LORO | regression | Gradient Boosting (GBDT) | gbdt | res_20pct | 180 | 90 | - | 0.0079 | 0.0119 | 0.9976 | - | - | - | - |
| LORO | regression | GBDT (HGB) | lgbm | res_20pct | 180 | 90 | - | 0.0103 | 0.0191 | 0.9937 | - | - | - | - |
| LORO | regression | Random Forest | rf | res_20pct | 180 | 90 | - | 0.0078 | 0.0119 | 0.9976 | - | - | - | - |
| LORO | regression | MLP | mlp | res_20pct | 180 | 90 | - | 0.0070 | 0.0088 | 0.9987 | - | - | - | - |
| LORO | regression | Decision Tree | dt | res_20pct | 180 | 90 | - | 0.0118 | 0.0173 | 0.9948 | - | - | - | - |
| LORO | regression | SVR | svr | res_20pct | 180 | 90 | - | 0.0035 | 0.0064 | 0.9993 | - | - | - | - |
| LORO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | res_20pct | 180 | 90 | 0.1000 | - | - | - | 0.0055 | 0.0248 | 1.0000 | 0.0000 |
| LORO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | res_20pct | 180 | 90 | 0.1000 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LORO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | res_20pct | 180 | 90 | - | - | - | - | 0.0070 | 0.0299 | 1.0000 | 0.0000 |
| LORO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | res_20pct | 180 | 90 | - | - | - | - | 0.0049 | 0.0151 | 1.0000 | 0.0000 |
| LORO | classification | Logistic Regression | logistic_clf | res_20pct | 180 | 90 | - | - | - | - | 0.0030 | 0.0139 | 1.0000 | 0.0000 |
| LORO | classification | Random Forest Classifier | rf_clf | res_20pct | 180 | 90 | - | - | - | - | 0.0029 | 0.0151 | 1.0000 | 0.0000 |
| LORO | classification | HistGradientBoosting (sklearn) | lgbm_clf | res_20pct | 180 | 90 | - | - | - | - | 0.0008 | 0.0035 | 1.0000 | 0.0000 |
| LORO | regression | Physics SFR | physics_sfr | res_30pct | 180 | 90 | - | 0.1280 | 0.1564 | 0.6744 | - | - | - | - |
| LORO | regression | Ridge | linear | res_30pct | 180 | 90 | 0.0100 | 0.0040 | 0.0056 | 0.9996 | - | - | - | - |
| LORO | regression | Poly Swing Surrogate | analytical | res_30pct | 180 | 90 | - | 0.0041 | 0.0061 | 0.9995 | - | - | - | - |
| LORO | regression | Gradient Boosting (GBDT) | gbdt | res_30pct | 180 | 90 | - | 0.0124 | 0.0259 | 0.9911 | - | - | - | - |
| LORO | regression | GBDT (HGB) | lgbm | res_30pct | 180 | 90 | - | 0.0164 | 0.0349 | 0.9838 | - | - | - | - |
| LORO | regression | Random Forest | rf | res_30pct | 180 | 90 | - | 0.0143 | 0.0299 | 0.9881 | - | - | - | - |
| LORO | regression | MLP | mlp | res_30pct | 180 | 90 | - | 0.0121 | 0.0152 | 0.9969 | - | - | - | - |
| LORO | regression | Decision Tree | dt | res_30pct | 180 | 90 | - | 0.0151 | 0.0285 | 0.9892 | - | - | - | - |
| LORO | regression | SVR | svr | res_30pct | 180 | 90 | - | 0.0201 | 0.0512 | 0.9650 | - | - | - | - |
| LORO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | res_30pct | 180 | 90 | 0.0100 | - | - | - | 0.0154 | 0.0328 | 0.9697 | 2.0000 |
| LORO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | res_30pct | 180 | 90 | 0.0100 | - | - | - | 0.0151 | 0.0178 | 0.9697 | 2.0000 |
| LORO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | res_30pct | 180 | 90 | - | - | - | - | 0.0127 | 0.0285 | 0.9697 | 2.0000 |
| LORO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | res_30pct | 180 | 90 | - | - | - | - | 0.0181 | 0.0189 | 0.9697 | 2.0000 |
| LORO | classification | Logistic Regression | logistic_clf | res_30pct | 180 | 90 | - | - | - | - | 0.0517 | 0.0591 | 0.9275 | 5.0000 |
| LORO | classification | Random Forest Classifier | rf_clf | res_30pct | 180 | 90 | - | - | - | - | 0.0196 | 0.0244 | 0.9697 | 2.0000 |
| LORO | classification | HistGradientBoosting (sklearn) | lgbm_clf | res_30pct | 180 | 90 | - | - | - | - | 0.0222 | 0.0223 | 0.9697 | 2.0000 |