| scheme | task | model | model_key | fold_id | n_train | n_test | nested_ridge_alpha | mae_hz | rmse_hz | r2 | brier | ece | f1 | missed_insecure |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LOGO | regression | Physics SFR | physics_sfr | gen_30 | 243 | 27 | - | 0.0578 | 0.0612 | 0.6018 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_30 | 243 | 27 | 0.0010 | 0.0062 | 0.0072 | 0.9945 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_30 | 243 | 27 | - | 0.0071 | 0.0083 | 0.9927 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_30 | 243 | 27 | - | 0.0426 | 0.0591 | 0.6285 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_30 | 243 | 27 | - | 0.0479 | 0.0645 | 0.5580 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_30 | 243 | 27 | - | 0.0455 | 0.0626 | 0.5843 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_30 | 243 | 27 | - | 0.1271 | 0.2080 | -3.5944 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_30 | 243 | 27 | - | 0.0441 | 0.0596 | 0.6233 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_30 | 243 | 27 | - | 0.0371 | 0.0408 | 0.8232 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_30 | 243 | 27 | 0.0010 | - | - | - | 0.0000 | 0.0001 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_30 | 243 | 27 | 0.0010 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0001 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_30 | 243 | 27 | - | - | - | - | 0.0000 | 0.0002 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_31 | 243 | 27 | - | 0.0834 | 0.1021 | 0.7365 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_31 | 243 | 27 | 0.1000 | 0.0026 | 0.0036 | 0.9997 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_31 | 243 | 27 | - | 0.0040 | 0.0042 | 0.9995 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_31 | 243 | 27 | - | 0.0079 | 0.0094 | 0.9978 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_31 | 243 | 27 | - | 0.0094 | 0.0117 | 0.9966 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_31 | 243 | 27 | - | 0.0097 | 0.0106 | 0.9971 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_31 | 243 | 27 | - | 0.0081 | 0.0094 | 0.9977 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_31 | 243 | 27 | - | 0.0095 | 0.0117 | 0.9965 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_31 | 243 | 27 | - | 0.0033 | 0.0045 | 0.9995 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_31 | 243 | 27 | 0.1000 | - | - | - | 0.0061 | 0.0271 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_31 | 243 | 27 | 0.1000 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_31 | 243 | 27 | - | - | - | - | 0.0047 | 0.0239 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_31 | 243 | 27 | - | - | - | - | 0.0008 | 0.0053 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_31 | 243 | 27 | - | - | - | - | 0.0236 | 0.0333 | 0.9600 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_31 | 243 | 27 | - | - | - | - | 0.0002 | 0.0043 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_31 | 243 | 27 | - | - | - | - | 0.0000 | 0.0003 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_32 | 243 | 27 | - | 0.0979 | 0.1099 | 0.7613 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_32 | 243 | 27 | 0.0100 | 0.0035 | 0.0050 | 0.9995 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_32 | 243 | 27 | - | 0.0027 | 0.0039 | 0.9997 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_32 | 243 | 27 | - | 0.0036 | 0.0044 | 0.9996 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_32 | 243 | 27 | - | 0.0052 | 0.0064 | 0.9992 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_32 | 243 | 27 | - | 0.0044 | 0.0055 | 0.9994 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_32 | 243 | 27 | - | 0.0108 | 0.0125 | 0.9969 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_32 | 243 | 27 | - | 0.0052 | 0.0067 | 0.9991 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_32 | 243 | 27 | - | 0.0038 | 0.0059 | 0.9993 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_32 | 243 | 27 | 0.0100 | - | - | - | 0.0047 | 0.0161 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_32 | 243 | 27 | 0.0100 | - | - | - | 0.0041 | 0.0123 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_32 | 243 | 27 | - | - | - | - | 0.0041 | 0.0166 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_32 | 243 | 27 | - | - | - | - | 0.0016 | 0.0077 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_32 | 243 | 27 | - | - | - | - | 0.0001 | 0.0026 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_32 | 243 | 27 | - | - | - | - | 0.0000 | 0.0009 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_32 | 243 | 27 | - | - | - | - | 0.0000 | 0.0003 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_33 | 243 | 27 | - | 0.0743 | 0.0819 | 0.8789 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_33 | 243 | 27 | 0.0001 | 0.0026 | 0.0035 | 0.9998 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_33 | 243 | 27 | - | 0.0034 | 0.0054 | 0.9995 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_33 | 243 | 27 | - | 0.0037 | 0.0045 | 0.9996 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_33 | 243 | 27 | - | 0.0061 | 0.0083 | 0.9988 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_33 | 243 | 27 | - | 0.0044 | 0.0055 | 0.9995 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_33 | 243 | 27 | - | 0.0224 | 0.0297 | 0.9841 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_33 | 243 | 27 | - | 0.0052 | 0.0064 | 0.9993 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_33 | 243 | 27 | - | 0.0058 | 0.0073 | 0.9990 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_33 | 243 | 27 | 0.0001 | - | - | - | 0.0017 | 0.0123 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_33 | 243 | 27 | 0.0001 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_33 | 243 | 27 | - | - | - | - | 0.0011 | 0.0108 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_33 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_33 | 243 | 27 | - | - | - | - | 0.0000 | 0.0017 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_33 | 243 | 27 | - | - | - | - | 0.0002 | 0.0057 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_33 | 243 | 27 | - | - | - | - | 0.0000 | 0.0004 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_34 | 243 | 27 | - | 0.0616 | 0.0784 | 0.8056 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_34 | 243 | 27 | 0.0001 | 0.0018 | 0.0022 | 0.9998 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_34 | 243 | 27 | - | 0.0022 | 0.0030 | 0.9997 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_34 | 243 | 27 | - | 0.0040 | 0.0050 | 0.9992 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_34 | 243 | 27 | - | 0.0038 | 0.0047 | 0.9993 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_34 | 243 | 27 | - | 0.0043 | 0.0059 | 0.9989 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_34 | 243 | 27 | - | 0.0074 | 0.0084 | 0.9978 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_34 | 243 | 27 | - | 0.0056 | 0.0065 | 0.9987 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_34 | 243 | 27 | - | 0.0030 | 0.0039 | 0.9995 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_34 | 243 | 27 | 0.0001 | - | - | - | 0.0135 | 0.0375 | 0.9655 | 1.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_34 | 243 | 27 | 0.0001 | - | - | - | 0.0048 | 0.0134 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_34 | 243 | 27 | - | - | - | - | 0.0170 | 0.0446 | 0.9655 | 1.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_34 | 243 | 27 | - | - | - | - | 0.0172 | 0.0317 | 0.9655 | 1.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_34 | 243 | 27 | - | - | - | - | 0.0477 | 0.0582 | 0.9333 | 2.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_34 | 243 | 27 | - | - | - | - | 0.0251 | 0.0369 | 0.9655 | 1.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_34 | 243 | 27 | - | - | - | - | 0.0360 | 0.0380 | 0.9655 | 1.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_35 | 243 | 27 | - | 0.1268 | 0.1426 | 0.6218 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_35 | 243 | 27 | 0.0001 | 0.0020 | 0.0033 | 0.9998 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_35 | 243 | 27 | - | 0.0060 | 0.0074 | 0.9990 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_35 | 243 | 27 | - | 0.0104 | 0.0176 | 0.9943 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_35 | 243 | 27 | - | 0.0114 | 0.0165 | 0.9950 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_35 | 243 | 27 | - | 0.0105 | 0.0170 | 0.9946 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_35 | 243 | 27 | - | 0.0131 | 0.0146 | 0.9961 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_35 | 243 | 27 | - | 0.0152 | 0.0238 | 0.9895 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_35 | 243 | 27 | - | 0.0070 | 0.0114 | 0.9976 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_35 | 243 | 27 | 0.0001 | - | - | - | 0.0068 | 0.0174 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_35 | 243 | 27 | 0.0001 | - | - | - | 0.0067 | 0.0158 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_35 | 243 | 27 | - | - | - | - | 0.0099 | 0.0203 | 0.9474 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_35 | 243 | 27 | - | - | - | - | 0.0370 | 0.0370 | 0.9474 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_35 | 243 | 27 | - | - | - | - | 0.0271 | 0.0317 | 0.9474 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_35 | 243 | 27 | - | - | - | - | 0.0300 | 0.0333 | 0.9474 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_35 | 243 | 27 | - | - | - | - | 0.0370 | 0.0370 | 0.9474 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_36 | 243 | 27 | - | 0.1091 | 0.1166 | 0.6626 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_36 | 243 | 27 | 0.0001 | 0.0022 | 0.0025 | 0.9998 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_36 | 243 | 27 | - | 0.0016 | 0.0021 | 0.9999 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_36 | 243 | 27 | - | 0.0043 | 0.0056 | 0.9992 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_36 | 243 | 27 | - | 0.0041 | 0.0052 | 0.9993 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_36 | 243 | 27 | - | 0.0051 | 0.0064 | 0.9990 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_36 | 243 | 27 | - | 0.0084 | 0.0120 | 0.9964 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_36 | 243 | 27 | - | 0.0075 | 0.0097 | 0.9977 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_36 | 243 | 27 | - | 0.0059 | 0.0065 | 0.9989 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_36 | 243 | 27 | 0.0001 | - | - | - | 0.0078 | 0.0299 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_36 | 243 | 27 | 0.0001 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_36 | 243 | 27 | - | - | - | - | 0.0111 | 0.0358 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_36 | 243 | 27 | - | - | - | - | 0.0093 | 0.0185 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_36 | 243 | 27 | - | - | - | - | 0.0075 | 0.0207 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_36 | 243 | 27 | - | - | - | - | 0.0109 | 0.0228 | 0.9600 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_36 | 243 | 27 | - | - | - | - | 0.0342 | 0.0355 | 0.9600 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_37 | 243 | 27 | - | 0.0996 | 0.1078 | 0.6262 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_37 | 243 | 27 | 0.0100 | 0.0021 | 0.0026 | 0.9998 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_37 | 243 | 27 | - | 0.0018 | 0.0024 | 0.9998 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_37 | 243 | 27 | - | 0.0051 | 0.0067 | 0.9986 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_37 | 243 | 27 | - | 0.0051 | 0.0069 | 0.9985 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_37 | 243 | 27 | - | 0.0055 | 0.0066 | 0.9986 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_37 | 243 | 27 | - | 0.0090 | 0.0114 | 0.9958 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_37 | 243 | 27 | - | 0.0074 | 0.0095 | 0.9971 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_37 | 243 | 27 | - | 0.0039 | 0.0052 | 0.9991 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_37 | 243 | 27 | 0.0100 | - | - | - | 0.0052 | 0.0258 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_37 | 243 | 27 | 0.0100 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_37 | 243 | 27 | - | - | - | - | 0.0087 | 0.0318 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_37 | 243 | 27 | - | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_37 | 243 | 27 | - | - | - | - | 0.0003 | 0.0053 | 1.0000 | 0.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_37 | 243 | 27 | - | - | - | - | 0.0008 | 0.0078 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_37 | 243 | 27 | - | - | - | - | 0.0000 | 0.0004 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_38 | 243 | 27 | - | 0.1273 | 0.1470 | 0.7283 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_38 | 243 | 27 | 0.0010 | 0.0144 | 0.0152 | 0.9971 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_38 | 243 | 27 | - | 0.0109 | 0.0129 | 0.9979 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_38 | 243 | 27 | - | 0.0240 | 0.0399 | 0.9800 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_38 | 243 | 27 | - | 0.0282 | 0.0602 | 0.9545 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_38 | 243 | 27 | - | 0.0281 | 0.0520 | 0.9660 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_38 | 243 | 27 | - | 0.0730 | 0.0864 | 0.9062 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_38 | 243 | 27 | - | 0.0262 | 0.0448 | 0.9748 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_38 | 243 | 27 | - | 0.0532 | 0.0804 | 0.9188 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_38 | 243 | 27 | 0.0010 | - | - | - | 0.0137 | 0.0333 | 0.9231 | 0.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_38 | 243 | 27 | 0.0010 | - | - | - | 0.0370 | 0.0370 | 0.9231 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_38 | 243 | 27 | - | - | - | - | 0.0049 | 0.0222 | 1.0000 | 0.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_38 | 243 | 27 | - | - | - | - | 0.0011 | 0.0064 | 1.0000 | 0.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_38 | 243 | 27 | - | - | - | - | 0.0517 | 0.0604 | 0.8750 | 2.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_38 | 243 | 27 | - | - | - | - | 0.0021 | 0.0181 | 1.0000 | 0.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_38 | 243 | 27 | - | - | - | - | 0.0000 | 0.0021 | 1.0000 | 0.0000 |
| LOGO | regression | Physics SFR | physics_sfr | gen_39 | 243 | 27 | - | 0.2574 | 0.2791 | -0.7414 | - | - | - | - |
| LOGO | regression | Ridge | linear | gen_39 | 243 | 27 | 0.0100 | 0.0055 | 0.0076 | 0.9987 | - | - | - | - |
| LOGO | regression | Poly Swing Surrogate | analytical | gen_39 | 243 | 27 | - | 0.0073 | 0.0087 | 0.9983 | - | - | - | - |
| LOGO | regression | Gradient Boosting (GBDT) | gbdt | gen_39 | 243 | 27 | - | 0.0105 | 0.0145 | 0.9953 | - | - | - | - |
| LOGO | regression | GBDT (HGB) | lgbm | gen_39 | 243 | 27 | - | 0.0216 | 0.0439 | 0.9569 | - | - | - | - |
| LOGO | regression | Random Forest | rf | gen_39 | 243 | 27 | - | 0.0127 | 0.0183 | 0.9925 | - | - | - | - |
| LOGO | regression | MLP | mlp | gen_39 | 243 | 27 | - | 0.2455 | 0.4606 | -3.7433 | - | - | - | - |
| LOGO | regression | Decision Tree | dt | gen_39 | 243 | 27 | - | 0.0185 | 0.0382 | 0.9675 | - | - | - | - |
| LOGO | regression | SVR | svr | gen_39 | 243 | 27 | - | 0.0735 | 0.0922 | 0.8100 | - | - | - | - |
| LOGO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | gen_39 | 243 | 27 | 0.0100 | - | - | - | 0.0312 | 0.0627 | 0.8571 | 2.0000 |
| LOGO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | gen_39 | 243 | 27 | 0.0100 | - | - | - | 0.0370 | 0.0370 | 0.9231 | 1.0000 |
| LOGO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | gen_39 | 243 | 27 | - | - | - | - | 0.0353 | 0.0645 | 0.8571 | 2.0000 |
| LOGO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | gen_39 | 243 | 27 | - | - | - | - | 0.0440 | 0.0571 | 0.8571 | 2.0000 |
| LOGO | classification | Logistic Regression | logistic_clf | gen_39 | 243 | 27 | - | - | - | - | 0.1526 | 0.1666 | 0.7059 | 5.0000 |
| LOGO | classification | Random Forest Classifier | rf_clf | gen_39 | 243 | 27 | - | - | - | - | 0.0426 | 0.0759 | 0.8571 | 2.0000 |
| LOGO | classification | HistGradientBoosting (sklearn) | lgbm_clf | gen_39 | 243 | 27 | - | - | - | - | 0.1481 | 0.1482 | 0.7500 | 4.0000 |
| LOLO | regression | Physics SFR | physics_sfr | loss_0.40 | 180 | 90 | - | 0.0538 | 0.0645 | 0.5885 | - | - | - | - |
| LOLO | regression | Ridge | linear | loss_0.40 | 180 | 90 | 0.0001 | 0.0030 | 0.0037 | 0.9986 | - | - | - | - |
| LOLO | regression | Poly Swing Surrogate | analytical | loss_0.40 | 180 | 90 | - | 0.0048 | 0.0052 | 0.9973 | - | - | - | - |
| LOLO | regression | Gradient Boosting (GBDT) | gbdt | loss_0.40 | 180 | 90 | - | 0.0157 | 0.0233 | 0.9465 | - | - | - | - |
| LOLO | regression | GBDT (HGB) | lgbm | loss_0.40 | 180 | 90 | - | 0.0278 | 0.0369 | 0.8653 | - | - | - | - |
| LOLO | regression | Random Forest | rf | loss_0.40 | 180 | 90 | - | 0.0150 | 0.0266 | 0.9303 | - | - | - | - |
| LOLO | regression | MLP | mlp | loss_0.40 | 180 | 90 | - | 0.0137 | 0.0218 | 0.9531 | - | - | - | - |
| LOLO | regression | Decision Tree | dt | loss_0.40 | 180 | 90 | - | 0.0246 | 0.0326 | 0.8952 | - | - | - | - |
| LOLO | regression | SVR | svr | loss_0.40 | 180 | 90 | - | 0.0173 | 0.0291 | 0.9165 | - | - | - | - |
| LOLO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | loss_0.40 | 180 | 90 | 0.0001 | - | - | - | 0.0087 | 0.0210 | 0.9942 | 1.0000 |
| LOLO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | loss_0.40 | 180 | 90 | 0.0001 | - | - | - | 0.0222 | 0.0222 | 0.9882 | 1.0000 |
| LOLO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | loss_0.40 | 180 | 90 | - | - | - | - | 0.0065 | 0.0185 | 0.9942 | 1.0000 |
| LOLO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | loss_0.40 | 180 | 90 | - | - | - | - | 0.0062 | 0.0097 | 0.9942 | 1.0000 |
| LOLO | classification | Logistic Regression | logistic_clf | loss_0.40 | 180 | 90 | - | - | - | - | 0.0452 | 0.0476 | 0.9770 | 4.0000 |
| LOLO | classification | Random Forest Classifier | rf_clf | loss_0.40 | 180 | 90 | - | - | - | - | 0.0083 | 0.0118 | 0.9942 | 1.0000 |
| LOLO | classification | HistGradientBoosting (sklearn) | lgbm_clf | loss_0.40 | 180 | 90 | - | - | - | - | 0.0111 | 0.0108 | 0.9942 | 1.0000 |
| LOLO | regression | Physics SFR | physics_sfr | loss_0.70 | 180 | 90 | - | 0.1309 | 0.1557 | 0.0634 | - | - | - | - |
| LOLO | regression | Ridge | linear | loss_0.70 | 180 | 90 | 0.0010 | 0.0039 | 0.0057 | 0.9988 | - | - | - | - |
| LOLO | regression | Poly Swing Surrogate | analytical | loss_0.70 | 180 | 90 | - | 0.0039 | 0.0053 | 0.9989 | - | - | - | - |
| LOLO | regression | Gradient Boosting (GBDT) | gbdt | loss_0.70 | 180 | 90 | - | 0.0081 | 0.0099 | 0.9962 | - | - | - | - |
| LOLO | regression | GBDT (HGB) | lgbm | loss_0.70 | 180 | 90 | - | 0.0106 | 0.0142 | 0.9922 | - | - | - | - |
| LOLO | regression | Random Forest | rf | loss_0.70 | 180 | 90 | - | 0.0088 | 0.0109 | 0.9954 | - | - | - | - |
| LOLO | regression | MLP | mlp | loss_0.70 | 180 | 90 | - | 0.0483 | 0.0755 | 0.7795 | - | - | - | - |
| LOLO | regression | Decision Tree | dt | loss_0.70 | 180 | 90 | - | 0.0128 | 0.0174 | 0.9883 | - | - | - | - |
| LOLO | regression | SVR | svr | loss_0.70 | 180 | 90 | - | 0.0184 | 0.0375 | 0.9456 | - | - | - | - |
| LOLO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | loss_0.70 | 180 | 90 | 0.0010 | - | - | - | 0.0263 | 0.0742 | 0.9508 | 0.0000 |
| LOLO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | loss_0.70 | 180 | 90 | 0.0010 | - | - | - | 0.0245 | 0.0273 | 0.9677 | 0.0000 |
| LOLO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | loss_0.70 | 180 | 90 | - | - | - | - | 0.0355 | 0.0769 | 0.8571 | 0.0000 |
| LOLO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | loss_0.70 | 180 | 90 | - | - | - | - | 0.0278 | 0.0444 | 0.9846 | 1.0000 |
| LOLO | classification | Logistic Regression | logistic_clf | loss_0.70 | 180 | 90 | - | - | - | - | 0.0966 | 0.1136 | 0.7925 | 0.0000 |
| LOLO | classification | Random Forest Classifier | rf_clf | loss_0.70 | 180 | 90 | - | - | - | - | 0.0316 | 0.0588 | 0.9508 | 0.0000 |
| LOLO | classification | HistGradientBoosting (sklearn) | lgbm_clf | loss_0.70 | 180 | 90 | - | - | - | - | 0.0333 | 0.0332 | 0.9508 | 0.0000 |
| LOLO | regression | Physics SFR | physics_sfr | loss_1.00 | 180 | 90 | - | 0.1440 | 0.1639 | 0.4254 | - | - | - | - |
| LOLO | regression | Ridge | linear | loss_1.00 | 180 | 90 | 0.0100 | 0.0062 | 0.0082 | 0.9986 | - | - | - | - |
| LOLO | regression | Poly Swing Surrogate | analytical | loss_1.00 | 180 | 90 | - | 0.0088 | 0.0110 | 0.9974 | - | - | - | - |
| LOLO | regression | Gradient Boosting (GBDT) | gbdt | loss_1.00 | 180 | 90 | - | 0.0423 | 0.0862 | 0.8410 | - | - | - | - |
| LOLO | regression | GBDT (HGB) | lgbm | loss_1.00 | 180 | 90 | - | 0.0525 | 0.0971 | 0.7984 | - | - | - | - |
| LOLO | regression | Random Forest | rf | loss_1.00 | 180 | 90 | - | 0.0554 | 0.1021 | 0.7769 | - | - | - | - |
| LOLO | regression | MLP | mlp | loss_1.00 | 180 | 90 | - | 0.0364 | 0.0895 | 0.8285 | - | - | - | - |
| LOLO | regression | Decision Tree | dt | loss_1.00 | 180 | 90 | - | 0.0420 | 0.0843 | 0.8481 | - | - | - | - |
| LOLO | regression | SVR | svr | loss_1.00 | 180 | 90 | - | 0.1415 | 0.2220 | -0.0544 | - | - | - | - |
| LOLO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | loss_1.00 | 180 | 90 | 0.0100 | - | - | - | 0.0036 | 0.0067 | 0.9474 | 1.0000 |
| LOLO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | loss_1.00 | 180 | 90 | 0.0100 | - | - | - | 0.0009 | 0.0031 | 1.0000 | 0.0000 |
| LOLO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | loss_1.00 | 180 | 90 | - | - | - | - | 0.0056 | 0.0082 | 0.9474 | 1.0000 |
| LOLO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | loss_1.00 | 180 | 90 | - | - | - | - | 0.0111 | 0.0111 | 0.9474 | 1.0000 |
| LOLO | classification | Logistic Regression | logistic_clf | loss_1.00 | 180 | 90 | - | - | - | - | 0.0111 | 0.0116 | 0.9474 | 1.0000 |
| LOLO | classification | Random Forest Classifier | rf_clf | loss_1.00 | 180 | 90 | - | - | - | - | 0.0065 | 0.0111 | 0.9474 | 1.0000 |
| LOLO | classification | HistGradientBoosting (sklearn) | lgbm_clf | loss_1.00 | 180 | 90 | - | - | - | - | 0.0107 | 0.0112 | 0.9474 | 1.0000 |
| LORO | regression | Physics SFR | physics_sfr | res_10pct | 180 | 90 | - | 0.0936 | 0.1161 | 0.7086 | - | - | - | - |
| LORO | regression | Ridge | linear | res_10pct | 180 | 90 | 0.0100 | 0.0030 | 0.0040 | 0.9997 | - | - | - | - |
| LORO | regression | Poly Swing Surrogate | analytical | res_10pct | 180 | 90 | - | 0.0033 | 0.0046 | 0.9995 | - | - | - | - |
| LORO | regression | Gradient Boosting (GBDT) | gbdt | res_10pct | 180 | 90 | - | 0.0069 | 0.0095 | 0.9980 | - | - | - | - |
| LORO | regression | GBDT (HGB) | lgbm | res_10pct | 180 | 90 | - | 0.0091 | 0.0128 | 0.9965 | - | - | - | - |
| LORO | regression | Random Forest | rf | res_10pct | 180 | 90 | - | 0.0074 | 0.0098 | 0.9979 | - | - | - | - |
| LORO | regression | MLP | mlp | res_10pct | 180 | 90 | - | 0.0100 | 0.0127 | 0.9965 | - | - | - | - |
| LORO | regression | Decision Tree | dt | res_10pct | 180 | 90 | - | 0.0096 | 0.0133 | 0.9962 | - | - | - | - |
| LORO | regression | SVR | svr | res_10pct | 180 | 90 | - | 0.0042 | 0.0078 | 0.9987 | - | - | - | - |
| LORO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | res_10pct | 180 | 90 | 0.0100 | - | - | - | 0.0113 | 0.0321 | 0.9901 | 0.0000 |
| LORO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | res_10pct | 180 | 90 | 0.0100 | - | - | - | 0.0292 | 0.0310 | 0.9697 | 0.0000 |
| LORO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | res_10pct | 180 | 90 | - | - | - | - | 0.0153 | 0.0335 | 0.9703 | 1.0000 |
| LORO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | res_10pct | 180 | 90 | - | - | - | - | 0.0333 | 0.0333 | 0.9703 | 1.0000 |
| LORO | classification | Logistic Regression | logistic_clf | res_10pct | 180 | 90 | - | - | - | - | 0.0231 | 0.0259 | 0.9804 | 1.0000 |
| LORO | classification | Random Forest Classifier | rf_clf | res_10pct | 180 | 90 | - | - | - | - | 0.0205 | 0.0259 | 0.9703 | 1.0000 |
| LORO | classification | HistGradientBoosting (sklearn) | lgbm_clf | res_10pct | 180 | 90 | - | - | - | - | 0.0333 | 0.0331 | 0.9703 | 1.0000 |
| LORO | regression | Physics SFR | physics_sfr | res_20pct | 180 | 90 | - | 0.1072 | 0.1321 | 0.7004 | - | - | - | - |
| LORO | regression | Ridge | linear | res_20pct | 180 | 90 | 0.1000 | 0.0026 | 0.0039 | 0.9997 | - | - | - | - |
| LORO | regression | Poly Swing Surrogate | analytical | res_20pct | 180 | 90 | - | 0.0036 | 0.0047 | 0.9996 | - | - | - | - |
| LORO | regression | Gradient Boosting (GBDT) | gbdt | res_20pct | 180 | 90 | - | 0.0075 | 0.0119 | 0.9976 | - | - | - | - |
| LORO | regression | GBDT (HGB) | lgbm | res_20pct | 180 | 90 | - | 0.0102 | 0.0183 | 0.9942 | - | - | - | - |
| LORO | regression | Random Forest | rf | res_20pct | 180 | 90 | - | 0.0082 | 0.0124 | 0.9974 | - | - | - | - |
| LORO | regression | MLP | mlp | res_20pct | 180 | 90 | - | 0.0048 | 0.0063 | 0.9993 | - | - | - | - |
| LORO | regression | Decision Tree | dt | res_20pct | 180 | 90 | - | 0.0116 | 0.0179 | 0.9945 | - | - | - | - |
| LORO | regression | SVR | svr | res_20pct | 180 | 90 | - | 0.0033 | 0.0060 | 0.9994 | - | - | - | - |
| LORO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | res_20pct | 180 | 90 | 0.1000 | - | - | - | 0.0054 | 0.0247 | 1.0000 | 0.0000 |
| LORO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | res_20pct | 180 | 90 | 0.1000 | - | - | - | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| LORO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | res_20pct | 180 | 90 | - | - | - | - | 0.0072 | 0.0299 | 1.0000 | 0.0000 |
| LORO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | res_20pct | 180 | 90 | - | - | - | - | 0.0029 | 0.0121 | 1.0000 | 0.0000 |
| LORO | classification | Logistic Regression | logistic_clf | res_20pct | 180 | 90 | - | - | - | - | 0.0030 | 0.0139 | 1.0000 | 0.0000 |
| LORO | classification | Random Forest Classifier | rf_clf | res_20pct | 180 | 90 | - | - | - | - | 0.0029 | 0.0151 | 1.0000 | 0.0000 |
| LORO | classification | HistGradientBoosting (sklearn) | lgbm_clf | res_20pct | 180 | 90 | - | - | - | - | 0.0008 | 0.0035 | 1.0000 | 0.0000 |
| LORO | regression | Physics SFR | physics_sfr | res_30pct | 180 | 90 | - | 0.1277 | 0.1560 | 0.6772 | - | - | - | - |
| LORO | regression | Ridge | linear | res_30pct | 180 | 90 | 0.0100 | 0.0042 | 0.0059 | 0.9995 | - | - | - | - |
| LORO | regression | Poly Swing Surrogate | analytical | res_30pct | 180 | 90 | - | 0.0043 | 0.0064 | 0.9995 | - | - | - | - |
| LORO | regression | Gradient Boosting (GBDT) | gbdt | res_30pct | 180 | 90 | - | 0.0119 | 0.0248 | 0.9919 | - | - | - | - |
| LORO | regression | GBDT (HGB) | lgbm | res_30pct | 180 | 90 | - | 0.0171 | 0.0366 | 0.9823 | - | - | - | - |
| LORO | regression | Random Forest | rf | res_30pct | 180 | 90 | - | 0.0146 | 0.0309 | 0.9874 | - | - | - | - |
| LORO | regression | MLP | mlp | res_30pct | 180 | 90 | - | 0.0122 | 0.0264 | 0.9908 | - | - | - | - |
| LORO | regression | Decision Tree | dt | res_30pct | 180 | 90 | - | 0.0153 | 0.0282 | 0.9895 | - | - | - | - |
| LORO | regression | SVR | svr | res_30pct | 180 | 90 | - | 0.0204 | 0.0525 | 0.9634 | - | - | - | - |
| LORO | classification | Calibrated Ridge (Platt) | calibrated_ridge_platt | res_30pct | 180 | 90 | 0.0100 | - | - | - | 0.0157 | 0.0332 | 0.9697 | 2.0000 |
| LORO | classification | Calibrated Ridge (Isotonic) | calibrated_ridge_iso | res_30pct | 180 | 90 | 0.0100 | - | - | - | 0.0152 | 0.0179 | 0.9697 | 2.0000 |
| LORO | classification | Calibrated GBDT (Platt) | calibrated_gb_platt | res_30pct | 180 | 90 | - | - | - | - | 0.0130 | 0.0287 | 0.9697 | 2.0000 |
| LORO | classification | Calibrated GBDT (Isotonic) | calibrated_gb_iso | res_30pct | 180 | 90 | - | - | - | - | 0.0181 | 0.0189 | 0.9697 | 2.0000 |
| LORO | classification | Logistic Regression | logistic_clf | res_30pct | 180 | 90 | - | - | - | - | 0.0517 | 0.0591 | 0.9275 | 5.0000 |
| LORO | classification | Random Forest Classifier | rf_clf | res_30pct | 180 | 90 | - | - | - | - | 0.0196 | 0.0244 | 0.9697 | 2.0000 |
| LORO | classification | HistGradientBoosting (sklearn) | lgbm_clf | res_30pct | 180 | 90 | - | - | - | - | 0.0222 | 0.0223 | 0.9697 | 2.0000 |