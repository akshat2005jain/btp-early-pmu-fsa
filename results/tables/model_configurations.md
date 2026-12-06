| Task | Key | Display_Name | Role | Hyperparameters | Fit_Pool | Val_Primary_Metric | ID_Test_Primary_Metric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Regression | mean | Constant Mean Baseline | baseline_regressor | {} | train+val (N=218) | MAE=0.2321 | MAE=0.2106 |
| Regression | physics_sfr | Physics SFR (Closed-Form) | zero_fit_physics_baseline | {"D_nom_pu": 20.0, "H_nom_s": 324.7, "T_g_s": 4.2, "inv_R_nom_pu": 1530.0, "rocof_feature": "rocof_init", "zero_fit": true} | zero_fit (N=0) | MAE=0.1117 | MAE=0.1245 |
| Regression | analytical | Poly Swing Surrogate | baseline_regressor | {"alpha": 0.01} | train+val (N=218) | MAE=0.0037 | MAE=0.0042 |
| Regression | linear | Ridge Linear Regression | baseline_regressor | {"alpha": 0.0001} | train+val (N=218) | MAE=0.0036 | MAE=0.0030 |
| Regression | dt | Decision Tree (CART) | baseline_regressor | {"max_depth": 8, "min_samples_leaf": 3} | train+val (N=218) | MAE=0.0153 | MAE=0.0130 |
| Regression | rf | Random Forest | baseline_regressor | {"max_depth": null, "min_samples_leaf": 1, "n_estimators": 200} | train+val (N=218) | MAE=0.0108 | MAE=0.0087 |
| Regression | gbdt | Gradient Boosting (GBDT) | proposed_nonlinear_regressor | {"learning_rate": 0.08, "max_depth": 4, "n_estimators": 200} | train+val (N=218) | MAE=0.0093 | MAE=0.0079 |
| Regression | lgbm | HistGradientBoosting (sklearn) | baseline_regressor | {"backend": "sklearn_hist_gbdt", "learning_rate": 0.08, "max_depth": 6, "min_child_samples": 5, "n_estimators": 100, "num_leaves": 31} | train+val (N=218) | MAE=0.0140 | MAE=0.0090 |
| Regression | mlp | MLP Regressor | baseline_regressor | {"alpha": 0.01, "hidden_layer_sizes": [64, 64]} | train+val (N=218) | MAE=0.0033 | MAE=0.0032 |
| Regression | svr | SVR (RBF) | baseline_regressor | {"C": 10.0, "epsilon": 0.001, "gamma": "scale"} | train+val (N=218) | MAE=0.0108 | MAE=0.0040 |
| Classification | logistic_clf | Logistic Regression | baseline_classifier | {"C": 100.0, "class_weight": null} | train+val (N=218) | Brier=0.0078 | Brier=0.0219 |
| Classification | dt_clf | Decision Tree | baseline_classifier | {"max_depth": 3, "min_samples_leaf": 3} | train+val (N=218) | Brier=0.0063 | Brier=0.0192 |
| Classification | rf_clf | Random Forest | baseline_classifier | {"max_depth": 10, "min_samples_leaf": 2, "n_estimators": 200} | train+val (N=218) | Brier=0.0084 | Brier=0.0077 |
| Classification | gbdt_clf | Uncalibrated GBDT | baseline_classifier | {"learning_rate": 0.05, "max_depth": 3, "n_estimators": 100} | train+val (N=218) | Brier=0.0138 | Brier=0.0191 |
| Classification | lgbm_clf | HistGradientBoosting (sklearn) | baseline_classifier | {"backend": "sklearn_hist_gbdt", "learning_rate": 0.08, "max_depth": 5, "min_child_samples": 3, "n_estimators": 100, "num_leaves": 15} | train+val (N=218) | Brier=0.0143 | Brier=0.0106 |
| Classification | calibrated_gb_platt | Proposed Calibrated GBDT (Platt) | proposed_calibrated_classifier | {"conformal_method": "locally_weighted", "cv_folds": 5, "learning_rate": 0.08, "max_depth": 4, "method": "platt", "n_estimators": 200} | crossfit_cv5_refit_train_val | Brier=0.0058 | Brier=0.0156 |
| Classification | calibrated_gb_iso | Proposed Calibrated GBDT (Isotonic) | proposed_calibrated_classifier | {"conformal_method": "locally_weighted", "cv_folds": 5, "learning_rate": 0.08, "max_depth": 4, "method": "isotonic", "n_estimators": 200} | crossfit_cv5_refit_train_val | Brier=0.0036 | Brier=0.0145 |
| Classification | calibrated_ridge_platt | Calibrated Ridge (Platt) | calibrated_ridge_classifier | {"alpha": 0.0001, "conformal_method": "locally_weighted", "cv_folds": 5, "method": "platt"} | crossfit_cv5_refit_train_val | Brier=0.0048 | Brier=0.0069 |
| Classification | calibrated_ridge_iso | Calibrated Ridge (Isotonic) | calibrated_ridge_classifier | {"alpha": 0.0001, "conformal_method": "locally_weighted", "cv_folds": 5, "method": "isotonic"} | crossfit_cv5_refit_train_val | Brier=0.0047 | Brier=0.0000 |