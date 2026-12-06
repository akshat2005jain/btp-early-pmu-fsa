| Task | Key | Display_Name | Role | Hyperparameters | Fit_Pool | Val_Primary_Metric | ID_Test_Primary_Metric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Regression | mean | Constant Mean Baseline | baseline_regressor | {} | train+val (N=218) | MAE=0.2319 | MAE=0.2104 |
| Regression | physics_sfr | Physics SFR (Closed-Form) | zero_fit_physics_baseline | {"D_nom_pu": 20.0, "H_nom_s": 324.7, "T_g_s": 4.2, "inv_R_nom_pu": 1530.0, "rocof_feature": "rocof_init", "zero_fit": true} | zero_fit (N=0) | MAE=0.1119 | MAE=0.1246 |
| Regression | analytical | Poly Swing Surrogate | baseline_regressor | {"alpha": 0.001} | train+val (N=218) | MAE=0.0034 | MAE=0.0041 |
| Regression | linear | Ridge Linear Regression | baseline_regressor | {"alpha": 0.0001} | train+val (N=218) | MAE=0.0032 | MAE=0.0031 |
| Regression | dt | Decision Tree (CART) | baseline_regressor | {"max_depth": 8, "min_samples_leaf": 1} | train+val (N=218) | MAE=0.0131 | MAE=0.0109 |
| Regression | rf | Random Forest | baseline_regressor | {"max_depth": null, "min_samples_leaf": 1, "n_estimators": 200} | train+val (N=218) | MAE=0.0102 | MAE=0.0089 |
| Regression | gbdt | Gradient Boosting (GBDT) | proposed_nonlinear_regressor | {"learning_rate": 0.05, "max_depth": 4, "n_estimators": 200} | train+val (N=218) | MAE=0.0097 | MAE=0.0081 |
| Regression | lgbm | HistGradientBoosting (sklearn) | baseline_regressor | {"backend": "sklearn_hist_gbdt", "learning_rate": 0.05, "max_depth": 6, "min_child_samples": 5, "n_estimators": 200, "num_leaves": 31} | train+val (N=218) | MAE=0.0142 | MAE=0.0086 |
| Regression | mlp | MLP Regressor | baseline_regressor | {"alpha": 0.01, "hidden_layer_sizes": [64, 64]} | train+val (N=218) | MAE=0.0031 | MAE=0.0026 |
| Regression | svr | SVR (RBF) | baseline_regressor | {"C": 10.0, "epsilon": 0.001, "gamma": "scale"} | train+val (N=218) | MAE=0.0109 | MAE=0.0040 |
| Classification | logistic_clf | Logistic Regression | baseline_classifier | {"C": 100.0, "class_weight": null} | train+val (N=218) | Brier=0.0078 | Brier=0.0219 |
| Classification | dt_clf | Decision Tree | baseline_classifier | {"max_depth": 3, "min_samples_leaf": 3} | train+val (N=218) | Brier=0.0063 | Brier=0.0192 |
| Classification | rf_clf | Random Forest | baseline_classifier | {"max_depth": 10, "min_samples_leaf": 2, "n_estimators": 200} | train+val (N=218) | Brier=0.0084 | Brier=0.0077 |
| Classification | gbdt_clf | Uncalibrated GBDT | baseline_classifier | {"learning_rate": 0.05, "max_depth": 3, "n_estimators": 100} | train+val (N=218) | Brier=0.0138 | Brier=0.0191 |
| Classification | lgbm_clf | HistGradientBoosting (sklearn) | baseline_classifier | {"backend": "sklearn_hist_gbdt", "learning_rate": 0.08, "max_depth": 5, "min_child_samples": 3, "n_estimators": 100, "num_leaves": 15} | train+val (N=218) | Brier=0.0143 | Brier=0.0106 |
| Classification | calibrated_gb_platt | Proposed Calibrated GBDT (Platt) | proposed_calibrated_classifier | {"conformal_method": "locally_weighted", "cv_folds": 5, "learning_rate": 0.05, "max_depth": 4, "method": "platt", "n_estimators": 200} | crossfit_cv5_refit_train_val | Brier=0.0065 | Brier=0.0170 |
| Classification | calibrated_gb_iso | Proposed Calibrated GBDT (Isotonic) | proposed_calibrated_classifier | {"conformal_method": "locally_weighted", "cv_folds": 5, "learning_rate": 0.05, "max_depth": 4, "method": "isotonic", "n_estimators": 200} | crossfit_cv5_refit_train_val | Brier=0.0143 | Brier=0.0209 |
| Classification | calibrated_ridge_platt | Calibrated Ridge (Platt) | calibrated_ridge_classifier | {"alpha": 0.0001, "conformal_method": "locally_weighted", "cv_folds": 5, "method": "platt"} | crossfit_cv5_refit_train_val | Brier=0.0049 | Brier=0.0070 |
| Classification | calibrated_ridge_iso | Calibrated Ridge (Isotonic) | calibrated_ridge_classifier | {"alpha": 0.0001, "conformal_method": "locally_weighted", "cv_folds": 5, "method": "isotonic"} | crossfit_cv5_refit_train_val | Brier=0.0049 | Brier=0.0000 |