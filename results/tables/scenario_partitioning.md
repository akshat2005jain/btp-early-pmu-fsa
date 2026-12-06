| Partition | Regime | Operating Regime Description | N_Scenarios | Share_Pct | Secure_Count | Insecure_Count | Secure_Rate | Mean_Nadir_Hz | Min_Nadir_Hz | Mean_Lead_Time_1s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | id | ID Train (RES <= 30%, Load 0.90-1.10x) | 148 | 19.7300 | 71 | 77 | 0.4797 | 49.4610 | 48.7016 | 1.2759 |
| val | id | ID Validation (RES <= 30%, Load 0.90-1.10x) | 70 | 9.3300 | 34 | 36 | 0.4857 | 49.4392 | 48.7358 | 1.2727 |
| test | id | ID Held-Out Test (RES <= 30%, Load 0.90-1.10x) | 52 | 6.9300 | 21 | 31 | 0.4038 | 49.4269 | 48.8165 | 1.2964 |
| ood_test | ood_res | OOD-RES (RES 40-50%, Load 0.90-1.10x) | 180 | 24.0000 | 49 | 131 | 0.2722 | 49.2042 | 48.1983 | 1.3022 |
| ood_test | ood_load | OOD-Load (RES <= 30%, Load {0.70, 0.80}x) | 180 | 24.0000 | 109 | 71 | 0.6056 | 49.5439 | 48.7262 | 1.2852 |
| ood_test | ood_combined | OOD-Combined (RES 40-50%, Load {0.70, 0.80}x) | 120 | 16.0000 | 45 | 75 | 0.3750 | 49.3408 | 48.2096 | 1.3043 |
| ood_test (all) | all_ood | All OOD Test Combined | 480 | 64.0000 | 203 | 277 | 0.4229 | 49.3657 | 48.1983 | 1.2963 |
| total | all | Full Dataset Total | 750 | 100.0000 | 329 | 421 | 0.4387 | 49.3956 | 48.1983 | 1.2901 |