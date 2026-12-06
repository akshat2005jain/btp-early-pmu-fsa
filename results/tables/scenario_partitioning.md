| Partition | Regime | Operating Regime Description | N_Scenarios | Share_Pct | Secure_Count | Insecure_Count | Secure_Rate | Mean_Nadir_Hz | Min_Nadir_Hz | Mean_Lead_Time_1s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | id | ID Train (RES <= 30%, Load 0.90-1.10x) | 148 | 19.7300 | 71 | 77 | 0.4797 | 49.4612 | 48.7187 | 1.2663 |
| val | id | ID Validation (RES <= 30%, Load 0.90-1.10x) | 70 | 9.3300 | 34 | 36 | 0.4857 | 49.4394 | 48.7358 | 1.2551 |
| test | id | ID Held-Out Test (RES <= 30%, Load 0.90-1.10x) | 52 | 6.9300 | 21 | 31 | 0.4038 | 49.4271 | 48.8165 | 1.2945 |
| ood_test | ood_res | OOD-RES (RES 40-50%, Load 0.90-1.10x) | 180 | 24.0000 | 49 | 131 | 0.2722 | 49.2047 | 48.2454 | 1.2972 |
| ood_test | ood_load | OOD-Load (RES <= 30%, Load {0.80, 1.20}x) | 180 | 24.0000 | 95 | 85 | 0.5278 | 49.4874 | 48.7262 | 1.2560 |
| ood_test | ood_combined | OOD-Combined (RES 40-50%, Load {0.80, 1.20}x) | 120 | 16.0000 | 33 | 87 | 0.2750 | 49.2586 | 48.2096 | 1.2863 |
| ood_test (all) | all_ood | All OOD Test Combined | 480 | 64.0000 | 177 | 303 | 0.3688 | 49.3242 | 48.2096 | 1.2790 |
| total | all | Full Dataset Total | 750 | 100.0000 | 303 | 447 | 0.4040 | 49.3691 | 48.2096 | 1.2753 |