| ablation | description | n_features | id_mae | id_rmse | id_r2 | id_f1 | id_brier | id_ece | id_fnr_insecure | ood_mae | ood_f1 | ood_ece | ood_fnr_insecure | delta_id_mae_vs_50fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_14 | All 14 Canonical PMU Features (50 fps, 39-bus) | 14 | 0.0078 | 0.0103 | 0.9983 | 0.9767 | 0.0165 | 0.0356 | 0.0323 | 0.0201 | 0.9854 | 0.0288 | 0.0217 | - |
| freq_only | Aggregate Frequency Deviation Only (3 features) | 3 | 0.0091 | 0.0118 | 0.9978 | 0.9767 | 0.0170 | 0.0315 | 0.0323 | 0.0181 | 0.9831 | 0.0249 | 0.0253 | - |
| freq_plus_rocof | Frequency + First-Order ROCOF (7 features) | 7 | 0.0089 | 0.0126 | 0.9975 | 1.0000 | 0.0158 | 0.0508 | 0.0000 | 0.0203 | 0.9831 | 0.0259 | 0.0253 | - |
| no_spatial_angle | Temporal Frequency + ROCOF + Curvature, No Spatial/Angle (9 features) | 9 | 0.0093 | 0.0129 | 0.9974 | 1.0000 | 0.0158 | 0.0505 | 0.0000 | 0.0188 | 0.9902 | 0.0308 | 0.0144 | - |
| spatial_angle_only | Multi-Area Spatial Dispersion & Phase Angles Only (5 features) | 5 | 0.0298 | 0.0424 | 0.9716 | 0.9302 | 0.0434 | 0.0599 | 0.0645 | 0.0441 | 0.9728 | 0.0220 | 0.0181 | - |
| no_rocof | Drop First-Order ROCOF Family (10 features) | 10 | 0.0084 | 0.0124 | 0.9976 | 1.0000 | 0.0144 | 0.0485 | 0.0000 | 0.0203 | 0.9831 | 0.0301 | 0.0253 | - |
| no_freq_level | Drop Aggregate Frequency Level & Integral Family (11 features) | 11 | 0.0134 | 0.0161 | 0.9959 | 0.9767 | 0.0185 | 0.0350 | 0.0323 | 0.0258 | 0.9685 | 0.0248 | 0.0361 | - |
| no_curvature | Drop Second-Order Curvature Family (12 features) | 12 | 0.0092 | 0.0137 | 0.9970 | 0.9767 | 0.0176 | 0.0312 | 0.0323 | 0.0222 | 0.9831 | 0.0288 | 0.0253 | - |
| partial_13bus_pmu | Partial Spatial Observability (13/39 PMU Buses, 33.3%) | 14 | 0.0102 | 0.0155 | 0.9962 | 1.0000 | 0.0167 | 0.0520 | 0.0000 | 0.0221 | 0.9854 | 0.0352 | 0.0217 | - |
| fps_25_vs_50 | Reduced PMU Reporting Rate (25 frames/s vs 50 frames/s baseline) | 14 | 0.0080 | 0.0105 | 0.9983 | 0.9767 | 0.0168 | 0.0362 | 0.0323 | 0.0198 | 0.9831 | 0.0339 | 0.0253 | 0.0002 |