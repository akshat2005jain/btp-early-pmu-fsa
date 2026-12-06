| ablation | description | n_features | id_mae | id_rmse | id_r2 | id_f1 | id_brier | id_ece | id_fnr_insecure | ood_mae | ood_f1 | ood_ece | ood_fnr_insecure | delta_id_mae_vs_50fps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_14 | All 14 Canonical PMU Features (50 fps, 39-bus) | 14 | 0.0090 | 0.0134 | 0.9972 | 0.9767 | 0.0171 | 0.0305 | 0.0323 | 0.0246 | 0.9915 | 0.0308 | 0.0066 | - |
| freq_only | Aggregate Frequency Deviation Only (3 features) | 3 | 0.0093 | 0.0127 | 0.9974 | 0.9767 | 0.0174 | 0.0310 | 0.0323 | 0.0196 | 0.9887 | 0.0302 | 0.0066 | - |
| freq_plus_rocof | Frequency + First-Order ROCOF (7 features) | 7 | 0.0089 | 0.0128 | 0.9974 | 1.0000 | 0.0162 | 0.0510 | 0.0000 | 0.0232 | 0.9887 | 0.0307 | 0.0066 | - |
| no_spatial_angle | Temporal Frequency + ROCOF + Curvature, No Spatial/Angle (9 features) | 9 | 0.0094 | 0.0140 | 0.9969 | 1.0000 | 0.0157 | 0.0505 | 0.0000 | 0.0221 | 0.9944 | 0.0337 | 0.0033 | - |
| spatial_angle_only | Multi-Area Spatial Dispersion & Phase Angles Only (5 features) | 5 | 0.0312 | 0.0443 | 0.9688 | 0.9302 | 0.0448 | 0.0347 | 0.0645 | 0.0510 | 0.9518 | 0.0181 | 0.0264 | - |
| no_rocof | Drop First-Order ROCOF Family (10 features) | 10 | 0.0086 | 0.0137 | 0.9970 | 1.0000 | 0.0145 | 0.0486 | 0.0000 | 0.0213 | 0.9887 | 0.0297 | 0.0066 | - |
| no_freq_level | Drop Aggregate Frequency Level & Integral Family (11 features) | 11 | 0.0144 | 0.0181 | 0.9948 | 0.9767 | 0.0186 | 0.0354 | 0.0323 | 0.0308 | 0.9688 | 0.0181 | 0.0165 | - |
| no_curvature | Drop Second-Order Curvature Family (12 features) | 12 | 0.0099 | 0.0150 | 0.9965 | 0.9767 | 0.0175 | 0.0316 | 0.0323 | 0.0243 | 0.9887 | 0.0295 | 0.0066 | - |
| partial_13bus_pmu | Partial Spatial Observability (13/39 PMU Buses, 33.3%) | 14 | 0.0111 | 0.0179 | 0.9949 | 1.0000 | 0.0162 | 0.0514 | 0.0000 | 0.0243 | 0.9858 | 0.0285 | 0.0066 | - |
| fps_25_vs_50 | Reduced PMU Reporting Rate (25 frames/s vs 50 frames/s baseline) | 14 | 0.0093 | 0.0135 | 0.9971 | 0.9767 | 0.0166 | 0.0361 | 0.0323 | 0.0243 | 0.9888 | 0.0287 | 0.0099 | 0.0003 |