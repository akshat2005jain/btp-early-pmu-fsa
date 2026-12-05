| Index | Feature | Group | Unit | Definition |
| --- | --- | --- | --- | --- |
| 1 | rocof_init | ROCOF Kinematics | Hz/s | Initial post-disturbance wide-area PMU ROCOF over [t0, min(t0 + 0.10, t_end)] [OLS_slope(t, f_sys_pmu) over [t0, min(t0 + 0.10, t_end)]] |
| 2 | rocof_peak_neg | ROCOF Kinematics | Hz/s | Most negative causal 5-point wide-area PMU ROCOF within [t0, t0 + T_obs] [min_{t in W} rocof_sys_pmu(t)] |
| 3 | rocof_end | ROCOF Kinematics | Hz/s | Causal 5-point wide-area PMU ROCOF at window end t0 + T_obs [rocof_sys_pmu(t0 + T_obs)] |
| 4 | rocof_mean | ROCOF Kinematics | Hz/s | Noise-resilient window-wide OLS frequency slope over [t0, t0 + T_obs] [OLS_slope(t, f_sys_pmu) over [t0, t0 + T_obs]] |
| 5 | freq_drop_end | Aggregate Frequency Excursion | Hz | Wide-area PMU frequency change from disturbance onset to window end [f_sys_pmu(t0 + T_obs) - f_sys_pmu(t0)] |
| 6 | freq_drop_max | Aggregate Frequency Excursion | Hz | Worst wide-area PMU frequency excursion below nominal within [t0, t0 + T_obs] [min_{t in W} f_sys_pmu(t) - f_nominal] |
| 7 | freq_dev_integral | Aggregate Frequency Excursion | Hz*s | Cumulative trapezoidal integral of wide-area PMU frequency deviation [int_{t0}^{t0 + T_obs} (f_sys_pmu(t) - f_nominal) dt] |
| 8 | bus_drop_worst | Spatial & Inter-Area Dispersion | Hz | Worst localized PMU bus frequency excursion relative to nominal across observed buses [nanmin_{t in W, b in B_obs} (f_bus(t, b) - f_nominal)] |
| 9 | area_freq_spread_max | Spatial & Inter-Area Dispersion | Hz | Peak pairwise inter-area mean frequency separation over [t0, t0 + T_obs] [max_{t in W} max_{a, b in {1,2,3}} |mean_Area_a(t) - mean_Area_b(t)|] |
| 10 | bus_freq_std_mean | Spatial & Inter-Area Dispersion | Hz | Window-mean spatial standard deviation of observed PMU bus frequencies [mean_{t in W} nanstd_{b in B_obs} f_bus(t, b)] |
| 11 | angle_divergence_max | Spatial & Inter-Area Dispersion | deg | Peak wrap-safe pairwise dynamic bus voltage phase-angle span relative to t0 [max_{t in W} max_{a, b in B_obs} |wrap_180((theta_a(t)-theta_a(0)) - (theta_b(t)-theta_b(0)))|] |
| 12 | tie_line_angle_excursion | Spatial & Inter-Area Dispersion | deg | Peak wrap-safe dynamic phase-angle swing across primary inter-area tie-lines [(4,5), (1,39), (16,17)] [max_{t in W} max_{(a,b) in Ties} |wrap_180((theta_a(t)-theta_b(t)) - (theta_a(0)-theta_b(0)))|] |
| 13 | freq_curvature_init | Second-Order Curvature | Hz/s^2 | Initial frequency second derivative d^2f/dt^2 (governor/inertial deceleration curvature) over [t0, min(t0 + 0.20, t_end)] [OLS_slope(tau, rocof_sys_pmu) over [t0, min(t0 + 0.20, t_end)]] |
| 14 | freq_curvature_mean | Second-Order Curvature | Hz/s^2 | Full-window mean frequency second derivative d^2f/dt^2 over [t0, t0 + T_obs] [OLS_slope(tau, rocof_sys_pmu) over [t0, t0 + T_obs]] |