| Parameter | Value | Source |
| --- | --- | --- |
| Nominal System Frequency (f0) | 50.0 Hz | CERC IEGC 2023 Reg. 30(1) / ieee39_data.py |
| Benchmark Network | IEEE 39-Bus, 10-Machine (New England) | Athay et al. (1979) |
| System MVA Base | 100.0 MVA | ieee39_data.py |
| Base Generation / Load (load_scale=1.0) | 6192.80 MW / 6150.10 MW | solve_power_flow() |
| Slack Bus | Bus 31 (Gen 2, V=0.982 pu, theta=0 deg) | GENERATOR_DATA |
| Bus 39 Equivalent (macro_intertie=False) | Regional plant H_39=42.0 s on 100 MVA base (H_tot=324.7 s) | configs/default_50hz.yaml / ieee39_data.py |
| Renewable Representation | Approach B: Co-located GFL inertia/damping/droop derating | renewables.py |
| Generator & Governor Model | Classical 2nd-order sync machine + 1st-order lag governor (5% droop, T_g=4.20 s, no reheat; 3 states/unit); GFL droop disabled | dynamic_engine.py / renewables.py |
| PMU Reporting Rate & ROCOF | 50 fps (dt=20 ms), area-weighted f_sys_pmu & causal 5-point backward OLS ROCOF | pmu_recorder.py |
| Contingency Security Floor | >= 49.50 Hz (0.10 Hz above 49.40 Hz Stage-1 UFLS; PSP/ESS disconnect prior to Stage-1 UFR) | CERC IEGC 2023 Reg. 29(12) & Note 2; 0.10 Hz margin from CERC 2022 draft IEGC Explanatory Memorandum |