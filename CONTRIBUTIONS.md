# Team Contributions & Authorship Statement

This project—*Early PMU-Based Prediction of Frequency Nadir and Security Status in Renewable-Integrated Multi-Area Power Systems Under Limited Observation* (`pmu_fsa`)—was carried out jointly by four final-year B.Tech Electrical Engineering students under the supervision of **Dr. Deepak Kumar Gupta**.

## Team Members & Subsystem Ownership

| Team Member | Role | Primary Technical Contributions |
|---|---|---|
| **Aditya Jha** | Power-System Modelling & Dynamic Simulation | IEEE 39-bus 50 Hz benchmark parameterization, Newton-Raphson AC power-flow initialization, Kron-reduced post-contingency generator disconnection physics, N-1 spinning-reserve ceiling & anti-windup implementation, and reserve-adequacy sweep analysis. |
| **Akshat Jain** | Pipeline Architecture, ML Calibration & Reproducibility | End-to-end `pmu_fsa` package architecture, two-stage probability calibration (Platt & PAVA Isotonic), locally-weighted split conformal prediction & CQR, validation-only safety thresholding, automated `pytest` verification suite, and single-source-of-truth documentation rendering. |
| **Arshdeep Singh** | PMU Emulation & Causal Feature Engineering | IEEE C37.118.1/.2 synchrophasor stream emulation, wrap-safe phase interpolation, area-weighted PMU-only frequency reconstruction, causal 5-point backward OLS ROCOF estimator, COI-vs-PMU gap analysis, and strict pre-nadir causal window slicing. |
| **Raj Bathla** | Operational Stress Testing, Statistics & Visualization | Grouped cross-validation (`LOGO`/`LOLO`/`LORO`), matched-noise vs. clean-mismatch PMU robustness trials, disturbance detection-delay and pre-event baseline sweeps, Holm–Bonferroni statistical testing, 6-stage desktop latency profiling, and figure/presentation synthesis. |
| **Dr. Deepak Kumar Gupta** | Faculty Mentor | Problem formulation guidance, regulatory framing (CERC IEGC 2023), physical validation of governor reserve-adequacy dynamics, critical methodology review, and manuscript supervision. |

## Note on Git Commit History

Collaborative design, coding, code review, and experimental analysis were shared across all four student authors through joint working sessions and shared branch development. Because feature work was consolidated into squashed milestone commits and merged through a single GitHub repository maintainer account (`akshat2005jain`) during final integration and scientific auditing, Git commit authorship metadata reflects merge/integration consolidation rather than individual contribution share. All four students contributed equitably to the software, experiments, and written deliverables.
