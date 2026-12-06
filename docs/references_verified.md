# DOI-Verified Bibliography & Reference Registry

- **Machine-Readable Registry**: [references_verified.json](file:///Users/akshat/Desktop/btp-early-pmu-fsa/docs/references_verified.json)
- **Verification Source**: Stage 0 independent publisher/standards verification (`ref-verifier`, board post `#38`; summarized in [stage0_verification.md](file:///Users/akshat/Desktop/btp-early-pmu-fsa/reports/stage0_verification.md))
- **Active Verified Entries**: **32** (`23` retained/corrected from original `[1]`–`[24]` + `9` added verified core references; `0` fabricated papers)
- **Dropped Entry**: **1** (`[17]` Sarajčev et al., 2021 — documented below)

---

## 1. Critical Audit Corrections Applied

1. **`[10]` (Missing Authors Restored)**: Added verified authors **M. J. Jiménez-Navarro, J. M. Riquelme-Domínguez, M. Carranza-García, and F. M. González-Longatt** (*Neurocomputing*, vol. 626, Art. no. 129583, Apr. 2025, doi: `10.1016/j.neucom.2025.129583`).
2. **`[11]` (Missing Authors & Volume Restored)**: Added verified authors **F. Boronuosi, S. Azad, M.-T. Ameli, and M. R. Shadi** (*Results Eng.*, vol. 27, Art. no. 106585, Sep. 2025, doi: `10.1016/j.rineng.2025.106585`).
3. **`[16]` (Retained & Verified REAL)**: **M. Shamseldein**, *"DSA-SafetyBench: A safety-aware benchmark for artificial-intelligence-based dynamic security assessment in energy systems,"* *Energy AI*, vol. 25, Art. no. 100811, Jun. 2026, doi: `10.1016/j.egyai.2026.100811` — verified directly against publisher records, explicitly rebutting the Stage 0 brief's search miss.
4. **`[18]` (Hallucinated Author Fixed)**: Replaced false `"A. Brown et al."` with verified authors **A. B. Kilembe, R. I. Hamilton, and P. N. Papadopoulos** (*Int. J. Electr. Power Energy Syst.*, vol. 170, Art. no. 110885, Sep. 2025, doi: `10.1016/j.ijepes.2025.110885`).
5. **`[21]` (Title/Year Conflation Fixed)**: Corrected Platt chapter to *Advances in Large-Margin Classifiers*, A. J. Smola et al., Eds., MIT Press, **2000**, pp. 61–74 (*"Probabilities for SV machines"*, ISBN `978-0-262-19448-8`).
6. **`[17]` (Dropped from Paper Bibliography)**: **P. Sarajčev, A. Kunac, G. Petrović, and M. Despalatović** (Feb. 2021, Zenodo, doi: `10.5281/zenodo.4521886`) is a real short-circuit transient stability assessment (TSA) dataset rather than a frequency-nadir dataset and was never individually cited in the paper text; removed from the active paper bibliography.
7. **CERC IEGC 2023 Exact Provisions (D17)**:
   - **Reg. 30(1)–(2)**: Nominal frequency `50.000 Hz`, normal allowable band `49.900–50.050 Hz`.
   - **Reg. 29(12)**: Default Stage-1 UFLS setting is **`49.40 Hz`** (Stages 2–4: `49.20`, `49.00`, `48.80 Hz`).
   - **Reg. 29(12), Note 2 (verbatim)**: *"Pumped storage hydro plants operating in pumping mode or ESS operating in charging mode shall be automatically disconnected before the first stage of UFR."*
   - **49.50 Hz threshold (corrected attribution)**: the final IEGC 2023 does not fix a nadir margin; Reg. 30 makes NLDC responsible for the minimum inertia that keeps the reference-contingency nadir above UFLS. The 0.1 Hz margin (nadir at or above 49.5 Hz with Stage-1 at 49.4 Hz) is from CERC's 2022 draft IEGC Explanatory Memorandum; an earlier version of this file wrongly labelled that text as verbatim Annexure-2. Reg. 30 band, Reg. 29(12) stages and Note 2 cross-checked against the IIT Kanpur CER IEGC-2023 training deck (https://cer.iitk.ac.in/assets/downloads/CBP/presentation/Day2/IEGC_2023.pdf); the CERC and e-Gazette servers were unreachable on 2026-12-06.

---

## 2. Complete Active Verified Bibliography (IEEE Style)

### 2.1 Retained & Corrected References (from Original `[1]`–`[24]`, Excluding Dropped `[17]`)

1. **[1] (`kundur1994`)**: P. Kundur, *Power System Stability and Control*. New York, NY, USA: McGraw-Hill, 1994, ISBN `978-0-07-035958-1`.
2. **[2] (`pai1989`)**: M. A. Pai, *Energy Function Analysis for Power System Stability*. Boston, MA, USA: Kluwer Academic Publishers, 1989, ISBN `978-0-7923-9035-3`.
3. **[3] (`athay1979`)**: T. Athay, R. Podmore, and S. Virmani, "A practical method for the direct analysis of transient stability," *IEEE Trans. Power App. Syst.*, vol. PAS-98, no. 2, pp. 573–584, Mar./Apr. 1979, doi: `10.1109/TPAS.1979.319407`.
4. **[4] (`ieee_c37_118_1_2011`)**: *IEEE Standard for Synchrophasor Measurements for Power Systems*, IEEE Std C37.118.1-2011, Dec. 2011, doi: `10.1109/IEEESTD.2011.6111219`. *(Amended by C37.118.1a-2014, doi: `10.1109/IEEESTD.2014.6830177`; superseded by IEC/IEEE 60255-118-1-2018.)*
5. **[5] (`ieee_c37_118_2_2024`)**: *IEEE Standard for Synchrophasor Data Transfer for Power Systems*, IEEE Std C37.118.2-2024, Dec. 2024, doi: `10.1109/IEEESTD.2024.10794635`.
6. **[6] (`cerc_iegc_2023`)**: Central Electricity Regulatory Commission (CERC), *Central Electricity Regulatory Commission (Indian Electricity Grid Code) Regulations, 2023*, Notification No. `L-1/265/2022/CERC`, New Delhi, India, May 29, 2023 (effective Oct. 1, 2023).
7. **[7] (`zhang2022csee`)**: Y. Zhang, Q. Guo, Y. Zhou, and H. Sun, "Online frequency security assessment based on analytical model considering limiting modules," *CSEE J. Power Energy Syst.*, vol. 8, no. 5, pp. 1363–1372, Sep. 2022, doi: `10.17775/CSEEJPES.2020.05350`.
8. **[8] (`li2022ijepes`)**: H. Li, C. Li, and Y. Liu, "Machine learning-based frequency security early warning considering uncertainty of renewable generation," *Int. J. Electr. Power Energy Syst.*, vol. 134, Art. no. 107403, Jan. 2022, doi: `10.1016/j.ijepes.2021.107403`.
9. **[9] (`wang2021iet`)**: C. Wang, B. Li, C. Liu, and P. Li, "Convolutional neural network-based power system frequency security assessment," *IET Energy Syst. Integr.*, vol. 3, no. 3, pp. 250–262, Sep. 2021, doi: `10.1049/esi2.12021`.
10. **[10] (`jimenez2025neurocomputing`)**: M. J. Jiménez-Navarro, J. M. Riquelme-Domínguez, M. Carranza-García, and F. M. González-Longatt, "A real-time machine learning-based methodology for short-term frequency nadir prediction in low-inertia power systems," *Neurocomputing*, vol. 626, Art. no. 129583, Apr. 2025, doi: `10.1016/j.neucom.2025.129583`.
11. **[11] (`boronuosi2025rineng`)**: F. Boronuosi, S. Azad, M.-T. Ameli, and M. R. Shadi, "Dynamic security assessment of power systems using a deep learning and GAIN-based approach for addressing missing data," *Results Eng.*, vol. 27, Art. no. 106585, Sep. 2025, doi: `10.1016/j.rineng.2025.106585`.
12. **[12] (`paldino2026ijepes`)**: G. M. Paldino, R. Petit, S. Iuliano, A. Vaccaro, and G. Bontempi, "Topology-aware feature engineering for data-driven Dynamic Security Assessment using electricity market data," *Int. J. Electr. Power Energy Syst.*, vol. 177, Art. no. 111865, Apr. 2026, doi: `10.1016/j.ijepes.2026.111865`.
13. **[13] (`he2026segan`)**: W. He, X.-P. Pan, J.-P. Guo, X.-R. Sun, and P. Zhou, "Frequency stability assessment under partial observability: A mixed Gramian Angular Field and ConvNeXt approach," *Sustain. Energy Grids Netw.*, vol. 46, Art. no. 102272, Apr. 2026, doi: `10.1016/j.segan.2026.102272`.
14. **[14] (`aygul2026knosys`)**: K. Aygul, N. Aksoy, F. Kucuktezcan, and I. Genc, "From black box to decision support: An interpretable clustering-based ensemble for dynamic security assessment in modern power systems," *Knowledge-Based Systems*, vol. 338, Art. no. 115490, Apr. 2026, doi: `10.1016/j.knosys.2026.115490`.
15. **[15] (`wu2026ijepes`)**: J. Wu, J. Li, F. Shi, L. Li, and Z. Zhang, "Data-driven integrated method for frequency security assessment and control in power systems," *Int. J. Electr. Power Energy Syst.*, vol. 176, Art. no. 111687, Mar. 2026, doi: `10.1016/j.ijepes.2026.111687`.
16. **[16] (`shamseldein2026dsasafetybench`)**: M. Shamseldein, "DSA-SafetyBench: A safety-aware benchmark for artificial-intelligence-based dynamic security assessment in energy systems," *Energy AI*, vol. 25, Art. no. 100811, Jun. 2026, doi: `10.1016/j.egyai.2026.100811`.
17. **[18] (`kilembe2025shap`)**: A. B. Kilembe, R. I. Hamilton, and P. N. Papadopoulos, "Explainable machine learning: A SHAP value-based approach to locational frequency stability," *Int. J. Electr. Power Energy Syst.*, vol. 170, Art. no. 110885, Sep. 2025, doi: `10.1016/j.ijepes.2025.110885`.
18. **[19] (`breiman2001rf`)**: L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: `10.1023/A:1010933404324`.
19. **[20] (`friedman2001gbm`)**: J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Ann. Statist.*, vol. 29, no. 5, pp. 1189–1232, Oct. 2001, doi: `10.1214/aos/1013203451`.
20. **[21] (`platt2000sv`)**: J. C. Platt, "Probabilities for SV machines," in *Advances in Large-Margin Classifiers*, A. J. Smola et al., Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74, ISBN `978-0-262-19448-8`.
21. **[22] (`zadrozny2002kdd`)**: B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in *Proc. 8th ACM SIGKDD Int. Conf. Knowl. Discov. Data Mining*, Edmonton, AB, Canada, Jul. 2002, pp. 694–699, doi: `10.1145/775047.775151`.
22. **[23] (`niculescu2005icml`)**: A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd Int. Conf. Mach. Learn. (ICML)*, Bonn, Germany, Aug. 2005, pp. 625–632, doi: `10.1145/1102351.1102430`.
23. **[24] (`brier1950mwr`)**: G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, Jan. 1950, doi: `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`.

### 2.2 Added Verified Core References (`[M1]`–`[M9]`, Resolving D20 & Supporting Tasks 3, 5.1, 6)

24. **[M1] (`anderson1990sfr`)**: P. M. Anderson and M. Mirheydar, "A low-order system frequency response model," *IEEE Trans. Power Syst.*, vol. 5, no. 3, pp. 720–729, Aug. 1990, doi: `10.1109/59.65898`.
25. **[M2] (`milano2017freqdivider`)**: F. Milano and Á. Ortega, "Frequency divider," *IEEE Trans. Power Syst.*, vol. 32, no. 2, pp. 1493–1501, Mar. 2017, doi: `10.1109/TPWRS.2016.2569563`.
26. **[M3] (`liu2020analytical`)**: L. Liu, W. Li, Y. Ba, J. Shen, C. Jin, and K. Wen, "An analytical model for frequency nadir prediction following a major disturbance," *IEEE Trans. Power Syst.*, vol. 35, no. 4, pp. 2527–2536, Jul. 2020, doi: `10.1109/TPWRS.2019.2963706`.
27. **[M4] (`lekshmi2024nadir`)**: Dhanuja Lekshmi J., Z. H. Rather, and B. C. Pal, "Online estimation of disturbance size and frequency nadir prediction in renewable energy integrated power systems," *IEEE Trans. Power Syst.*, vol. 39, no. 1, pp. 1126–1137, Jan. 2024, doi: `10.1109/TPWRS.2023.3267744`.
28. **[M5] (`liu2022kpec`)**: X. Liu, J. Xie, X. Fang, H. Yuan, B. Wang, H. Wu, and J. Tan, "A comparison of machine learning methods for frequency nadir estimation in power systems," in *Proc. IEEE Kansas Power Energy Conf. (KPEC)*, Manhattan, KS, USA, Apr. 2022, pp. 1–5, doi: `10.1109/KPEC54747.2022.9814724`. *(NREL/CP-6A40-82116; OSTI ID 1868052.)*
29. **[M7a] (`lei2018conformal`)**: J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," *J. Amer. Statist. Assoc.*, vol. 113, no. 523, pp. 1094–1111, Jul. 2018, doi: `10.1080/01621459.2017.1307116`.
30. **[M7b] (`romano2019cqr`)**: Y. Romano, E. Patterson, and E. J. Candès, "Conformalized quantile regression," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, pp. 3543–3553, Dec. 2019 (`arXiv:1905.03222`).
31. **[M8] (`holm1979stepdown`)**: S. Holm, "A simple sequentially rejective multiple test procedure," *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979, JSTOR stable URL: `https://www.jstor.org/stable/4615733` (no DOI is registered; `10.2307/4615733` returns 404).
32. **[M9] (`iec_ieee_60255_118_1_2018`)**: *IEEE/IEC International Standard—Measuring Relays and Protection Equipment—Part 118-1: Synchrophasor for Power Systems—Measurements*, IEC/IEEE 60255-118-1-2018, Dec. 2018, doi: `10.1109/IEEESTD.2018.8577045`.

---

## 3. Dropped Reference Record

| Legacy Ref | Authors & Title | Identifier | Drop Reason |
|---|---|---|---|
| `[17]` | P. Sarajčev, A. Kunac, G. Petrović, and M. Despalatović, "Power System Transient Stability Assessment Simulations Dataset - IEEE New England 39-bus test case," Zenodo, Feb. 2021 | `10.5281/zenodo.4521886` | Real Zenodo short-circuit TSA dataset rather than a frequency-nadir dataset; never individually cited in paper body text. |
