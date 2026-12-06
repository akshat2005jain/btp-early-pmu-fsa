# Final Verification Report — final-audit-fixes

Date: 2026-12-06. This report supersedes the older verification record. Artifacts were regenerated in the working tree before commit; every result in the four rendered documents flows from `results/summary.json` through templates and the renderer. Numeric evidence below is copied from commands executed during this round.

## 1. Changes verified

1. **CERC citation:** templates and verified-reference records cite IEGC 2023 Reg. 29(12) Stage-1 UFLS plus the nadir margin proposed in the draft explanatory memorandum; final Reg. 30 leaves the reference-contingency inertia requirement to NLDC. The earlier Annexure/Table attribution is removed.
2. **Offline PDF build:** the Chromium builder uses vendored marked.js and MathJax, with source URLs, versions and SHA-256 records in `docs/vendor/README.md`, and blocks network requests. `make pdfs` exposes the builder.
3. **Content provenance:** manifest and summary carry an LF-normalized source fingerprint and git dirty state. Git fields become `"unknown"` outside a checkout. The fingerprint identifies the producing source even when artifacts were generated before the commit.
4. **Rating-basis sensitivity:** shipped simulations use MVA nameplate limits; the reserve study compares these with power-factor-correct MW capability. The sensitivity tables and paper limitation are driven by the summary.
5. **Delay-augmented training:** calibrated Ridge (Platt, delay-augmented) is trained on delayed windows and reported in the paper, slides, guide, README and detection-delay figure.
6. **Cross-platform determinism:** feature and label quantization, including nadir/loss and time-label rounding, is implemented at production sites; scalar minimization uses the tighter tolerance. This round regenerated every artifact from that source.
7. **Significance wording:** the renderer's `:sig` format derives prose from the computed boolean flag; Ridge-versus-MLP/SVR wording and tests use that flag.
8. **Regression coverage:** provenance, validator mutations, quantization and rating-basis tests are included in the full suite.

## 2. Pipeline, documentation, PDF and test gates

Commands ran from the repository root with `.venv/Scripts/python.exe`; `PYTHONPATH=src` was set for renderer and pytest commands.

- `scripts/run_all.py --with-figures`: exit 0, ending `Full 50 Hz PMU-FSA pipeline completed successfully.` The run exported 17 PNG + 17 PDF figures and rendered 4 documents with 2333 placeholders.
- `scripts/render_docs.py`, then `scripts/render_docs.py --check`: exit 0, `PASS: all 4 rendered docs match summary.json byte-for-byte`.
- Mutation check: increased `regression.models.linear.test_mae_mhz` by 1.0 in a temporary replacement of the summary. `--check` exited 1 and reported all 4 documents out of sync. Restored the original bytes in a `finally` block; `--check` then exited 0. Backup and restored SHA-256 both equal `e2597d4753086981b68214811768ca07fa1c6dd7234579bbcb486d24e904fba3`.
- `scripts/build_pdfs.py`: exit 0; all three PDFs rebuilt with headless Chromium and the builder's network-blocking proxy. `pdftotext -enc UTF-8 -layout` supplied the text scan below. An initial extraction-read attempt used the tool's default encoding and raised a UnicodeDecodeError; explicitly selecting UTF-8 resolved the tooling error before the scan.
- PDF contact sheets of all pages were inspected for gross layout defects: paper 11 pages, slides 20 pages, guide 16 pages. No obvious clipping or missing sections was observed; this is a layout review, not a fresh line-by-line editorial audit.
- `-m pytest -q -p no:cacheprovider`: exit 0, **304 passed, 63 warnings in 112.25s**. No failures or skips were reported. The count equals `artifacts.test_count`; no summary rebuild was necessary. This includes `tests/test_provenance.py`, `tests/test_quantize.py`, validator mutations and rating-basis tests.
- Pipeline and tests emitted MLP iteration-limit convergence warnings. Test warnings also include dependency deprecations and deliberately exercised fallback/infeasible-input cases. No fingerprinted file was edited during this verification round.

```text
docs/IEEE_BTP_Research_Paper.pdf: test count 304 present=True; forbidden-token counts={'Annexure': 0, 'Unlimited': 0, 'macOS': 0, 'indistinguishable': 0, '$': 0, '\\text': 0}
docs/BTP_Final_Presentation.pdf: test count 304 present=True; forbidden-token counts={'Annexure': 0, 'Unlimited': 0, 'macOS': 0, 'indistinguishable': 0, '$': 0, '\\text': 0}
BTP_Complete_Project_Guide.pdf: test count 304 present=True; forbidden-token counts={'Annexure': 0, 'Unlimited': 0, 'macOS': 0, 'indistinguishable': 0, '$': 0, '\\text': 0}
```

## 3. Independent scans

The scan loaded every raw simulation's `generator_powers` and compared against generator `S_mva`; rehashed every manifest-listed file; intersected operating-point tuples `(disturbed_gen, loss_fraction, p_ren_requested, load_scale)` across partitions; and recomputed source provenance.

```text
Nameplate: 750 raw trajectories; maximum excess 0.0 MW; 0 violating files
Manifest: 1510 files; 0 missing; 0 mismatches; all_passed=True; 15/15 checks
Leakage ood_test / test: 0 overlapping operating points
Leakage ood_test / train: 0 overlapping operating points
Leakage ood_test / val: 0 overlapping operating points
Leakage test / train: 0 overlapping operating points
Leakage test / val: 0 overlapping operating points
Leakage train / val: 0 overlapping operating points
Source fingerprint: 59661b6fa9b45a90a22a28e7a5259b6074952f8ea1a6e0a70e8b38f3ed6f6f6c
Manifest and summary fingerprint equal recomputed tree: True
Summary artifacts.test_count: 304
```

## 4. LINUX COMPARISON

The comparison uses equal source fingerprints and compares every summary section except `environment`. Keys containing `infer_ms`, `_ms`, `latency` or `frame_fraction`, plus `artifacts.test_count` and `unit_test_count`, are excluded as requested. CSV comparison first reports byte differences, then distinguishes line endings from content changes.

All feature, metadata and label columns match exactly; the feature CSV is byte-identical after CRLF/LF normalization. DT and RF now match in the compared summary, as do Ridge, GBDT, HistGBDT, SVR predictive metrics, classifiers, conformal intervals, OOD summary, noise and detection-delay sections. Remaining model-result differences are MLP and downstream statistics/selection. Holm correction also changes adjusted values for SVR (ID) and the analytical baseline (OOD), although their predictive metrics match. MLP's OOD Holm significance flag differs; the rendered prose follows the current Windows flag.

The raw aggregate hash and a last-bit governor overshoot diagnostic differ. Learning-curve and multiseed CSV calibration aggregates have tiny floating-point differences; the limitations CSV embeds the OS and timing. These are explicitly retained below rather than described as total cross-platform identity. No Linux output was copied into the repository.

<details>
<summary>Complete command output: every non-timing summary difference, by section/model, and CSV differences</summary>

```text
LINUX COMPARISON
Source fingerprint equal: True
Windows: 59661b6fa9b45a90a22a28e7a5259b6074952f8ea1a6e0a70e8b38f3ed6f6f6c
Linux: 59661b6fa9b45a90a22a28e7a5259b6074952f8ea1a6e0a70e8b38f3ed6f6f6c
Feature CSV row counts: (750, 750)
Differing feature/metadata/label columns: []
Feature CSV bytes equal: False
Non-timing summary differences: 163
dataset.aggregate_sha256: Windows='dad710b5233e19831871bbb6812b6629589fbd200ace867e221a2f72421f7a1c'; Linux='a4c6fd5c22792b218f6e67ae3c62738d44192940b2c4673bbacca553c47b373a'
dataset.max_pm_excess_pu: Windows=0.007944213125; Linux=0.007944213093
grouped_cv.logo.regression.mlp.fold_mae_ci95_high_hz: Windows=0.1086; Linux=0.0826
grouped_cv.logo.regression.mlp.fold_mae_ci95_high_mhz: Windows=108.6; Linux=82.6
grouped_cv.logo.regression.mlp.fold_mae_mean_hz: Windows=0.0525; Linux=0.039
grouped_cv.logo.regression.mlp.fold_mae_mean_mhz: Windows=52.5; Linux=39.0
grouped_cv.logo.regression.mlp.fold_mae_std_hz: Windows=0.0784; Linux=0.0609
grouped_cv.logo.regression.mlp.fold_mae_std_mhz: Windows=78.4; Linux=60.9
grouped_cv.logo.regression.mlp.pooled_mae_hz: Windows=0.0525; Linux=0.039
grouped_cv.logo.regression.mlp.pooled_mae_mhz: Windows=52.5; Linux=39.0
grouped_cv.logo.regression.mlp.pooled_r2: Windows=0.5806; Linux=0.7374
grouped_cv.logo.regression.mlp.pooled_rmse_hz: Windows=0.1627; Linux=0.1287
grouped_cv.logo.regression.mlp.worst_fold_mae_hz: Windows=0.2455; Linux=0.1948
grouped_cv.logo.regression.mlp.worst_fold_mae_mhz: Windows=245.5; Linux=194.8
grouped_cv.lolo.regression.mlp.fold_mae_ci95_high_hz: Windows=0.0764; Linux=0.1016
grouped_cv.lolo.regression.mlp.fold_mae_ci95_high_mhz: Windows=76.4; Linux=101.6
grouped_cv.lolo.regression.mlp.fold_mae_mean_hz: Windows=0.0328; Linux=0.0366
grouped_cv.lolo.regression.mlp.fold_mae_mean_mhz: Windows=32.8; Linux=36.6
grouped_cv.lolo.regression.mlp.fold_mae_std_hz: Windows=0.0176; Linux=0.0262
grouped_cv.lolo.regression.mlp.fold_mae_std_mhz: Windows=17.6; Linux=26.2
grouped_cv.lolo.regression.mlp.pooled_mae_hz: Windows=0.0328; Linux=0.0366
grouped_cv.lolo.regression.mlp.pooled_mae_mhz: Windows=32.8; Linux=36.6
grouped_cv.lolo.regression.mlp.pooled_r2: Windows=0.925; Linux=0.9039
grouped_cv.lolo.regression.mlp.pooled_rmse_hz: Windows=0.0688; Linux=0.0779
grouped_cv.lolo.regression.mlp.worst_fold_id: Windows='loss_0.70'; Linux='loss_1.00'
grouped_cv.lolo.regression.mlp.worst_fold_mae_hz: Windows=0.0483; Linux=0.0588
grouped_cv.lolo.regression.mlp.worst_fold_mae_mhz: Windows=48.3; Linux=58.8
grouped_cv.loro.regression.mlp.fold_mae_ci95_high_hz: Windows=0.0184; Linux=0.028
grouped_cv.loro.regression.mlp.fold_mae_ci95_high_mhz: Windows=18.4; Linux=28.0
grouped_cv.loro.regression.mlp.fold_mae_mean_hz: Windows=0.009; Linux=0.0117
grouped_cv.loro.regression.mlp.fold_mae_mean_mhz: Windows=9.0; Linux=11.7
grouped_cv.loro.regression.mlp.fold_mae_std_hz: Windows=0.0038; Linux=0.0065
grouped_cv.loro.regression.mlp.fold_mae_std_mhz: Windows=3.8; Linux=6.5
grouped_cv.loro.regression.mlp.pooled_mae_hz: Windows=0.009; Linux=0.0117
grouped_cv.loro.regression.mlp.pooled_mae_mhz: Windows=9.0; Linux=11.7
grouped_cv.loro.regression.mlp.pooled_r2: Windows=0.9953; Linux=0.9948
grouped_cv.loro.regression.mlp.pooled_rmse_hz: Windows=0.0173; Linux=0.0181
grouped_cv.loro.regression.mlp.worst_fold_mae_hz: Windows=0.0122; Linux=0.0186
grouped_cv.loro.regression.mlp.worst_fold_mae_mhz: Windows=12.2; Linux=18.6
hyperparameter_tuning.mlp.best_val_score: Windows=0.003334; Linux=0.003134
hyperparameter_tuning.mlp.default_val_score: Windows=0.003527; Linux=0.003134
hyperparameter_tuning.mlp.improvement: Windows=0.000193; Linux=0.0
hyperparameter_tuning.mlp.selected_params: Windows='{"alpha": 0.01, "hidden_layer_sizes": [64, 64]}'; Linux='{"alpha": 0.01, "hidden_layer_sizes": [64, 32]}'
regression.models.mlp.ci95_high_hz: Windows=0.004; Linux=0.0046
regression.models.mlp.ci95_low_hz: Windows=0.0025; Linux=0.0028
regression.models.mlp.test_mae_hz: Windows=0.0032; Linux=0.0036
regression.models.mlp.test_mae_mhz: Windows=3.2; Linux=3.6
regression.models.mlp.test_max_ae_hz: Windows=0.015285; Linux=0.013623
regression.models.mlp.test_median_ae_hz: Windows=0.0024; Linux=0.0025
regression.models.mlp.test_p95_ae_hz: Windows=0.0074; Linux=0.0103
regression.models.mlp.test_p95_ae_mhz: Windows=7.4; Linux=10.3
regression.models.mlp.test_p99_ae_hz: Windows=0.014701; Linux=0.013222
regression.models.mlp.test_r2: Windows=0.9997; Linux=0.9996
regression.models.mlp.test_rmse_hz: Windows=0.0043; Linux=0.0048
regression.models.mlp.test_rmse_mhz: Windows=4.3; Linux=4.8
regression.models.mlp.val_mae_hz: Windows=0.0033; Linux=0.0031
regression.models.mlp.val_mae_mhz: Windows=3.3; Linux=3.1
regression.models.mlp.val_r2: Windows=0.99969; Linux=0.99974
regression.models.mlp.val_rmse_hz: Windows=0.0048; Linux=0.00444
reserve_study.margins.r10.models.mlp.id_mae_hz: Windows=0.0339; Linux=0.0344
reserve_study.margins.r10.models.mlp.id_mae_mhz: Windows=33.9; Linux=34.4
reserve_study.margins.r10.models.mlp.id_p95_ae_hz: Windows=0.1089; Linux=0.0865
reserve_study.margins.r10.models.mlp.id_r2: Windows=0.919; Linux=0.8946
reserve_study.margins.r10.models.mlp.id_rmse_hz: Windows=0.1217; Linux=0.1388
reserve_study.margins.r10.models.mlp.ood_all_mae_hz: Windows=0.1833; Linux=0.1537
reserve_study.margins.r10.models.mlp.ood_all_mae_mhz: Windows=183.3; Linux=153.7
reserve_study.margins.r10.models.mlp.ood_all_p95_ae_hz: Windows=1.07; Linux=0.7637
reserve_study.margins.r10.models.mlp.ood_all_r2: Windows=0.4238; Linux=0.568
reserve_study.margins.r10.models.mlp.ood_all_rmse_hz: Windows=0.5129; Linux=0.4441
reserve_study.margins.r10.models.mlp.ood_combined_mae_hz: Windows=0.3133; Linux=0.2508
reserve_study.margins.r10.models.mlp.ood_load_mae_hz: Windows=0.0558; Linux=0.0555
reserve_study.margins.r10.models.mlp.ood_res_mae_hz: Windows=0.2242; Linux=0.1873
reserve_study.margins.r10.models.mlp.val_mae_hz: Windows=0.0444; Linux=0.0413
reserve_study.margins.r15.best_id_model: Windows='mlp'; Linux='linear'
reserve_study.margins.r15.models.mlp.id_mae_hz: Windows=0.0031; Linux=0.0037
reserve_study.margins.r15.models.mlp.id_mae_mhz: Windows=3.1; Linux=3.7
reserve_study.margins.r15.models.mlp.id_p95_ae_hz: Windows=0.0116; Linux=0.0137
reserve_study.margins.r15.models.mlp.id_rmse_hz: Windows=0.005; Linux=0.0053
reserve_study.margins.r15.models.mlp.ood_all_mae_hz: Windows=0.0176; Linux=0.0177
reserve_study.margins.r15.models.mlp.ood_all_mae_mhz: Windows=17.6; Linux=17.7
reserve_study.margins.r15.models.mlp.ood_all_p95_ae_hz: Windows=0.0296; Linux=0.034
reserve_study.margins.r15.models.mlp.ood_all_r2: Windows=0.9523; Linux=0.9512
reserve_study.margins.r15.models.mlp.ood_all_rmse_hz: Windows=0.0828; Linux=0.0837
reserve_study.margins.r15.models.mlp.ood_combined_mae_hz: Windows=0.0294; Linux=0.0289
reserve_study.margins.r15.models.mlp.ood_load_mae_hz: Windows=0.0181; Linux=0.0186
reserve_study.margins.r15.models.mlp.val_mae_hz: Windows=0.0041; Linux=0.0033
reserve_study.margins.r20.models.mlp.id_mae_hz: Windows=0.0027; Linux=0.0028
reserve_study.margins.r20.models.mlp.id_mae_mhz: Windows=2.7; Linux=2.8
reserve_study.margins.r20.models.mlp.id_p95_ae_hz: Windows=0.0081; Linux=0.0087
reserve_study.margins.r20.models.mlp.ood_all_mae_hz: Windows=0.0057; Linux=0.0062
reserve_study.margins.r20.models.mlp.ood_all_mae_mhz: Windows=5.7; Linux=6.2
reserve_study.margins.r20.models.mlp.ood_all_p95_ae_hz: Windows=0.0168; Linux=0.0173
reserve_study.margins.r20.models.mlp.ood_all_r2: Windows=0.9994; Linux=0.9993
reserve_study.margins.r20.models.mlp.ood_all_rmse_hz: Windows=0.0087; Linux=0.009
reserve_study.margins.r20.models.mlp.ood_combined_mae_hz: Windows=0.0067; Linux=0.0074
reserve_study.margins.r20.models.mlp.ood_load_mae_hz: Windows=0.0034; Linux=0.0037
reserve_study.margins.r20.models.mlp.ood_res_mae_hz: Windows=0.0073; Linux=0.0079
reserve_study.margins.r20.models.mlp.val_mae_hz: Windows=0.0033; Linux=0.0037
reserve_study.margins.unlimited.best_id_model: Windows='linear'; Linux='mlp'
reserve_study.margins.unlimited.models.mlp.id_mae_hz: Windows=0.0033; Linux=0.0026
reserve_study.margins.unlimited.models.mlp.id_mae_mhz: Windows=3.3; Linux=2.6
reserve_study.margins.unlimited.models.mlp.id_p95_ae_hz: Windows=0.009; Linux=0.0072
reserve_study.margins.unlimited.models.mlp.id_r2: Windows=0.9997; Linux=0.9998
reserve_study.margins.unlimited.models.mlp.id_rmse_hz: Windows=0.0045; Linux=0.0034
reserve_study.margins.unlimited.models.mlp.ood_all_mae_hz: Windows=0.0053; Linux=0.0054
reserve_study.margins.unlimited.models.mlp.ood_all_mae_mhz: Windows=5.3; Linux=5.4
reserve_study.margins.unlimited.models.mlp.ood_all_p95_ae_hz: Windows=0.0147; Linux=0.0169
reserve_study.margins.unlimited.models.mlp.ood_all_rmse_hz: Windows=0.0074; Linux=0.0078
reserve_study.margins.unlimited.models.mlp.ood_combined_mae_hz: Windows=0.0063; Linux=0.0062
reserve_study.margins.unlimited.models.mlp.ood_load_mae_hz: Windows=0.0037; Linux=0.0034
reserve_study.margins.unlimited.models.mlp.ood_res_mae_hz: Windows=0.0062; Linux=0.0068
reserve_study.margins.unlimited.models.mlp.val_mae_hz: Windows=0.0034; Linux=0.0032
statistics.regression_vs_gbdt_id.mlp.baseline_score: Windows=0.00318; Linux=0.00359
statistics.regression_vs_gbdt_id.mlp.baseline_score_mhz: Windows=3.18; Linux=3.59
statistics.regression_vs_gbdt_id.mlp.ci95_high: Windows=0.00739; Linux=0.00683
statistics.regression_vs_gbdt_id.mlp.ci95_low: Windows=0.00253; Linux=0.00229
statistics.regression_vs_gbdt_id.mlp.delta: Windows=0.00474; Linux=0.00433
statistics.regression_vs_gbdt_id.mlp.delta_mae_hz: Windows=0.00474; Linux=0.00433
statistics.regression_vs_gbdt_id.mlp.delta_mae_mhz: Windows=4.74; Linux=4.33
statistics.regression_vs_gbdt_id.mlp.p_holm: Windows=0.002; Linux=0.0018
statistics.regression_vs_gbdt_id.mlp.p_holm_label_html: Windows='<strong>0.0020</strong>'; Linux='<strong>0.0018</strong>'
statistics.regression_vs_gbdt_id.mlp.p_holm_label_md: Windows='**0.0020**'; Linux='**0.0018**'
statistics.regression_vs_gbdt_id.mlp.p_holm_label_star: Windows='0.0020*'; Linux='0.0018*'
statistics.regression_vs_gbdt_id.mlp.p_perm: Windows=0.0004; Linux=0.0002
statistics.regression_vs_gbdt_id.mlp.p_wilcoxon: Windows=5.7e-05; Linux=6.9e-05
statistics.regression_vs_ridge_id.mlp.baseline_score: Windows=0.00318; Linux=0.00359
statistics.regression_vs_ridge_id.mlp.baseline_score_mhz: Windows=3.18; Linux=3.59
statistics.regression_vs_ridge_id.mlp.ci95_high: Windows=0.00074; Linux=0.00014
statistics.regression_vs_ridge_id.mlp.ci95_low: Windows=-0.00117; Linux=-0.00143
statistics.regression_vs_ridge_id.mlp.delta: Windows=-0.00023; Linux=-0.00064
statistics.regression_vs_ridge_id.mlp.delta_mae_hz: Windows=-0.00023; Linux=-0.00064
statistics.regression_vs_ridge_id.mlp.delta_mae_mhz: Windows=-0.23; Linux=-0.64
statistics.regression_vs_ridge_id.mlp.p_boot: Windows=0.622189; Linux=0.114943
statistics.regression_vs_ridge_id.mlp.p_holm: Windows=0.623875; Linux=0.267147
statistics.regression_vs_ridge_id.mlp.p_holm_label_html: Windows='0.6239 (n.s.)'; Linux='0.2671 (n.s.)'
statistics.regression_vs_ridge_id.mlp.p_holm_label_md: Windows='0.6239 (n.s.)'; Linux='0.2671 (n.s.)'
statistics.regression_vs_ridge_id.mlp.p_holm_label_star: Windows='0.6239 (NS)'; Linux='0.2671 (NS)'
statistics.regression_vs_ridge_id.mlp.p_perm: Windows=0.623875; Linux=0.133573
statistics.regression_vs_ridge_id.mlp.p_wilcoxon: Windows=0.329838; Linux=0.126026
statistics.regression_vs_ridge_id.svr.p_holm: Windows=0.433513; Linux=0.267147
statistics.regression_vs_ridge_id.svr.p_holm_label_html: Windows='0.4335 (n.s.)'; Linux='0.2671 (n.s.)'
statistics.regression_vs_ridge_id.svr.p_holm_label_md: Windows='0.4335 (n.s.)'; Linux='0.2671 (n.s.)'
statistics.regression_vs_ridge_id.svr.p_holm_label_star: Windows='0.4335 (NS)'; Linux='0.2671 (NS)'
statistics.regression_vs_ridge_ood.analytical.p_holm: Windows=0.033593; Linux=0.016797
statistics.regression_vs_ridge_ood.analytical.p_holm_label_html: Windows='<strong>0.0336</strong>'; Linux='<strong>0.0168</strong>'
statistics.regression_vs_ridge_ood.analytical.p_holm_label_md: Windows='**0.0336**'; Linux='**0.0168**'
statistics.regression_vs_ridge_ood.analytical.p_holm_label_star: Windows='0.0336*'; Linux='0.0168*'
statistics.regression_vs_ridge_ood.mlp.baseline_score: Windows=0.00578; Linux=0.00628
statistics.regression_vs_ridge_ood.mlp.baseline_score_mhz: Windows=5.78; Linux=6.28
statistics.regression_vs_ridge_ood.mlp.ci95_high: Windows=0.00028; Linux=-0.00024
statistics.regression_vs_ridge_ood.mlp.ci95_low: Windows=-0.00055; Linux=-0.00103
statistics.regression_vs_ridge_ood.mlp.delta: Windows=-0.00014; Linux=-0.00064
statistics.regression_vs_ridge_ood.mlp.delta_mae_hz: Windows=-0.00014; Linux=-0.00064
statistics.regression_vs_ridge_ood.mlp.delta_mae_mhz: Windows=-0.14; Linux=-0.64
statistics.regression_vs_ridge_ood.mlp.p_boot: Windows=0.495752; Linux=0.005497
statistics.regression_vs_ridge_ood.mlp.p_holm: Windows=0.493301; Linux=0.003599
statistics.regression_vs_ridge_ood.mlp.p_holm_label_html: Windows='0.4933 (n.s.)'; Linux='<strong>0.0036</strong>'
statistics.regression_vs_ridge_ood.mlp.p_holm_label_md: Windows='0.4933 (n.s.)'; Linux='**0.0036**'
statistics.regression_vs_ridge_ood.mlp.p_holm_label_star: Windows='0.4933 (NS)'; Linux='0.0036*'
statistics.regression_vs_ridge_ood.mlp.p_perm: Windows=0.493301; Linux=0.0018
statistics.regression_vs_ridge_ood.mlp.p_wilcoxon: Windows=0.319309; Linux=0.000483
statistics.regression_vs_ridge_ood.mlp.significant_holm_005: Windows=False; Linux=True
statistics.regression_vs_ridge_ood.mlp.significant_unadjusted_005: Windows=False; Linux=True
Differing CSV files (excluding latency tables): ['calibration_comparison.csv', 'canonical_features.csv', 'coi_vs_pmu_gap.csv', 'dataset_composition.csv', 'detection_delay_sweep.csv', 'feature_ablations.csv', 'feature_correlations_pearson.csv', 'feature_correlations_spearman.csv', 'feature_importance.csv', 'frequency_threshold_sensitivity.csv', 'grouped_cv_folds.csv', 'grouped_cv_summary.csv', 'hyperparameter_tuning.csv', 'learning_curve.csv', 'limitations_and_assumptions.csv', 'measurement_noise.csv', 'measurement_noise_matched.csv', 'measurement_noise_ridge.csv', 'measurement_noise_stress.csv', 'model_configurations.csv', 'multiseed_rank_stability.csv', 'multiseed_stability.csv', 'nadir_regression.csv', 'ood_generalization.csv', 'ood_generalization_ridge.csv', 'ood_model_comparison.csv', 'ood_regime_breakdown.csv', 'partition_summary.csv', 'rating_basis_sensitivity.csv', 'reliability_bins.csv', 'reserve_adequacy_models.csv', 'reserve_adequacy_sweep.csv', 'scenario_partitioning.csv', 'security_classification.csv', 'statistical_tests_classification.csv', 'statistical_tests_regression.csv', 'statistical_tests_regression_ood.csv', 'statistical_tests_regression_ridge.csv', 'subgroup_feature_shifts.csv', 'subgroup_performance.csv', 'system_configuration.csv', 'threshold_selection_validation.csv', 'threshold_sweep.csv', 'threshold_sweep_safety.csv', 'uncertainty_coverage.csv', 'window_feature_importance.csv', 'window_sensitivity.csv', 'window_sensitivity_ood.csv', 'window_sensitivity_ood_common.csv', 'window_sensitivity_ridge.csv', 'window_sensitivity_ridge_ood.csv']
dataset_aggregate_sha256 equal: False
Windows aggregate: dad710b5233e19831871bbb6812b6629589fbd200ace867e221a2f72421f7a1c
Linux aggregate: a4c6fd5c22792b218f6e67ae3c62738d44192940b2c4673bbacca553c47b373a

CSV COMPARISON AFTER LINE-ENDING NORMALIZATION
features.csv LF-normalized bytes identical: True
grouped_cv_folds.csv: differing columns ['mae_hz', 'r2', 'rmse_hz']
grouped_cv_summary.csv: differing columns ['fold_mae_ci95_high_hz', 'fold_mae_mean_hz', 'fold_mae_std_hz', 'pooled_bias_hz', 'pooled_mae_hz', 'pooled_p95_ae_hz', 'pooled_r2', 'pooled_rmse_hz', 'worst_fold_id', 'worst_fold_mae_hz']
hyperparameter_tuning.csv: differing columns ['Best_Val_Score', 'Default_Val_Score', 'Improvement', 'Selected_Params']
learning_curve.csv: differing columns ['brier_mean', 'ece_mean']
limitations_and_assumptions.csv: differing columns ['Limitation']
model_configurations.csv: differing columns ['Hyperparameters', 'ID_Test_Primary_Metric', 'Val_Primary_Metric']
multiseed_stability.csv: differing columns ['ece_mean', 'ece_std']
nadir_regression.csv: differing columns ['95% Bootstrap CI (Hz)', 'Inference (ms/scen)', 'MAE (Hz)', 'Median AE (Hz)', 'P95 AE (Hz)', 'R2', 'RMSE (Hz)', 'Val MAE (Hz)']
reserve_adequacy_models.csv: differing columns ['ID_MAE_Hz', 'ID_P95_AE_Hz', 'ID_R2', 'ID_RMSE_Hz', 'OOD_All_MAE_Hz', 'OOD_All_P95_AE_Hz', 'OOD_All_R2', 'OOD_All_RMSE_Hz', 'OOD_Combined_MAE_Hz', 'OOD_Load_MAE_Hz', 'OOD_RES_MAE_Hz', 'Val_MAE_Hz']
reserve_adequacy_sweep.csv: differing columns ['Best_ID_Model', 'MLP_ID_MAE_Hz', 'MLP_OOD_MAE_Hz']
statistical_tests_regression.csv: differing columns ['baseline_score', 'ci95_high', 'ci95_low', 'delta_ref_minus_base', 'p_holm_adjusted', 'p_value_permutation', 'p_value_wilcoxon', 'test_statistic']
statistical_tests_regression_ood.csv: differing columns ['baseline_score', 'ci95_high', 'ci95_low', 'delta_ref_minus_base', 'p_holm_adjusted', 'p_value_bootstrap', 'p_value_permutation', 'p_value_wilcoxon', 'significant_holm_005', 'significant_p005', 'significant_unadjusted_005', 'test_statistic']
statistical_tests_regression_ridge.csv: differing columns ['baseline_score', 'ci95_high', 'ci95_low', 'delta_ref_minus_base', 'p_holm_adjusted', 'p_value_bootstrap', 'p_value_permutation', 'p_value_wilcoxon', 'test_statistic']
Files differing beyond line endings: ['grouped_cv_folds.csv', 'grouped_cv_summary.csv', 'hyperparameter_tuning.csv', 'learning_curve.csv', 'limitations_and_assumptions.csv', 'model_configurations.csv', 'multiseed_stability.csv', 'nadir_regression.csv', 'reserve_adequacy_models.csv', 'reserve_adequacy_sweep.csv', 'statistical_tests_regression.csv', 'statistical_tests_regression_ood.csv', 'statistical_tests_regression_ridge.csv']
Files differing only in line endings: ['calibration_comparison.csv', 'canonical_features.csv', 'coi_vs_pmu_gap.csv', 'dataset_composition.csv', 'detection_delay_sweep.csv', 'feature_ablations.csv', 'feature_correlations_pearson.csv', 'feature_correlations_spearman.csv', 'feature_importance.csv', 'frequency_threshold_sensitivity.csv', 'measurement_noise.csv', 'measurement_noise_matched.csv', 'measurement_noise_ridge.csv', 'measurement_noise_stress.csv', 'multiseed_rank_stability.csv', 'ood_generalization.csv', 'ood_generalization_ridge.csv', 'ood_model_comparison.csv', 'ood_regime_breakdown.csv', 'partition_summary.csv', 'rating_basis_sensitivity.csv', 'reliability_bins.csv', 'scenario_partitioning.csv', 'security_classification.csv', 'statistical_tests_classification.csv', 'subgroup_feature_shifts.csv', 'subgroup_performance.csv', 'system_configuration.csv', 'threshold_selection_validation.csv', 'threshold_sweep.csv', 'threshold_sweep_safety.csv', 'uncertainty_coverage.csv', 'window_feature_importance.csv', 'window_sensitivity.csv', 'window_sensitivity_ood.csv', 'window_sensitivity_ood_common.csv', 'window_sensitivity_ridge.csv', 'window_sensitivity_ridge_ood.csv']

ADDITIONAL CSV DETAILS
learning_curve.csv row 1, brier_mean: Windows='0.022519900245782754'; Linux='0.02251990024578332'
learning_curve.csv row 1, ece_mean: Windows='0.04063480243441686'; Linux='0.0406348024344172'
learning_curve.csv row 2, brier_mean: Windows='0.016834120519494383'; Linux='0.01683412051950327'
learning_curve.csv row 2, ece_mean: Windows='0.034351055791360864'; Linux='0.034351055791362266'
learning_curve.csv row 3, brier_mean: Windows='0.01732343768976792'; Linux='0.017323437689767757'
learning_curve.csv row 3, ece_mean: Windows='0.037183875200426125'; Linux='0.037183875200429796'
learning_curve.csv row 4, brier_mean: Windows='0.01625425699647488'; Linux='0.016254256996476035'
learning_curve.csv row 4, ece_mean: Windows='0.043510448523852545'; Linux='0.043510448523854245'
multiseed_stability.csv row 4, ece_mean: Windows='0.036446735551693456'; Linux='0.03644673555169381'
multiseed_stability.csv row 4, ece_std: Windows='0.007588208108369443'; Linux='0.007588208108371125'
limitations_and_assumptions.csv row 7, Limitation: Windows='Desktop Windows user-space Python timing (time.perf_counter_ns); demonstrates 0.90 ms median (4.5% of 20 ms 50-fps frame interval), not RTOS or hardware-in-the-loop relay certification.'; Linux='Desktop Linux user-space Python timing (time.perf_counter_ns); demonstrates 0.98 ms median (4.9% of 20 ms 50-fps frame interval), not RTOS or hardware-in-the-loop relay certification.'
```

</details>

## 5. Verification disposition

All required pipeline, renderer, mutation-restoration, PDF-content, full-suite and independent-scan gates passed. The Linux comparison is valid and its remaining differences are disclosed, not treated as identical results. All intended new source, tests, vendored dependencies and sensitivity tables are to be included in the audit commit; `CODEX_MASTER_PROMPT.md`, environments and scratch verification files are excluded. No merge or push to main is part of this work.

## 6. Unresolved

- **MLP platform sensitivity:** identical features and labels do not make MLP fitting, selected hyperparameters, grouped-CV results or reserve-study rankings identical. The OOD Ridge-versus-MLP significance flag differs between platforms; Windows results are the shipped reference. MLP iteration-limit warnings remain disclosed.
- **Raw simulation bit identity:** raw trajectory aggregate hashes differ, and the maximum raw governor overshoot differs in the last bits. Raw hashes attest to the local dataset; they do not establish cross-platform bit identity. Learning-curve/multiseed calibration CSVs also retain tiny floating-point drift.
- **Research scope:** the benchmark remains simulation-based, with the modeling and deployment limitations in the rendered documents. Quantifying MW capability and adding delay-augmented training close the earlier missing-experiment items; they do not establish field protection certification.

The earlier unresolved CERC attribution, network-dependent PDF build, missing delay-augmented experiment and unquantified MW-versus-MVA sensitivity are closed by the implemented changes and this regenerated run. Reference text was not independently re-browsed in this round. A separate fresh Windows environment was not installed: this round used the required project venv and the supplied Linux run. The recorded git commit/dirty fields describe the precommit run; source fingerprint equality closes the content-provenance issue without misrepresenting those fields as a later commit.
