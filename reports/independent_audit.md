# Independent Audit: btp-early-pmu-fsa @ `acd8939`

Audit date: 2026-12-06. Sections 1–6 are the Phase 1 (read-only) findings at `acd8939`. Section 7 records the regenerated final verification on branch `final-audit-fixes`; sections 1–6 remain the historical audit.

**Environment.** Windows 11, Python 3.9.25 (uv), scikit-learn 1.6.1, NumPy 2.0.2, SciPy 1.13.1, pandas 2.2.3. Installed from `requirements.lock` with `python-dateutil` changed from 3.0.2 to 3.0.0 (see F4). The committed artifacts were produced on macOS, Python 3.9.6 (`results/summary.json` → `environment.platform`).

**Runs**

| Command | Exit | Result | Wall time |
|---|---|---|---|
| `pytest tests/ -q` | 0 | 274 passed, 61 warnings | 147 s |
| `render_docs.py --check` | 0 | PASS, 4 docs, 2,250 placeholders | <1 s |
| `render_docs.py --check --summary <mutated>` (`environment.reserve_margin` + 0.123) | 1 | FAIL, 3 documents out of sync | <1 s |
| `run_all.py --config configs/default_50hz.yaml --with-figures`, run in a separate copy `../audit-repro` | 0 | complete | 510 s |
| Nameplate-impact re-simulation of all 750 scenarios × 2 limit modes × 3 margins (scratch script, not committed) | 0 | complete | about 25 s per run |

---

## 1. Verdict

**The project cannot be defended as it stands, but the problem is narrow and fixable.** The ML side holds up:

- No fit, calibration or threshold step touches `test` or `ood_test`.
- Conformal quantiles use `ceil((n+1)(1−α))` on a disjoint `val` split.
- Every Holm label matches its p-value.
- Ridge, calibrated-classifier and conformal numbers reproduce exactly on a different OS.
- The documents agree with `summary.json`, and the doc check fails when a value is mutated.

The blocker is the physics behind the reserve-adequacy story:

- Turbine ceilings are `1.2 × Pm0` with no nameplate cap. 238 of 750 scenarios drive a unit above its MVA rating, by up to 174 MW.
- At 1.2× load, one unit (bus 33) is already above rating before the fault, and bus 39 is exactly at its rating.
- The "0 violations / max(Pm − Pmax) = 0.0" evidence is circular: it clips first, then measures the clipped array.
- When ratings are enforced, 123 scenarios at 1.2× load stop arresting within 10 s and 38 security labels flip. The paper's claim that 20% reserve is "guaranteeing post-contingency arrest across all 750 contingencies" is false.

Smaller blockers:

- The lock file cannot be installed.
- One reference has a dead DOI.
- DT and MLP results, plus one Holm significance flag, change across platforms.
- Some wording claims more than the code supports.

---

## 2. Findings table

| ID | Sev. | Area | Location | Evidence (reproduction) | Proposed fix | Changes numbers? |
|---|---|---|---|---|---|---|
| F1 | **Critical** | Physics | `src/pmu_fsa/simulation/dynamic_engine.py:425` | `Pmax = (1+m)·|Pm0|` with no `S_mva` cap. Re-simulating all 750 at m = 0.20 gives 238 scenarios with Pm > S_mva (0.8×: 0, 0.9×: 0, 1.0×: 5, 1.1×: 83, 1.2×: 150), max 173.6 MW over. At 1.2× load, the bus 33 unit starts above rating (758 vs. 750 MW) and the bus 39 unit sits exactly at its 1,200 MVA rating with no headroom. (An earlier draft of this report named buses 38 and 39; that was wrong.) All 10 units have Pmax > S at 1.2×. S_mva is in MVA, so the real MW limit at 0.85–0.9 pf is lower still. | `Pmax_i = min((1+m)·Pm0_i, S_i)`, plus a redispatch (or removal of the 1.2× load level) so no unit starts above its rating. | **Yes**, see §4 |
| F2 | **High** | Validation | `dynamic_engine.py:1132-1133`; `dataset_validator.py:400-437` | Line 1132 clips `Pm_traj_raw` to `Pmax_t`, then line 1133 measures the excess of the clipped array, which is 0 by construction. Validator check 15 compares the clipped export against `Pmax_pre/post_pu` from the same simulation metadata. Neither can fail, and neither checks nameplate. Measured pre-clip excess is **5.5e-3 pu (0.55 MW)**; the reported value is 0.0. | Export `max(Pm_raw − Pmax)` before clipping, with a tolerance. Add a validator check of `Pm ≤ S_mva` against `ieee39_data.py` ratings, not against metadata from the same simulation. Add a test that injects a violation and expects FAIL. | Validator output only |
| F3 | **High** | Physics / claims | `IEEE_BTP_Research_Paper.md.tmpl:64` | Rated headroom Σ min(Pmax,S) − Pm0: 1,230 MW at 1.0×, 981 MW at 1.07×, 813 MW at 1.1×, 216 MW at 1.2×. A full trip of gen 38 (888–996 MW) or gen 39 (1,070–1,200 MW) cannot be covered within ratings from about 1.07× load upward. At 1.2×, no single full trip can be covered. The 16.1% N-1 floor (1,000 / 6,192.8 MW) holds only at 1.0×. | Recompute the N-1 floor per load scale against nameplate, or restrict the claim to ≤1.0× load. Remove "guaranteeing". | Yes (text, reserve-study table) |
| F4 | Medium | Reproducibility | `requirements.lock` | `uv pip install --dry-run -r requirements.lock` fails with *"there is no version of python-dateutil==3.0.2"*. The README (line 25) tells readers to install from this file. | Pin `python-dateutil==3.0.0` and re-lock. | No |
| F5 | Low | Provenance | `data/manifest.json`, `results/summary.json` | Both stamp `399d673`. `git log 399d673..HEAD -- src scripts` shows `6899844` (code) and `408f757`. Summary also records `git_branch: audit-fixes` and macOS. | Regenerate at the final commit, or stamp `HEAD` and disclose. | Metadata only |
| F6 | Low | Hygiene | repo root | No `.gitattributes`. On this machine `core.autocrlf=true` and `file README.md` reports CRLF. Regenerated `.md`/`.csv` files show whole-file diffs. | Add `.gitattributes` with `* text=auto eol=lf` and `*.pdf *.png *.npz binary`. | No |
| F7 | Verify → **Confirmed real** | References | refs [11], [16] | Crossref: [11] Boronuosi, Azad, Ameli, Shadi, *Results Eng.* 27, 2025. [16] Shamseldein, *Energy and AI* 25, 2026. Authors, venue and volume match. | None | No |
| N1 | Medium | Reproducibility | DT/MLP models; `statistical_tests_regression*.csv` | Features from the two platforms differ by at most 8e-7 s (t_nadir) and about 1e-12 elsewhere, yet:<br>• MLP LOGO MAE 32.5 → 47.8 mHz; worst fold 141.4 → 213.5 mHz<br>• DT ID MAE 10.9 → 12.2 mHz; DT tuned depth `None` → `10`<br>• Holm p, GBDT vs DT: 0.056 (n.s.) → **0.0036 (significant)**<br>• MLP OOD MAE 5.8 → 6.5 mHz, which reverses the paper's line 180 claim that "MLP edges Ridge … 5.8 vs. 6.0 mHz OOD-All"<br>Ridge, calibrated classifiers, conformal, Brier and coverage are identical. 22 lines of the paper render differently. | Disclose platform sensitivity. Report DT/MLP as mean ± sd over seeds. Remove the "MLP edges Ridge" OOD sentence. State the reference platform. | Yes, DT/MLP rows |
| N2 | Medium | References | ref [31] (Holm 1979) | `curl -w '%{http_code}' https://doi.org/10.2307/4615733` returns **404**; there is no Crossref record. The paper exists (JSTOR stable 4615733), but the DOI is wrong. | Replace the DOI with the JSTOR stable URL. | No |
| N3 | Medium | Overclaiming | Paper tmpl L64 ("guaranteeing post-contingency arrest"), L53 heading ("Anti-Windup *N−1* Turbine Limits"), L28/L205/L237 ("genuine"); README "max(Pm − Pmax) = 0.0 pu" and "Verified"; presentation tmpl L533 ("guarantee") | See F1 to F3: arrest is not guaranteed within ratings, and the 0.0 is circular. | Reword: "within the modelled dispatch-relative ceiling (nameplate not enforced)"; drop "genuine" and "verified" where nothing independent checked them. | No (text) |
| N4 | Medium | Methodology / candour | `evaluation/detection_delay.py:176-186`; `detection_delay_sweep.md` | Every model is trained on delay = 0 windows and evaluated on shifted windows, so the 200 ms MAE (227 mHz clean ID, Ridge-Iso) is a train/serve misalignment effect. At 200 ms with nominal baseline, ID FNR(insecure) is **0.74** (23 missed) and OOD is 0.42 (126 missed). Paper L289 reports the MAE halving with the baseline and says augmentation "is essential", but does not state the cause or the 74% miss rate. | State the cause plainly and report FNR at 200 ms. Optionally add a delay-augmented training run. | Optional new rows |
| N5 | Low–Med | Calibration | `calibration_comparison.md:7` | Calibrated Ridge (Isotonic) test Brier = 0.0000 and ECE = 0 on N = 52 ID test. The test set is perfectly separable, and isotonic outputs exactly 0 or 1. A probability of exactly 1.0 for "secure" cannot be defended as a risk estimate, and N = 52 cannot support it. | Report the Clopper-Pearson bound; clip probabilities to [ε, 1−ε] or lead with Platt; say "0 errors on 52" instead of implying perfect calibration. | Small |
| N6 | Low | Single source of truth | `BTP_Final_Presentation.html.tmpl:533`, `generate_project_guide.py.tmpl:576,600,752`; presentation L586/L600 | Hard-coded "0.66 Hz" legacy width and "~37× sharper" ratio, which no placeholder computes. "4 Margins × 750 Runs" and "/750" are literals. | Move them into `summary.json`, or delete the legacy comparison. | No |
| N7 | Low | Methodology | `summary.json` `id_test_same_gen_loss_count = 52`, `id_test_adj_load_neighbor_pct = 80.8` | All 52 ID-test scenarios share generator and loss with training, and 81% have an adjacent-load twin. ID test measures interpolation. The docs already make grouped CV the primary evidence; keep that framing everywhere. | Wording check | No |
| N8 | Low | Validation | `scripts/run_simulations.py:237-240` | `--fast` mode writes synthetic `Pmax_pre_pu = 10·(1+m)` with all-zero `generator_powers`, so check 15 passes on fabricated metadata. This is not used for the shipped data. | Mark fast-mode manifests "synthetic", or skip check 15 for them. | No |
| N9 | Info | Physics modelling | Paper L54 | "Approach B" scales H, D and 1/R by (1−α) but keeps synchronous MW dispatch, line flows and Pmax fixed, so total synchronous MW is unchanged at 10% and 50% RES (verified: ΣPm0 identical). This is disclosed, but examiners will ask about it. | Prepare a viva answer. | No |
| N10 | Info | Manifest | `data/manifest.json` `checksums_sha256` | The raw `.npz` files are gitignored, and the regenerated `dataset_aggregate_sha256` differs across platforms (`a50b3c…` → `48ee8f…`). Checksums verify only same-platform regeneration. | Document as "regenerate-only, platform-specific hash"; compare features within a tolerance. | No |

---

## 3. Status of F1–F7 and the re-checked `final_verification.md` claims

| Item | Status |
|---|---|
| F1 | **Confirmed**, and worse than stated: units start above rating at 1.2×, not only Pmax |
| F2 | **Confirmed**. Raw pre-clip excess 5.5e-3 pu |
| F3 | **Confirmed**. Headroom 813 MW at 1.1× and 216 MW at 1.2× (prompt estimate: 838 / 219) |
| F4 | **Confirmed** |
| F5 | **Confirmed** |
| F6 | **Confirmed** |
| F7 | **Confirmed real** |

| final_verification item | Claimed | Re-check |
|---|---|---|
| §1-1 / DoD-1 clean-clone reproduction | PASS | **Partly wrong.** Fails at `pip install -r requirements.lock` (F4). With the pin fixed, `run_all` exits 0 and Ridge/conformal/classifier numbers reproduce, but DT/MLP drift across platforms (N1). |
| §1-2 / DoD-2 274 tests | PASS | **Confirmed**: 274 passed. The documents' 274 comes from `pytest --collect-only` in `build_summary.py:313`. |
| §1-3 / DoD-3 byte-for-byte sync | PASS | **Confirmed** |
| §1-4 mutation check | PASS | **Confirmed**: exit 1 on a mutated value |
| §1-5 four-document parity | PASS | **Confirmed** for numbers rendered from the same summary. Committed PDFs carry the same 3–4 dp numbers as the markdown (176 of 178 match; the 2 misses are format-only). |
| §1-6 Holm claims | PASS | **Confirmed**: 0 label mismatches across all four stats tables, and each n.s. is labelled. Fragile across platforms (N1). |
| §1-7 / DoD-5 turbine limits, 0 violations | PASS | **Wrong as evidence.** Circular check (F2); nameplate exceeded in 238 scenarios (F1). Arrest before 10 s at m = 0.20 is confirmed under the shipped limits (max t_nadir 3.7 s, 0 non-arresting). |
| §1-8 zero leakage | PASS | **Confirmed** for `run_experiments.py:337-404`, `threshold_validation.py:352`, conformal (`calibrated_gb.py:236-267`, train → val only) and grouped CV (`grouped_cv.py:429-460`, disjointness asserted, nested α inside the fold) |
| §1-9 32/32 references | PASS | **Partly wrong**: [31] DOI is dead (N2); the other 26 DOIs match Crossref, and the 5 book/NeurIPS references are standard |
| §1-11 forbidden terminology | PASS | **Partly wrong**: "guaranteeing", "genuine", "0 violations" remain (N3) |
| §1-12 CERC IEGC attribution | PASS | **Not independently verified** against the gazette text. The UFLS 49.4 Hz Stage-1 value is plausible; I could not confirm the "Annexure-2 49.50 Hz floor" wording. |
| §1-14 manifest SHA "shipped files" | PASS | **Misleading**: the raw files are not shipped, and the hash is platform-specific (N10) |

---

## 4. Impact of the nameplate fix (F1–F3)

All 750 grid scenarios were re-simulated with the shipped engine, patching only `Pmax` at construction.

- **shipped**: `1.2·Pm0`.
- **cap**: `min(1.2·Pm0, S)`. This forces bus 33 below its pre-fault dispatch at 1.2× load, so it is not a fair variant.
- **cap+floor**: `max(min((1+m)·Pm0, S), Pm0)`. This is the minimal fix with no redispatch.

| Margin | Mode | Scen. with Pm > S | Non-arresting (t_nadir ≥ 9.98 s) | Insecure (< 49.50 Hz) | Min nadir (Hz) | Median nadir (Hz) |
|---|---|---|---|---|---|---|
| 20% | shipped | 238 | 0 | 447 | 48.210 | 49.4223 |
| 20% | cap+floor | 150 (all at 1.2×, from Pm0 > S) | **123** (all at 1.2×) | 485 | **44.111** | 49.3497 |
| 15% | shipped | 233 | 3 | 447 | 47.700 | 49.4223 |
| 15% | cap+floor | 150 | 127 | 485 | 44.090 | 49.3484 |
| 10% | shipped | 234 | 63 | 447 | 45.310 | 49.4218 |
| 10% | cap+floor | 150 | 188 | 485 | 44.023 | 49.3432 |

At 20%: 161 nadirs move by more than 1 mHz (150 at 1.2× load, 11 at 1.1×; maximum 4.6 Hz), and **38 security labels flip, all at 1.2×**. The hard cap without a floor gives 124 non-arresting cases.

**Does the reserve-sweep conclusion survive?** In part. "Lower reserve causes more saturation and nonlinearity, which favours trees" still holds qualitatively. "20% guarantees arrest across all 750" does not: once ratings are enforced, every non-arresting case sits at the 1.2× load level, where the system is not N-1 secure at any margin.

**Recommendation: fix, not just disclose.**

1. Cap at nameplate and add the validator check from F2.
2. Drop 1.2× load from the grid, or redispatch it so every unit starts at or below about 0.9·S. Under N-1 that operating point cannot be secured within ratings, so it is not a realistic contingency set.
3. Regenerate everything.

With 1.2× removed, the shipped and capped runs agree on 0 non-arresting cases at 20% (all 123 sit at 1.2×). Most headline numbers should then move only through the smaller dataset (600 scenarios) and the different OOD-Load split. That is a Phase 2 decision because it changes the dataset size and every number.

The fallback is to keep the data and state plainly that "nameplate ratings are not enforced; 238 / 750 scenarios exceed unit MVA rating by up to 174 MW", and remove "guaranteeing". That is defensible but weak in front of a power-systems examiner.

---

## 5. Viva questions a hostile examiner would ask

| # | Question | Can the repo answer it today? |
|---|---|---|
| 1 | "Your 39-bus units exceed their nameplate rating. How is a 1,200 MW output from a 1,000 MVA machine physical?" | **No** (F1) |
| 2 | "Your validator reports 0.0 excess. Can that check ever fail?" | **No** (F2) |
| 3 | "Is the system N-1 secure at 1.2× load? You call 20% reserve a guarantee." | **No** (F3, N3) |
| 4 | "Ridge at 3 mHz beats every nonlinear model. Isn't the test set just interpolation between training points?" | Partly: grouped CV (LOGO 4.1 mHz) is the primary evidence, but 52/52 ID-test scenarios share gen and loss with train (N7) |
| 5 | "Isotonic Brier is exactly 0. Would you send a probability of 1.0 to an operator?" | **Weak** (N5) |
| 6 | "Real detectors take 100–200 ms. Your model then misses 74% of insecure cases. Why is that not in the abstract?" | Partly (N4) |
| 7 | "Renewable penetration halves inertia but leaves synchronous MW output unchanged. What does it physically represent?" | Yes: disclosed as Approach B, needs a crisp verbal answer (N9) |
| 8 | "If I rerun this on my laptop, do I get your tables?" | Partly: needs the lock fix (F4); DT/MLP and one Holm flag change (N1) |
| 9 | "Conformal coverage on OOD: does the guarantee hold under shift?" | Yes: the paper limits the guarantee to ID/exchangeable data and reports OOD coverage separately. Keep the N = 70 calibration size beside every coverage figure. |
| 10 | "Which IEGC clause sets 49.50 Hz?" | Probably: cited as Annexure-2, but not independently verified here |

---

## 6. Left unresolved by this audit

- I did not verify the CERC IEGC 2023 clause text against the gazette.
- I did not render or inspect PDFs page by page; I compared extracted text only.
- The nameplate study used `S_mva` as the MW limit. A power-factor-correct MW limit would make F1 and F3 worse.
- I did not run a delay-augmented training experiment for N4.

---

## 7. Final verification after regeneration

This section supersedes the previous Phase 2 status; historical sections above describe the earlier tree. See `final_verification.md` for the current disposition.

### Changes and previously unresolved items

1. **CERC citation:** templates and verified-reference records cite IEGC 2023 Reg. 29(12) Stage-1 UFLS plus the nadir margin proposed in the draft explanatory memorandum; final Reg. 30 leaves the reference-contingency inertia requirement to NLDC. The earlier Annexure/Table attribution is removed.
2. **Offline PDF build:** the Chromium builder uses vendored marked.js and MathJax, with source URLs, versions and SHA-256 records in `docs/vendor/README.md`, and blocks network requests. `make pdfs` exposes the builder.
3. **Content provenance:** manifest and summary carry an LF-normalized source fingerprint and git dirty state. Git fields become `"unknown"` outside a checkout. The fingerprint identifies the producing source even when artifacts were generated before the commit.
4. **Rating-basis sensitivity:** shipped simulations use MVA nameplate limits; the reserve study compares these with power-factor-correct MW capability. The sensitivity tables and paper limitation are driven by the summary.
5. **Delay-augmented training:** calibrated Ridge (Platt, delay-augmented) is trained on delayed windows and reported in the paper, slides, guide, README and detection-delay figure.
6. **Cross-platform determinism:** feature and label quantization, including nadir/loss and time-label rounding, is implemented at production sites; scalar minimization uses the tighter tolerance. This round regenerated every artifact from that source.
7. **Significance wording:** the renderer's `:sig` format derives prose from the computed boolean flag; Ridge-versus-MLP/SVR wording and tests use that flag.
8. **Regression coverage:** provenance, validator mutations, quantization and rating-basis tests are included in the full suite.

### Executed verification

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

### LINUX COMPARISON

The comparison uses equal source fingerprints and compares every summary section except `environment`. Keys containing `infer_ms`, `_ms`, `latency` or `frame_fraction`, plus `artifacts.test_count` and `unit_test_count`, are excluded as requested. CSV comparison first reports byte differences, then distinguishes line endings from content changes.

All feature, metadata and label columns match exactly; the feature CSV is byte-identical after CRLF/LF normalization. DT and RF now match in the compared summary, as do Ridge, GBDT, HistGBDT, SVR predictive metrics, classifiers, conformal intervals, OOD summary, noise and detection-delay sections. Remaining model-result differences are MLP and downstream statistics/selection. Holm correction also changes adjusted values for SVR (ID) and the analytical baseline (OOD), although their predictive metrics match. MLP's OOD Holm significance flag differs; the rendered prose follows the current Windows flag.

The raw aggregate hash and a last-bit governor overshoot diagnostic differ. Learning-curve and multiseed CSV calibration aggregates have tiny floating-point differences; the limitations CSV embeds the OS and timing. These are explicitly retained below rather than described as total cross-platform identity. No Linux output was copied into the repository.

<details>
<summary>Complete comparison command output</summary>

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

### Remaining limitations

- **MLP platform sensitivity:** identical features and labels do not make MLP fitting, selected hyperparameters, grouped-CV results or reserve-study rankings identical. The OOD Ridge-versus-MLP significance flag differs between platforms; Windows results are the shipped reference. MLP iteration-limit warnings remain disclosed.
- **Raw simulation bit identity:** raw trajectory aggregate hashes differ, and the maximum raw governor overshoot differs in the last bits. Raw hashes attest to the local dataset; they do not establish cross-platform bit identity. Learning-curve/multiseed calibration CSVs also retain tiny floating-point drift.
- **Research scope:** the benchmark remains simulation-based, with the modeling and deployment limitations in the rendered documents. Quantifying MW capability and adding delay-augmented training close the earlier missing-experiment items; they do not establish field protection certification.

The earlier unresolved CERC attribution, network-dependent PDF build, missing delay-augmented experiment and unquantified MW-versus-MVA sensitivity are closed by the implemented changes and this regenerated run. Reference text was not independently re-browsed in this round. A separate fresh Windows environment was not installed: this round used the required project venv and the supplied Linux run. The recorded git commit/dirty fields describe the precommit run; source fingerprint equality closes the content-provenance issue without misrepresenting those fields as a later commit.
