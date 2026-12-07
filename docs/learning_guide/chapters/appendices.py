"""Appendices A (Notation & Glossary), B (Live Tracked-File Inventory), C (Live AST API Reference), and D (34-Entry Verified IEEE Bibliography)."""
from __future__ import annotations

from typing import Any, Dict, List


def _esc_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _render_appendix_a(ctx: Dict[str, Any]) -> str:
    return r"""# Appendix A — Complete Notation, Symbols & Units Reference + Plain-English Glossary

## A.1 Mathematical Symbols & Physical Units Reference

| Symbol | Units | Plain-English Meaning |
|---|---|---|
| $f_0$, $f(t)$ | $\text{Hz}$ | Nominal grid frequency ($50.000\text{ Hz}$) and instantaneous frequency at time $t$ |
| $\omega_0 = 2\pi f_0$ | $\text{rad/s}$ | Nominal synchronous electrical angular velocity ($314.159\text{ rad/s}$) |
| $\Delta\omega_i = (f_i - f_0)/f_0$ | $\text{pu}$ | Per-unit rotor speed deviation of generator $i$ ($-0.01\text{ pu} = -0.50\text{ Hz}$) |
| $\delta_i(t)$ | $\text{rad}$ | Internal synchronous rotor electrical angle of generator $i$ |
| $f_{\text{COI}}(t)$ | $\text{Hz}$ | Inertia-weighted Center-of-Inertia system frequency (ground-truth label source) |
| $f_{\text{sys,pmu}}(t)$ | $\text{Hz}$ | Bus-count area-weighted wide-area frequency reconstructed strictly from PMUs |
| $f_{\text{nadir}}, t_{\text{nadir}}$ | $\text{Hz}, \text{s}$ | Minimum post-fault COI frequency and its exact continuous arrival time (Brent refined) |
| $f_{\text{secure}}$ | $\text{Hz}$ | Regulatory security floor ($49.50\text{ Hz}$, CERC IEGC 2023 Annexure-2 Clause 6(b)) |
| $t_0, T_{\text{obs}}, t_{\text{lead}}$ | $\text{s}$ | Disturbance inception ($1.0\text{ s}$), causal observation window ($1.0\text{ s}$), warning lead time $t_{\text{nadir}} - (t_0 + T_{\text{obs}})$ |
| $S_{\text{base}}, S_i$ | $\text{MVA}$ | System power base ($100.0\text{ MVA}$) and generator $i$ apparent nameplate rating |
| $P_{m,i}, P_{e,i}, P_{\max,i}$ | $\text{pu}$ (or $\text{MW}$) | Generator mechanical power state, electrical power output, and spinning-reserve ceiling |
| $Q_0, P_{\text{cap}}$ | $\text{MVAR}, \text{MW}$ | Pre-fault reactive output and strict active capability $\sqrt{S_i^2 - Q_{0,i}^2}$ |
| $H_i, H_{\text{tot}}$ | $\text{s}$ | Unit and fleet rotational inertia constants on $100\text{ MVA}$ base ($H_{\text{tot}} = 324.7\text{ s}$) |
| $D_i, R_i, R_{\text{sys},i}, T_{g,i}$ | $\text{pu}, \text{pu}, \text{pu}, \text{s}$ | Damping ($2.0$), machine droop ($0.05$), system-base droop, 1st-order governor lag ($4.20\text{ s}$) |
| $m$ | — | Dispatch-relative spinning reserve margin ($0.20$ primary; swept $0.10, 0.15, 0.20, \text{None}$) |
| $\eta_s, p_{\text{ren}}, \lambda_s$ | — | Outage fraction $\{0.40, 0.70, 1.00\}$, target RES share $[0.10, 0.50]$, load scale $[0.70, 1.10]$ |
| $\alpha$ (RES) / $\alpha$ (Ridge / Conformal) | — | Non-slack RES derating factor / Ridge L2 penalty / conformal miscoverage rate ($0.05$) |
| $E'_i, X'_{d,i}$ | $\text{pu}$ | Classical constant internal transient EMF and $d$-axis transient reactance |
| $\mathbf{Y}_{\text{bus}}, \mathbf{Y}_{\text{red}}, \mathbf{K}$ | $\text{pu}$ | $39 \times 39$ network admittance, $10 \times 10$ Kron-reduced admittance, $39 \times 10$ voltage map |
| $\omega_n, \zeta$ | $\text{rad/s}, \text{—}$ | Aggregate 2nd-order SFR natural frequency and damping ratio |
| $\mathbf{x}_s \in \mathbb{R}^{14}, \mathbf{z}_s$ | mixed / — | Raw 14-feature causal vector and train-standardized feature vector |
| $A, B, \tau$ | $\text{Hz}^{-1}, \text{—}, \text{—}$ | Platt sigmoid slope/intercept and OOF-locked probability safety decision cutoff ($0.66$) |
| $\hat{q}, \gamma, \bar{d}_5(\mathbf{x}), \hat{\sigma}(\mathbf{x})$ | $\text{Hz}, \text{—}, \text{—}, \text{—}$ | Conformal quantile, k-NN scale weight, mean 5-NN distance, local difficulty multiplier |
| $p_{\text{Holm}}, \text{FNR}_{\text{CP95}}$ | — | Holm-adjusted two-sided permutation $p$-value and Clopper–Pearson 95% FNR upper bound |

## A.2 Plain-English Glossary

- **Active Power ($P$, MW):** Real work-performing power whose imbalance directly speeds up or slows down grid frequency.
- **Anti-Windup (Post-Lag Non-Windup Limit):** Control rule freezing $\dot{P}_m = 0$ when a turbine valve hits $[0, P_{\max}]$ so the internal state cannot drift endlessly past physical limits.
- **Approach B (Uniform RES Derating):** Modeling converter-interfaced renewables by uniformly scaling non-slack synchronous $(H, D, R^{-1})$ by $(1-\alpha)$ at fixed pre-fault dispatch.
- **Brier Score:** Mean squared error between predicted security probability and binary truth $\frac{1}{N}\sum(\hat{p}_i - y_i)^2$ (lower is better).
- **Center of Inertia (COI):** Inertia-weighted average speed of all online synchronous generators; the physical gold standard for grid-wide frequency.
- **Channel Firewall:** Strict separation keeping internal rotor ODE states (`data/raw_sim/`) isolated from observable bus PMU waveforms (`data/raw/`).
- **Clopper–Pearson Bound:** Exact conservative binomial confidence limit quantifying worst-case true miss rate even when zero misses occur in finite samples.
- **Conformalized Quantile Regression (CQR):** Distribution-free conformal calibration applied to lower/upper quantile regression predictions.
- **Contingency ($N-1$):** Sudden loss of a single major grid component (here, a synchronous generator tripping off-line).
- **Droop ($R$):** Proportional speed-governor slope dictating how much extra mechanical power a generator supplies per unit drop in frequency.
- **Expected Calibration Error (ECE):** Weighted average mismatch between predicted probabilities and observed event frequencies across 10 bins.
- **Frequency Divider:** Physical law (`[25]`) showing bus frequencies are electrical-distance-weighted averages of generator speeds, causing the $3.17\text{ mHz}$ PMU-vs.-COI gap.
- **Frequency Nadir ($f_{\text{nadir}}$):** Lowest frequency reached after a power loss before governor response arrests the fall.
- **Grouped Cross-Validation (`LOGO`/`LOLO`/`LORO`):** Holding out entire generators, outage fractions, or RES levels per fold to test genuine structural generalization.
- **Holm–Bonferroni Adjustment:** Step-down multiple-testing correction preventing false discoveries when comparing many models simultaneously.
- **Inertia ($H$):** Kinetic energy stored in spinning steel generator rotors that cushions sudden power deficits.
- **Isotonic Regression (PAVA):** Non-parametric monotonic step-function calibration via Pool-Adjacent-Violators; saturates to 0/1 on small calibration sets.
- **Kron Reduction:** Algebraic elimination (Schur complement) reducing a 39-bus network to a $10 \times 10$ generator-only admittance matrix.
- **Leaf-Floor Clipping:** Failure of tree models (CART/RF/GBDT/HGB) to extrapolate below the lowest nadir observed in their training leaves.
- **Locally-Weighted Split Conformal Prediction:** Distribution-free 95% prediction interval whose width scales adaptively with 5-NN distance from training data.
- **Matched-Noise Training:** Training a model on synthetic noisy PMU streams matching the test noise level to prevent collinearity amplification.
- **Out-of-Distribution (OOD):** Evaluation scenarios outside the training operating envelope (here $40\text{–}50\%$ RES and $0.70\text{–}0.80\times$ light load).
- **Out-of-Fold (OOF) Predictions:** Honest predictions made on each training fold by a model that never saw that fold—used for leak-free Platt/PAVA calibration and $\tau$ locking.
- **Per-Unit (`pu`):** Dimensionless normalization dividing all powers by $S_{\text{base}} = 100\text{ MVA}$ and voltages by bus nominal kV.
- **Phasor Measurement Unit (PMU):** GPS-synchronized substation sensor streaming voltage phasors and frequency at $50\text{ fps}$ ($20\text{ ms}$/frame).
- **Platt Scaling:** Smooth 2-parameter logistic sigmoid converting continuous nadir predictions into well-behaved probabilities.
- **ROCOF:** Rate of Change of Frequency ($df/dt$, $\text{Hz/s}$), estimated here via noise-suppressing causal 5-point backward OLS and window OLS.
- **Single Source of Truth (SSOT):** Architectural rule that all rendered docs pull metrics deterministically from `results/summary.json`.
- **`source_tree_sha256`:** Content-based cryptographic fingerprint across all 42 result-source files verifying artifact provenance.
- **Spinning Reserve:** Synchronized online turbine headroom immediately available to arrest a frequency drop before valve saturation.
- **Strict Pre-Nadir Causality:** Requirement that $t_0 + T_{\text{obs}} < t_{\text{nadir}} - 10^{-6}\text{ s}$ so zero future information enters the prediction.
- **Under-Frequency Load Shedding (UFLS / UFR):** Automated emergency disconnection of consumer feeders (CERC Stage-1 at $49.40\text{ Hz}$) to stop total grid collapse.
"""


def _file_role(path: str) -> str:
    if path.startswith("configs/"):
        return "Canonical 50 Hz benchmark configuration"
    if path.startswith("src/pmu_fsa/simulation/"):
        return "Physics simulation, IEEE 39-bus, RES, PMU & 15-check validator"
    if path.startswith("src/pmu_fsa/features/"):
        return "Strict pre-nadir causal windowing & 14-feature extraction"
    if path.startswith("src/pmu_fsa/models/"):
        return "Regressors, classifiers, Platt/PAVA calibration & conformal UQ"
    if path.startswith("src/pmu_fsa/evaluation/"):
        return "Grouped CV, OOD, noise, delay, COI gap, Holm stats & latency"
    if path.startswith("src/pmu_fsa/pipeline/"):
        return "ExperimentConfig & ExperimentPipeline orchestration"
    if path.endswith("provenance.py"):
        return "Content-based source_tree_sha256 provenance"
    if path.endswith("quantize.py"):
        return "Cross-OS deterministic feature/target quantization"
    if path.startswith("scripts/"):
        return "CLI pipeline, training, evaluation, summary, figure & PDF script"
    if path.startswith("tests/e2e/"):
        return "Five-tier end-to-end verification test suite"
    if path.startswith("tests/"):
        return "Unit, causality, methodology, provenance & SSOT tests"
    if path.startswith("docs/templates/"):
        return "SSOT document template rendered by render_docs.py"
    if path.startswith("docs/vendor/"):
        return "Vendored offline JS library (marked.js / MathJax)"
    if path.startswith("docs/references_verified"):
        return "34-entry CrossRef/DOI/primary-PDF verified bibliography"
    if path.startswith("docs/"):
        return "Rendered manuscript or presentation deliverable"
    if path.startswith("reports/"):
        return "Historical / master-audit verification record"
    if path == "data/manifest.json":
        return "SHA-256 checksums for all 1,510 data files & 15/15 checks"
    return "Root project metadata, packaging, build or deliverable file"


def _render_appendix_b(ctx: Dict[str, Any]) -> str:
    tf = ctx["tracked_files"]
    groups = tf["groups"]
    rs_set = set(tf["result_sources"])

    # Summary counts table
    group_meta = [
        ("Root metadata, config & docs", groups.get("root", []) + groups.get("configs", [])),
        ("Core library (`src/pmu_fsa/`)", groups.get("src", [])),
        ("CLI scripts (`scripts/`)", groups.get("scripts", [])),
        ("Automated tests (`tests/`)", groups.get("tests", [])),
        ("Documentation, templates & vendor (`docs/`)", groups.get("docs", [])),
        ("Audit & verification reports (`reports/`)", groups.get("reports", [])),
        ("Data manifest & processed matrices (`data/`)", groups.get("data_meta", []) + groups.get("data/processed", [])),
        ("Trained serialized models (`models/`)", groups.get("models", [])),
        ("Result tables (`results/tables/`)", groups.get("results/tables", [])),
        ("Publication figures (`results/figures/`)", groups.get("results/figures", [])),
    ]
    # Note: results root files (summary.json, evaluation_report.md, dataset_quality_report.md)
    results_root = [f for f in tf["all_files"] if f.startswith("results/") and not f.startswith("results/tables/") and not f.startswith("results/figures/")]
    group_meta.append(("Result top-level summaries (`results/*.{json,md}`)", results_root))

    summary_rows = [f"| {lbl} | {len(flist)} |" for lbl, flist in group_meta]
    summary_rows.append(f"| **Total Git-Tracked Files (`git ls-files`)** | **{tf['total_tracked']}** |")
    summary_table = "\n".join(summary_rows)

    # Individual listing of ALL canonical source, config, script, test, doc, report & root files
    indiv_files = (
        sorted(groups.get("root", []))
        + sorted(groups.get("configs", []))
        + sorted(groups.get("src", []))
        + sorted(groups.get("scripts", []))
        + sorted(groups.get("tests", []))
        + sorted(groups.get("docs", []))
        + sorted(groups.get("reports", []))
        + sorted(groups.get("data_meta", []))
        + sorted(results_root)
    )
    indiv_rows = []
    for f in indiv_files:
        in_rs = "Yes" if f in rs_set else "No"
        indiv_rows.append(f"| `{f}` | {in_rs} | {_file_role(f)} |")
    indiv_table = "\n".join(indiv_rows)

    # Grouped concise listings for repetitive generated artifacts
    proc_list = ", ".join(f"`{p.split('/')[-1]}`" for p in sorted(groups.get("data/processed", [])))
    mod_list = ", ".join(f"`{p.split('/')[-1]}`" for p in sorted(groups.get("models", [])))
    fig_stems = sorted({p.split("/")[-1].rsplit(".", 1)[0] for p in groups.get("results/figures", [])})
    fig_list = ", ".join(f"`{st}.{{png,pdf}}`" for st in fig_stems)
    tbl_csvs = sorted(p.split("/")[-1] for p in groups.get("results/tables", []) if p.endswith(".csv"))
    tbl_mds = sorted(p.split("/")[-1] for p in groups.get("results/tables", []) if p.endswith(".md"))
    tbl_list = ", ".join(f"`{c}`" for c in tbl_csvs)

    return f"""# Appendix B — Complete Tracked-File Inventory (Live from `git ls-files`)

Generated live at commit **`{ctx["git_head_short"]}`** (`{tf["total_tracked"]}` tracked files total; `{tf["result_source_count"]}` files included in `source_tree_sha256`). Repetitive generated binary/table outputs are grouped cleanly in Section B.3 to keep the main listing readable while preserving 100% file-level accounting.

## B.1 Tracked-File Summary by Category

| Category | Tracked Files |
|---|---:|
{summary_table}

## B.2 Individual Listing of Canonical Source, Config, Script, Test, Doc, Report & Manifest Files

| Tracked File Path | In `source_tree_sha256`? | Role |
|---|---:|---|
{indiv_table}

## B.3 Grouped Listing of Repetitive Generated Artifacts

- **`data/processed/` ({len(groups.get("data/processed", []))} files):** {proc_list}.
- **`models/` ({len(groups.get("models", []))} files):** {mod_list}.
- **`results/figures/` ({len(groups.get("results/figures", []))} files = {len(fig_stems)} dual PNG/PDF pairs):** {fig_list}.
- **`results/tables/` ({len(groups.get("results/tables", []))} files = {len(tbl_csvs)} CSV + {len(tbl_mds)} Markdown mirrors):** {tbl_list}.
- **Gitignored Local Simulation Waveforms (reproducible via `scripts/run_simulations.py`):** `data/raw/*.npz` (`750` observable PMU files) and `data/raw_sim/*.npz` (`750` internal rotor-state ODE files), all SHA-256 verified inside `data/manifest.json`.
"""


def _render_appendix_c(ctx: Dict[str, Any]) -> str:
    api = ctx["api_catalog"]
    totals = ctx["api_totals"]

    blocks: List[str] = []
    for mod in api:
        if not mod["classes"] and not mod["functions"]:
            continue
        imports_str = ", ".join(f"`{m}`" for m in mod["internal_imports"]) if mod["internal_imports"] else "Standard library / scientific stack only"
        blocks.append(f"### `{mod['path']}` ({mod['lines']} lines)")
        blocks.append(f"*{_esc_md(mod['doc'])}* **Internal connections:** {imports_str}.\n")

        rows: List[str] = []
        for fn in mod["functions"]:
            sig = _esc_md(fn["signature"])
            if len(sig) > 88:
                sig = sig[:85] + "..."
            rows.append(
                f"| `def {fn['name']}` (L{fn['lineno']}) | `{sig}` | {_esc_md(fn['purpose'])} | {fn['side_effects']} |"
            )
        for cls in mod["classes"]:
            bases = f"({', '.join(cls['bases'])})" if cls["bases"] else ""
            rows.append(
                f"| **`class {cls['name']}{bases}`** (L{cls['lineno']}) | — | {_esc_md(cls['purpose'])} | stateful class ({len(cls['methods'])} methods) |"
            )
            for m in cls["methods"]:
                sig = _esc_md(m["signature"])
                if len(sig) > 88:
                    sig = sig[:85] + "..."
                rows.append(
                    f"| &nbsp;&nbsp;`{cls['name']}.{m['name']}` (L{m['lineno']}) | `{sig}` | {_esc_md(m['purpose'])} | {m['side_effects']} |"
                )

        if rows:
            blocks.append("| Symbol & Line | Signature | Purpose | Side Effects |")
            blocks.append("|---|---|---|---|")
            blocks.extend(rows)
            blocks.append("")

    body = "\n".join(blocks)
    return f"""# Appendix C — Complete Project API Reference (Live Python AST Extraction)

Every project-defined class, method, and top-level function across `src/pmu_fsa/` and `scripts/` is extracted live via Python's `ast` module at commit **`{ctx["git_head_short"]}`**—covering **{totals["modules"]} modules**, **{totals["classes"]} classes**, **{totals["methods"]} methods**, and **{totals["functions"]} top-level functions** (**{totals["total_symbols"]} total symbols**).

{body}
"""


def _render_appendix_d(ctx: Dict[str, Any]) -> str:
    refs = ctx["references"]
    vsum = ctx["refs_doc"]["verification_summary"]
    acc = ctx["access_counts"]

    rows: List[str] = []
    for r in refs:
        num = r["paper_ref"]
        cit = _esc_md(r["ieee_citation"])
        id_str = f"`{r['doi']}`" if r.get("doi") else (f"ISBN `{r['isbn']}`" if r.get("isbn") else f"`{r['url']}`")
        rows.append(f"| **{num}** | {cit} | {id_str} | `{r['access_status']}` |")
    ref_table = "\n".join(rows)

    dropped = ctx["refs_doc"].get("dropped_references", [])
    drop_note = ""
    if dropped:
        d = dropped[0]
        drop_note = f"\n- **Dropped Legacy Entry:** Legacy `{d['legacy_ref']}` ({', '.join(d['authors'])}, {d['year']}, DOI `{d['doi']}`) was verified real (short-circuit TSA dataset) and cleanly dropped from the active paper bibliography because it is never individually cited in the manuscript."

    return f"""# Appendix D — Complete 34-Entry IEEE Verified Bibliography With Access Status

Pulled live from `docs/references_verified.json` (1:1 aligned with `docs/IEEE_BTP_Research_Paper.md`): **{vsum["active_reference_count"]} active verified entries** (**{vsum["doi_verified_count"]} CrossRef/DOI-resolved** + **{vsum["non_doi_verified_count"]} ISBN/arXiv/JSTOR/official-regulatory**; **{vsum["fabricated_papers_found"]} fabricated papers**). Honest audit access breakdown: **`{acc.get("FULL-TEXT INSPECTED", 0)}` `FULL-TEXT INSPECTED`**, **`{acc.get("ABSTRACT/METADATA ONLY", 0)}` `ABSTRACT/METADATA ONLY`**, **`{acc.get("SECONDARY/STANDARD SUMMARY", 0)}` `SECONDARY/STANDARD SUMMARY`**.{drop_note}

| Ref | Complete IEEE Citation | Verified Identifier | Honest Access Status |
|---|---|---|---|
{ref_table}
"""


def render_all_appendices(ctx: Dict[str, Any]) -> str:
    return "\n\n---\n\n".join(
        [
            _render_appendix_a(ctx),
            _render_appendix_b(ctx),
            _render_appendix_c(ctx),
            _render_appendix_d(ctx),
        ]
    )
