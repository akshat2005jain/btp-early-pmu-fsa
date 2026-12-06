"""Single-source-of-truth & documentation consistency tests (Task 2)."""

from __future__ import annotations

import copy
import json
import math
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_summary import REQUIRED_TABLES, build_summary, validate_summary
from render_docs import (
    DOC_TARGETS,
    check_all_docs,
    load_summary,
    render_all_docs,
    render_template_text,
)

SUMMARY_PATH = PROJECT_ROOT / "results" / "summary.json"

# Minimal, explicitly documented allowlist strictly for fixed domain, IEEE 39-bus,
# configuration, section-numbering, and citation/literature constants.
# NEVER add empirical experimental metrics, dataset/test/table/figure counts, CIs,
# p-values, latencies, or error values to this allowlist.
DOMAIN_AND_CONFIG_ALLOWLIST: Set[str] = {
    # IEEE 39-bus 10-machine 50 Hz benchmark topology & nameplate constants
    "39", "10", "46", "3", "19", "9", "15", "30", "31", "32", "33", "34", "35", "36", "37", "38",
    "1", "2", "4", "5", "6", "7", "8", "11", "12", "13", "14", "16", "17", "18", "20", "21", "22",
    "23", "24", "25", "26", "27", "28", "29", "345", "138",
    "50", "50.0", "50.000", "50.0000", "49.5", "49.50", "49.40", "49.49", "45.0", "50.5", "48.5",
    "49.900", "50.050", "49.00", "48.80",  # CERC IEGC 2023 Reg. 30 & Reg. 29(12) UFLS stages
    "100", "100.0", "350", "650", "700",
    "800", "1000", "1,000", "1200", "1,200",
    "314.159", "314.16",  # omega_0 = 2 * pi * 50 Hz
    "42.0", "500", "500.0", "782.7",  # Bus-39 regional vs macro-intertie inertia
    "0.0400", "0.0060",  # Bus-39 X'_d regional vs macro-intertie
    "0.05", "4.20", "2.0", "1.0", "1.00", "0.5", "0.50", "1.5", "1.50", "2.00", "3.00", "10.0",
    "0.0", "0", "0.0000", "0.0005", "0.01", "0.1", "0.10", "0.20", "0.30", "0.40", "0.60", "0.70",
    "0.80", "0.90", "0.95", "1.10", "1.20", "0.08", "0.025", "0.975",
    "0.65", "0.8062", "0.3", "31.8",  # post-fault |V|^2>=0.65 floor, Approach B slack bound, 1-sigma Gaussian tail
    "49.20", "49.60", "49.70", "49.80", "49.8",
    # PMU / window / protocol / statistical config constants
    "25", "40", "51", "76", "101", "33.3", "55", "95", "2000", "2,000", "5000", "240", "256",
    "3.9",  # Python 3.9+
    # Document section/slide/citation numbers & literature publication years
    "5.1", "5.2", "5.3", "14.1", "14.2", "14.3", "17.1", "17.2", "17.3",
    "1934", "1950", "1973", "1979", "1989", "1990", "1994", "1999", "2000", "2001", "2002", "2005", "2011", "2014", "2017", "2018", "2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026",
}


def _collect_summary_numeric_tokens(obj: Any, out: Set[str]) -> None:
    """Collect every numeric scalar from summary.json at standard display precisions."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, int):
        out.add(str(obj))
        out.add(f"{obj:,}")
    elif isinstance(obj, float):
        for fmt in ("g", ".0f", ".1f", ".2f", ".3f", ".4f", ".5f", ".6f", ",.0f", ",.1f", ",.2f"):
            out.add(format(obj, fmt))
            out.add(format(abs(obj), fmt))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_summary_numeric_tokens(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_summary_numeric_tokens(v, out)


def _extract_doc_numeric_tokens(doc_rel: str, text: str) -> Set[str]:
    """Strip HTML/CSS/SVG styling, Python boilerplate, paths, and bibliography, returning visible numeric tokens."""
    body = text
    if doc_rel.endswith(".py"):
        # Extract the embedded HTML report template from scripts/generate_project_guide.py
        m = re.search(r'html\s*=\s*"""(.*?)"""', body, flags=re.S)
        assert m is not None, f"Could not locate embedded HTML block in {doc_rel}"
        body = m.group(1)

    if doc_rel.endswith(".html") or doc_rel.endswith(".py"):
        body = re.sub(r"<style\b[^>]*>.*?</style>", " ", body, flags=re.S | re.I)
        body = re.sub(r"<script\b[^>]*>.*?</script>", " ", body, flags=re.S | re.I)
        body = re.sub(r"<svg\b[^>]*>.*?</svg>", " ", body, flags=re.S | re.I)
        body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
        body = re.sub(r"<[^>]+>", " ", body)
        body = re.sub(r"&[a-zA-Z0-9#]+;", " ", body)
    else:
        # Exclude formal IEEE bibliography section (DOIs, volumes, pages, years)
        body = re.sub(r"\n##\s+(?:\d+\.\s+)?References\b.*", "", body, flags=re.S)
        body = re.sub(r"https?://\S+", " ", body)
        body = re.sub(r"0x[0-9a-fA-F]+", " ", body)
        body = re.sub(r"\b[0-9a-f]{32,}\b", " ", body)

    # Strip technical identifiers containing digits (standards, CPUs, scenario IDs, filenames, semvers, scientific exp)
    body = re.sub(r"C37\.118(?:\.\d+)?(?:-\d+)?", " ", body)
    body = re.sub(r"(?:IEC/IEEE\s+)?60255-118-1(?:-\d+)?", " ", body)
    body = re.sub(r"i7-\d+H", " ", body)
    body = re.sub(r"@\s*\d+\.\d+\s*GHz", " ", body)
    body = re.sub(r"scen_[a-zA-Z0-9_]+", " ", body)
    body = re.sub(r"fig\d+[a-z0-9_\-\.]*", " ", body)
    body = re.sub(r"features_t[0-9\.]+s", " ", body)
    body = re.sub(r"\b\d+\.\d+\.\d+\b", " ", body)
    body = re.sub(r"1e-?\d+|10\^\{?-?\d+\}?", " ", body)
    body = re.sub(r"wrap_180", " ", body)
    body = re.sub(r"TGOV1|IEEEG1", " ", body)

    tokens = re.findall(
        r"(?<![A-Za-z0-9_\.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![0-9\.])",
        body,
    )
    return set(tokens)


def find_untraced_numeric_tokens(
    summary: Dict[str, Any],
    doc_texts: Dict[str, str],
) -> Dict[str, List[str]]:
    """Return mapping of doc_rel -> sorted list of numeric tokens not traced to summary or allowlist."""
    allowed = set(DOMAIN_AND_CONFIG_ALLOWLIST)
    _collect_summary_numeric_tokens(summary, allowed)

    untraced: Dict[str, List[str]] = {}
    for doc_rel, text in doc_texts.items():
        tokens = _extract_doc_numeric_tokens(doc_rel, text)
        bad = sorted(
            tok for tok in tokens if tok not in allowed and tok.replace(",", "") not in allowed
        )
        if bad:
            untraced[doc_rel] = bad
    return untraced


def test_summary_json_schema_completeness_and_no_nan_inf():
    assert SUMMARY_PATH.exists(), f"Missing canonical summary file: {SUMMARY_PATH}"
    summary = load_summary(SUMMARY_PATH)

    # Recursive check: no None, NaN, or Inf anywhere
    validate_summary(summary)

    # Required top-level sections
    required_top = {
        "schema_version",
        "environment",
        "dataset",
        "regression",
        "classification",
        "ood",
        "statistics",
        "latency",
        "intervals",
        "noise",
        "sparse_pmu",
        "sampling_rate",
        "threshold_sweep",
        "threshold_validation",
        "grouped_cv",
        "reliability_bins",
        "coi_gap",
        "detection_delay",
        "hyperparameter_tuning",
        "ablation",
        "interpretability",
        "reserve_study",
        "artifacts",
    }
    missing_top = required_top - set(summary.keys())
    assert not missing_top, f"Missing top-level summary sections: {sorted(missing_top)}"

    # Spot-check critical nested schema requirements
    env = summary["environment"]
    for key in (
        "python_version", "numpy_version", "scipy_version", "sklearn_version",
        "pandas_version", "matplotlib_version", "joblib_version", "platform",
        "git_commit_short", "git_commit_full", "git_branch", "generated_at_utc",
        "reserve_margin", "nominal_freq_hz", "security_threshold_hz", "pmu_fps",
    ):
        assert key in env, f"environment missing '{key}'"

    ds = summary["dataset"]
    assert ds["total"] == 750
    assert ds["id"] == 270
    assert ds["ood"] == 480
    assert ds["n_features"] == 14
    assert ds["validation_checks_passed"] == ds["validation_checks_total"] == 15
    assert 0.0 <= ds["max_pm_excess_pu"] <= ds["max_pm_excess_tolerance_pu"]
    assert ds["max_pm_over_nameplate_mw"] == 0.0
    assert ds["nameplate_violations"] == 0
    assert ds["saturated_scenario_count"] > 0
    man_chk14 = json.loads((PROJECT_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))["checks"]["14_pre_nadir_causality_audit"]
    assert ds["check14_exclusions_t2_0s"] == int(man_chk14["windows"]["2.0s"]["n_violating"])
    for split_key in ("train", "val", "test", "train_val", "ood_res", "ood_load", "ood_combined", "ood_all", "total"):
        assert split_key in ds["splits"], f"dataset.splits missing '{split_key}'"
    for k in ("min_hz", "max_hz", "mean_hz", "median_hz"):
        assert k in ds["nadir"]
    for k in ("min_s", "max_s", "post_trip_min_s", "post_trip_max_s"):
        assert k in ds["t_nadir"]

    for rk in ("mean", "physics_sfr", "analytical", "linear", "dt", "rf", "gbdt", "lgbm"):
        rec = summary["regression"]["models"][rk]
        for mk in ("val_mae_hz", "test_mae_hz", "test_mae_mhz", "test_rmse_hz", "test_bias_hz", "test_p95_ae_hz", "test_p99_ae_hz", "test_max_ae_hz", "test_r2", "ci95_low_hz", "ci95_high_hz"):
            assert mk in rec, f"regression.models.{rk} missing '{mk}'"
    for wk in ("w0_5", "w1_0", "w1_5", "w2_0"):
        assert wk in summary["regression"]["windows"]["gbdt_id"]
        assert wk in summary["regression"]["windows"]["gbdt_ood"]

    for ck in (
        "logistic_clf",
        "dt_clf",
        "rf_clf",
        "gbdt_clf",
        "lgbm_clf",
        "calibrated_gb_platt",
        "calibrated_gb_iso",
        "calibrated_ridge_platt",
        "calibrated_ridge_iso",
    ):
        rec = summary["classification"]["models"][ck]
        for mk in ("brier", "ece", "mce", "f1", "precision", "recall", "fpr_secure", "fnr_insecure", "missed_insecure", "false_alarms", "tp", "tn", "fp", "fn", "roc_auc", "pr_auc", "n_cal"):
            assert mk in rec, f"classification.models.{ck} missing '{mk}'"

    res_study = summary["reserve_study"]
    assert res_study["n_minus_1_min_reserve_pct"] == pytest.approx(16.1, abs=0.2)
    for rm_k in ("r10", "r15", "r20", "unlimited"):
        assert rm_k in res_study["margins"], f"reserve_study.margins missing '{rm_k}'"
        rm_rec = res_study["margins"][rm_k]
        assert rm_rec["n_scenarios"] == 750
        for mk_req in ("lowest_nadir_hz", "saturated_scenarios", "non_arresting_count", "ridge_id_mae_hz", "gbdt_id_mae_hz", "physics_sfr_id_mae_hz"):
            assert mk_req in rm_rec, f"reserve_study.margins.{rm_k} missing '{mk_req}'"

    for ok in ("ood_all", "ood_res", "ood_load", "ood_combined"):
        assert ok in summary["ood"]["regimes"]
        assert ok in summary["intervals"]["regimes"]

    for sk in ("regression_vs_gbdt_id", "regression_vs_ridge_id", "regression_vs_ridge_ood", "classification_vs_platt_id"):
        assert sk in summary["statistics"]

    for lk in ("feature_extraction", "inference", "total", "ode_sim"):
        assert lk in summary["latency"]["stages"]
    assert summary["latency"]["frame_budget_ms"] == 20.0
    assert summary["latency"]["frame_fraction_pct"] > 0.0
    assert summary["latency"]["frame_fraction_p99_pct"] > 0.0
    assert "speedup_ratio" not in summary["latency"]

    arts = summary["artifacts"]
    assert arts["table_csv_count"] >= len(REQUIRED_TABLES)
    assert arts["table_md_count"] > 0
    assert arts["figure_count"] == 17
    assert arts["test_count"] >= 241
    assert arts["unit_test_count"] + arts["e2e_test_count"] == arts["test_count"]


def test_render_docs_check_passes_for_all_four_documents():
    ok, diffs, counts = check_all_docs(project_root=PROJECT_ROOT, summary_path=SUMMARY_PATH)
    assert ok, "Drift detected between templates+summary.json and rendered docs:\n" + "\n".join(diffs)
    assert len(counts) == 4
    for out_rel, n_ph in counts.items():
        assert n_ph >= 100, f"Expected substantial templating in {out_rel}, found only {n_ph} placeholders"
        rendered_text = (PROJECT_ROOT / out_rel).read_text(encoding="utf-8")
        assert "{{" not in rendered_text, f"Leftover '{{{{' detected in rendered {out_rel}"

    # Verify CLI --check exits 0
    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "render_docs.py"), "--check"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"render_docs.py --check failed:\n{res.stdout}\n{res.stderr}"

    # Verify rendered generate_project_guide.py compiles cleanly
    py_compile.compile(str(PROJECT_ROOT / "scripts" / "generate_project_guide.py"), doraise=True)


def test_all_empirical_numeric_tokens_in_four_docs_trace_to_summary_json():
    summary = load_summary(SUMMARY_PATH)
    doc_texts = {
        out_rel: (PROJECT_ROOT / out_rel).read_text(encoding="utf-8")
        for _, out_rel in DOC_TARGETS
    }
    untraced = find_untraced_numeric_tokens(summary, doc_texts)
    assert not untraced, (
        "Found numeric tokens in rendered docs not traced to results/summary.json "
        f"(or minimal domain allowlist): {json.dumps(untraced, indent=2)}"
    )

    # Also verify SHA-256 dataset hash in README and Paper matches summary.json
    expected_sha = summary["dataset"]["aggregate_sha256"]
    assert expected_sha in doc_texts["README.md"]
    assert expected_sha in doc_texts["docs/IEEE_BTP_Research_Paper.md"]


def test_deliberate_mutation_binding_propagates_and_triggers_drift_and_token_failures(tmp_path: Path):
    """Mutating metrics in a temp summary.json must update all 4 docs and fail checks on un-rerendered docs."""
    original_summary = load_summary(SUMMARY_PATH)
    mutated = copy.deepcopy(original_summary)

    # Mutate headline metrics present across all 4 rendered documents to unique sentinel values
    orig_frame_pct = original_summary["latency"]["frame_fraction_pct"]
    orig_lat_ms = original_summary["latency"]["stages"]["total"]["median_ms"]

    sentinel_frame_pct = 87.3
    sentinel_lat_ms = 9.8765
    sentinel_gbdt_hz = 0.0193
    sentinel_gbdt_mhz = 19.3

    mutated["latency"]["frame_fraction_pct"] = sentinel_frame_pct
    mutated["latency"]["stages"]["total"]["median_ms"] = sentinel_lat_ms
    mutated["latency"]["variants"]["gbdt_plus_cal_gbdt"]["median_total_ms"] = sentinel_lat_ms
    mutated["regression"]["models"]["gbdt"]["test_mae_hz"] = sentinel_gbdt_hz
    mutated["regression"]["models"]["gbdt"]["test_mae_mhz"] = sentinel_gbdt_mhz
    mutated["regression"]["windows"]["gbdt_id"]["w1_0"]["mae_hz"] = sentinel_gbdt_hz
    mutated["regression"]["windows"]["gbdt_id"]["w1_0"]["mae_mhz"] = sentinel_gbdt_mhz
    mutated["ood"]["regimes"]["id_test"]["gbdt_mae_hz"] = sentinel_gbdt_hz
    mutated["ood"]["regimes"]["id_test"]["gbdt_mae_mhz"] = sentinel_gbdt_mhz
    mutated["noise"]["gbdt"]["s0"]["mae_hz"] = sentinel_gbdt_hz
    mutated["noise"]["gbdt"]["s0"]["mae_mhz"] = sentinel_gbdt_mhz

    mutated_summary_path = tmp_path / "mutated_summary.json"
    mutated_summary_path.write_text(json.dumps(mutated, indent=2), encoding="utf-8")

    # 1. Copy current UN-rerendered docs into tmp_path/stale_out
    stale_out = tmp_path / "stale_out"
    for _, out_rel in DOC_TARGETS:
        dst = stale_out / out_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PROJECT_ROOT / out_rel, dst)

    # --check against stale docs + mutated summary MUST FAIL loudly across ALL 4 docs
    ok, diffs, _ = check_all_docs(
        project_root=PROJECT_ROOT,
        summary_path=mutated_summary_path,
        templates_root=PROJECT_ROOT,
        output_root=stale_out,
    )
    assert not ok, "--check unexpectedly passed on un-rerendered docs after mutating summary.json"
    assert len(diffs) == 4, f"Expected all 4 docs to show drift, got {len(diffs)}"

    cli_check = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "render_docs.py"),
            "--check",
            "--summary",
            str(mutated_summary_path),
            "--templates-root",
            str(PROJECT_ROOT),
            "--output-root",
            str(stale_out),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_check.returncode != 0, "CLI render_docs.py --check must exit non-zero on drift"

    # Numeric-token consistency check on stale un-rerendered docs against mutated summary MUST FAIL on all 4 docs
    stale_texts = {out_rel: (stale_out / out_rel).read_text(encoding="utf-8") for _, out_rel in DOC_TARGETS}
    untraced_stale = find_untraced_numeric_tokens(mutated, stale_texts)
    # A stale original value can only be flagged if it is not ALSO some other value in the mutated
    # summary (e.g. a GBDT MAE of 7.9 mHz that equals the RF MAE). Compute exactly which stale
    # original tokens are untraceable, and require every one of them to be flagged. The byte-for-byte
    # drift check above already covers all 4 docs regardless of such coincidences.
    traced_after = set(DOMAIN_AND_CONFIG_ALLOWLIST)
    _collect_summary_numeric_tokens(mutated, traced_after)
    orig_values = (
        (orig_frame_pct, (1, 2)),
        (orig_lat_ms, (2, 3, 4)),
        (original_summary["latency"]["variants"]["gbdt_plus_cal_gbdt"]["median_total_ms"], (2, 3, 4)),
        (original_summary["regression"]["models"]["gbdt"]["test_mae_hz"], (3, 4)),
        (original_summary["regression"]["models"]["gbdt"]["test_mae_mhz"], (1, 2)),
    )
    orig_tokens = {f"{v:.{d}f}" for v, ds in orig_values for d in ds}
    expected_flags = {}
    for out_rel, text in stale_texts.items():
        present = _extract_doc_numeric_tokens(out_rel, text)
        exp = {t for t in orig_tokens if t in present and t not in traced_after}
        if exp:
            expected_flags[out_rel] = exp
    assert expected_flags, "Mutation is vacuous: no stale original token is untraceable in any doc"
    for out_rel, exp in expected_flags.items():
        flagged = set(untraced_stale.get(out_rel, []))
        assert exp <= flagged, f"Stale tokens {sorted(exp - flagged)} not flagged in {out_rel}"

    # 2. Re-render all 4 templates using mutated summary into tmp_path/fresh_out
    fresh_out = tmp_path / "fresh_out"
    render_all_docs(
        project_root=PROJECT_ROOT,
        summary_path=mutated_summary_path,
        templates_root=PROJECT_ROOT,
        output_root=fresh_out,
    )

    fresh_texts = {out_rel: (fresh_out / out_rel).read_text(encoding="utf-8") for _, out_rel in DOC_TARGETS}
    for out_rel, txt in fresh_texts.items():
        assert f"{sentinel_frame_pct:.1f}" in txt, f"Mutated frame fraction missing in re-rendered {out_rel}"
        assert f"{sentinel_gbdt_mhz:.1f}" in txt, f"Mutated GBDT MAE (mHz) missing in re-rendered {out_rel}"

    # Both --check and numeric-token check MUST PASS on freshly re-rendered docs
    ok_fresh, diffs_fresh, _ = check_all_docs(
        project_root=PROJECT_ROOT,
        summary_path=mutated_summary_path,
        templates_root=PROJECT_ROOT,
        output_root=fresh_out,
    )
    assert ok_fresh, f"Freshly re-rendered mutated docs failed --check: {diffs_fresh}"
    untraced_fresh = find_untraced_numeric_tokens(mutated, fresh_texts)
    assert not untraced_fresh, f"Freshly re-rendered mutated docs had untraced tokens: {untraced_fresh}"


def test_render_template_fails_loudly_on_unknown_none_nan_or_unclosed_placeholder():
    summary = load_summary(SUMMARY_PATH)

    with pytest.raises(KeyError, match="does.not.exist"):
        render_template_text("Metric: {{does.not.exist}}", summary)

    bad_none = copy.deepcopy(summary)
    bad_none["environment"]["custom_none"] = None
    with pytest.raises(ValueError, match="None"):
        render_template_text("Val: {{environment.custom_none}}", bad_none)

    bad_nan = copy.deepcopy(summary)
    bad_nan["environment"]["custom_nan"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        render_template_text("Val: {{environment.custom_nan:.2f}}", bad_nan)

    with pytest.raises(ValueError, match="Unresolved or unclosed"):
        render_template_text("Broken: {{dataset.total", summary)

    with pytest.raises(ValueError, match="Malformed placeholder"):
        render_template_text("Broken: {{bad key with spaces}}", summary)


def test_build_summary_fails_loudly_on_missing_or_nan_table(tmp_path: Path):
    """build_summary must fail loudly if a required table is missing or contains NaN/Inf."""
    # Set up minimal mirrored directory tree pointing to temp tables dir
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    shutil.copy2(PROJECT_ROOT / "configs" / "default_50hz.yaml", cfg_dir / "default_50hz.yaml")

    # Symlink data/, models/, results/figures/ so only results/tables/ is isolated
    (tmp_path / "data").symlink_to(PROJECT_ROOT / "data")
    (tmp_path / "models").symlink_to(PROJECT_ROOT / "models")
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "figures").symlink_to(PROJECT_ROOT / "results" / "figures")
    shutil.copy2(PROJECT_ROOT / "results" / "evaluation_report.md", res_dir / "evaluation_report.md")
    tables_tmp = res_dir / "tables"
    shutil.copytree(PROJECT_ROOT / "results" / "tables", tables_tmp)

    # 1. Missing required table -> FileNotFoundError
    missing_csv = tables_tmp / "nadir_regression.csv"
    backup_text = missing_csv.read_text(encoding="utf-8")
    missing_csv.unlink()
    with pytest.raises(FileNotFoundError, match="nadir_regression.csv"):
        build_summary(project_root=tmp_path, test_count=241, unit_test_count=92, e2e_test_count=149)

    # 2. NaN in required table -> ValueError
    corrupted = re.sub(r"(?<=,)\d+\.\d+(?=,)", "NaN", backup_text, count=1)
    missing_csv.write_text(corrupted, encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        build_summary(project_root=tmp_path, test_count=241, unit_test_count=92, e2e_test_count=149)

    # 3. Inf in required table -> ValueError
    corrupted_inf = re.sub(r"(?<=,)\d+\.\d+(?=,)", "inf", backup_text, count=1)
    missing_csv.write_text(corrupted_inf, encoding="utf-8")
    with pytest.raises(ValueError, match="Inf"):
        build_summary(project_root=tmp_path, test_count=241, unit_test_count=92, e2e_test_count=149)


def test_task4_discrepancy_and_reference_registry_hygiene():
    """Verify Task 4 hygiene: no stale final_audit, accurate tables/dependencies, and verified bibliography."""
    # D19: Stale contradicting final_audit directory must be gone
    assert not (PROJECT_ROOT / "reports" / "final_audit").exists()

    # D21: Unused pandapower must not be listed in pyproject.toml or requirements.txt
    for dep_file in ("pyproject.toml", "requirements.txt"):
        dep_txt = (PROJECT_ROOT / dep_file).read_text(encoding="utf-8").lower()
        assert "pandapower" not in dep_txt, f"Unused pandapower found in {dep_file}"

    # Bonus bugs: canonical_features has real units; limitations_and_assumptions has zero Butterworth/steam-reheat/3rd-order
    import pandas as pd
    df_feat = pd.read_csv(PROJECT_ROOT / "results" / "tables" / "canonical_features.csv")
    assert len(df_feat) == 14
    assert not (df_feat["Unit"].astype(str).str.strip() == "-").any(), "canonical_features still has '-' units"
    assert set(df_feat["Unit"].astype(str).str.strip()) >= {"Hz", "Hz/s", "Hz*s", "deg", "Hz/s^2"}

    lim_txt = (PROJECT_ROOT / "results" / "tables" / "limitations_and_assumptions.md").read_text(encoding="utf-8")
    for forbidden in ("Butterworth", "steam-reheat", "3rd-order", "4.6 mHz ID MAE", "10.6 mHz OOD MAE"):
        assert forbidden not in lim_txt, f"Stale/false claim '{forbidden}' remained in limitations_and_assumptions.md"

    # D22: scenario_id_loss_convention recorded in manifest.json and dataset_quality_report.md
    manifest = json.loads((PROJECT_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    assert "scenario_id_loss_convention" in manifest
    assert "913" in manifest["scenario_id_loss_convention"]
    dq_txt = (PROJECT_ROOT / "results" / "dataset_quality_report.md").read_text(encoding="utf-8")
    n_excl = int(manifest["checks"]["14_pre_nadir_causality_audit"]["windows"]["2.0s"]["n_violating"])
    assert f"PASS with {n_excl} documented exclusion" in dq_txt
    assert "loss830" in dq_txt and "913" in dq_txt

    # D20 + Verified Reference Registry
    ref_json_path = PROJECT_ROOT / "docs" / "references_verified.json"
    ref_md_path = PROJECT_ROOT / "docs" / "references_verified.md"
    assert ref_json_path.exists() and ref_md_path.exists()
    refs = json.loads(ref_json_path.read_text(encoding="utf-8"))
    ref_ids = {r["id"] for r in refs["references"]}
    required_ids = {
        "anderson1990sfr", "milano2017freqdivider", "liu2020analytical",
        "lekshmi2024nadir", "liu2022kpec", "lei2018conformal",
        "romano2019cqr", "holm1979stepdown", "cerc_iegc_2023",
        "jimenez2025neurocomputing", "boronuosi2025rineng",
        "shamseldein2026dsasafetybench", "kilembe2025shap",
        "clopper1934biometrika", "ieee_committee1973turbines",
    }
    assert required_ids.issubset(ref_ids), f"Missing required verified refs: {required_ids - ref_ids}"
    assert "A. Brown" not in (PROJECT_ROOT / "docs" / "IEEE_BTP_Research_Paper.md").read_text(encoding="utf-8")


def test_prose_significance_claims_match_holm_flags():
    """The rendered prose states these significance outcomes in words; fail if a regeneration flips any."""
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    st = summary["statistics"]
    for model in ("gbdt", "rf", "lgbm", "dt", "physics_sfr", "mean", "analytical"):
        assert st["regression_vs_ridge_id"][model]["significant_holm_005"] is True, model
    for model in ("gbdt", "rf", "lgbm", "dt", "svr", "physics_sfr", "analytical"):
        assert st["regression_vs_ridge_ood"][model]["significant_holm_005"] is True, model
    # Ridge-vs-MLP/SVR outcomes are worded from the flag itself ({{...:sig}}), because MLP sits
    # within the noise of Ridge and its test can fall either side of alpha. The prose does claim
    # MLP stays "within a few mHz" of Ridge on OOD-All and that the gap is practically negligible.
    ood_mlp = st["regression_vs_ridge_ood"]["mlp"]
    assert abs(ood_mlp["delta_mae_mhz"]) < 5.0
    assert ood_mlp["practical_significance"].startswith("negligible")
    # Paper: Poly Swing beats Ridge on OOD-All (lower MAE), Ridge beats Poly Swing on ID
    ood_an = st["regression_vs_ridge_ood"]["analytical"]
    assert ood_an["baseline_score"] < ood_an["reference_score"]
    id_an = st["regression_vs_ridge_id"]["analytical"]
    assert id_an["baseline_score"] > id_an["reference_score"]
    cls = st["classification_vs_platt_id"]
    assert cls["calibrated_ridge_iso"]["significant_holm_005"] is True
    assert cls["calibrated_ridge_platt"]["significant_holm_005"] is False
    assert all(
        not v["significant_holm_005"] for k, v in cls.items()
        if k not in ("calibrated_ridge_iso", "calibrated_gb_platt")
    )


def test_sig_word_spec_follows_the_flag():
    import render_docs

    summary = {"a": {"yes": True, "no": False, "num": 0.5}}
    text, _ = render_docs.render_template_text("{{a.yes:sig}} / {{a.no:sig}}", summary)
    assert text == "statistically significant / not statistically significant"
    with pytest.raises(ValueError):
        render_docs.render_template_text("{{a.num:sig}}", summary)


def test_objective1_doc_and_summary_invariants():
    """Verify Objective 1 scientific, provenance, latency, and cross-doc invariants."""
    import hashlib

    summary = load_summary(SUMMARY_PATH)
    cpu_brand = str(summary["environment"]["cpu_brand"]).strip()
    assert cpu_brand and cpu_brand.lower() != "unknown", f"Invalid cpu_brand: {cpu_brand!r}"

    # All 3 explicit online latency variants must be measured and exposed
    variants = summary["latency"]["variants"]
    for vk in ("calibrated_ridge_platt", "calibrated_ridge_platt_lw_conformal", "gbdt_plus_cal_gbdt"):
        assert vk in variants, f"Missing latency variant '{vk}' in summary.json"
        assert variants[vk]["median_total_ms"] > 0.0

    # Both 5-pt instantaneous and 26-pt window OLS ROCOF variance metrics must be exposed
    rocof = summary["noise"]["rocof_ols_vs_2pt"]
    assert rocof["analytical_reduction_5pt_pct"] == pytest.approx(95.0, abs=0.05)
    assert rocof["analytical_reduction_26pt_pct"] == pytest.approx(99.97, abs=0.02)

    # LF-written processed CSV checksums must match data/manifest.json on disk
    manifest = json.loads((PROJECT_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    csv_hashes = manifest.get("checksums_sha256", {}).get("processed", {})
    assert "features.csv" in csv_hashes
    disk_bytes = (PROJECT_ROOT / "data" / "processed" / "features.csv").read_bytes()
    assert b"\r\n" not in disk_bytes, "features.csv must use LF line endings for cross-OS SHA-256 parity"
    assert hashlib.sha256(disk_bytes).hexdigest() == csv_hashes["features.csv"]

    # Check 15 must record saturated_scenario_count and 0 nameplate/Pmax violations
    chk15 = manifest["checks"]["15_turbine_limits_and_nadir_arrest"]
    assert chk15["passed"] is True
    assert chk15["saturated_scenario_count"] == summary["dataset"]["saturated_scenario_count"]
    assert chk15["max_applied_pm_over_pmax_pu"] <= 1e-9

    # Forbidden stale/contradictory strings across all 4 rendered documents
    forbidden = (
        "on unknown",
        "on an unknown",
        "100 Reps, unknown",
        "1 documented non-causal exclusions",
        "1 documented heavy-load exclusions",
        "1 OOD exclusions",
        "zero valve clipping",
        "WRPC",
        "MLP collapses",
        "Collapses on LOGO!",
        "32 DOI-Verified",
        "32 verified references",
    )
    for _, out_rel in DOC_TARGETS:
        txt = (PROJECT_ROOT / out_rel).read_text(encoding="utf-8")
        for phrase in forbidden:
            assert phrase not in txt, f"Forbidden stale phrase {phrase!r} found in {out_rel}"
        # Guard against stray double closing parenthesis typo around practical_significance
        assert "negligible (<5 mHz)))" not in txt and "(<5 mHz)))" not in txt, f"Stray '))' typo in {out_rel}"
