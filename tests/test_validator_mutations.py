"""Every dataset-validator check must be able to fail.

A small clean dataset is generated once. Each case copies it, injects exactly the defect the
check exists to catch, and asserts that this check reports passed=False. Check 15 has its own
injection tests in test_simulation.py (nameplate, raw overshoot, non-arrest).
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pytest

from pmu_fsa.simulation.dataset_validator import (
    EXPECTED_CANONICAL_14_FEATURES,
    validate_dataset,
    write_dataset_quality_report,
)
from pmu_fsa.simulation.ieee39_data import SECURITY_THRESHOLD_HZ
from pmu_fsa.simulation.scenario_generator import ScenarioGenerator, export_raw_and_pmu_scenario

WINDOWS = (0.5, 1.0, 1.5, 2.0)
N_SCEN = 4


def _load(fp: Path):
    with np.load(fp, allow_pickle=True) as z:
        payload = {k: z[k] for k in z.files}
    meta = payload["metadata"].item()
    return payload, meta


def _save(fp: Path, payload, meta) -> None:
    payload["metadata"] = np.array(meta, dtype=object)
    np.savez_compressed(fp, **payload)


def _write_processed(proc_dir: Path, pmu_dir: Path) -> None:
    """A schema-correct processed feature file built from the raw PMU metadata."""
    proc_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sids, parts, y_nadir = [], [], []
    for fp in sorted(pmu_dir.glob("*.npz")):
        _, meta = _load(fp)
        sids.append(str(meta["scenario_id"]))
        parts.append(str(meta["partition"]))
        y_nadir.append(float(meta["ground_truth_nadir"]))
    y_nadir = np.asarray(y_nadir)
    np.savez_compressed(
        proc_dir / "features.npz",
        X=rng.normal(size=(len(sids), 14)),
        y_nadir=y_nadir,
        y_secure=(y_nadir >= SECURITY_THRESHOLD_HZ).astype(int),
        scenario_ids=np.array(sids),
        partitions=np.array(parts),
        feature_names=np.array(EXPECTED_CANONICAL_14_FEATURES),
    )


@pytest.fixture(scope="module")
def clean_dataset(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("clean_ds")
    gen = ScenarioGenerator(fps=50, t_span=(0.0, 6.0), seed=42, reserve_margin=0.20)
    pairs = gen.generate_scenario_batch(
        gen_buses=[30, 38],
        loss_fractions=[1.0, 0.40],
        penetrations=[0.10, 0.50],
        load_scales=[1.00, 1.10],
        max_scenarios=N_SCEN,
        return_raw=True,
    )
    for raw_t, pmu_t in pairs:
        export_raw_and_pmu_scenario(raw_t, pmu_t, root / "raw_sim", root / "raw_pmu")
    _write_processed(root / "processed", root / "raw_pmu")
    return root


def _run(root: Path, expected_n: int = N_SCEN) -> Dict:
    return validate_dataset(
        raw_pmu_dir=root / "raw_pmu",
        raw_sim_dir=root / "raw_sim",
        processed_dir=root / "processed",
        windows=WINDOWS,
        expected_n_scenarios=expected_n,
    )


def test_clean_dataset_passes_all_checks(clean_dataset: Path):
    rep = _run(clean_dataset)
    failed = [k for k, v in rep["checks"].items() if not v["passed"]]
    assert failed == []
    assert len(rep["checks"]) == 15


def _first_pmu(root: Path) -> Path:
    return sorted((root / "raw_pmu").glob("*.npz"))[0]


def _mut_pmu(edit: Callable[[dict, dict], None]) -> Callable[[Path], None]:
    def apply(root: Path) -> None:
        fp = _first_pmu(root)
        payload, meta = _load(fp)
        edit(payload, meta)
        _save(fp, payload, meta)
    return apply


def _mut_processed(edit: Callable[[dict], None]) -> Callable[[Path], None]:
    def apply(root: Path) -> None:
        fp = root / "processed" / "features.npz"
        with np.load(fp, allow_pickle=True) as z:
            payload = {k: z[k] for k in z.files}
        edit(payload)
        np.savez_compressed(fp, **payload)
    return apply


def _rename_id(payload, meta):
    meta["scenario_id"] = meta["scenario_id"] + "_renamed"


def _dup_row(p):
    p["X"] = p["X"].copy()
    p["X"][1] = p["X"][0]


def _nan_channel(payload, meta):
    bf = np.array(payload["bus_frequencies"], dtype=float, copy=True)
    bf[5, :] = np.nan
    payload["bus_frequencies"] = bf


def _bad_units(payload, meta):
    key = "pmu_sys_frequency" if "pmu_sys_frequency" in payload else "coi_frequency"
    payload[key] = np.asarray(payload[key], dtype=float) + 10.0  # 60 Hz-class start on a 50 Hz grid


def _jitter_time(payload, meta):
    ts = np.array(payload["timestamps"], dtype=float, copy=True)
    ts[10] += 0.005
    payload["timestamps"] = ts


def _wrong_fps_meta(payload, meta):
    meta["fps"] = 25.0  # window sample counts no longer match 1/fps


def _nadir_label_off(payload, meta):
    meta["ground_truth_nadir"] = float(meta["ground_truth_nadir"]) + 0.01


def _flip_security(payload, meta):
    meta["is_secure"] = 1 - int(meta["is_secure"])


def _ren_mismatch(payload, meta):
    meta["p_ren_realized"] = float(meta["p_ren_requested"]) + 0.10


def _id_in_ood(payload, meta):
    meta["partition"] = "ood_test" if meta["partition"] != "ood_test" else "train"


def _reorder_features(p):
    p["feature_names"] = np.array(list(EXPECTED_CANONICAL_14_FEATURES)[::-1])


def _nadir_out_of_bounds(payload, meta):
    meta["ground_truth_nadir"] = 30.0
    meta["is_secure"] = 0


def _nadir_inside_window(payload, meta):
    meta["ground_truth_t_nadir"] = float(meta["t_disturb"]) + 0.8  # before the 1.0 s window closes


def _drop_sim_file(root: Path) -> None:
    sorted((root / "raw_sim").glob("*.npz"))[0].unlink()


def _pm_exceeds_pmax_below_nameplate(root: Path) -> None:
    """Mutate applied Pm above Pmax_post_pu while staying strictly below S_mva nameplate."""
    for fp in sorted((root / "raw_sim").glob("*.npz")):
        payload, meta = _load(fp)
        pmax_post = np.asarray(meta["Pmax_post_pu"], dtype=float)
        s_rating = np.asarray(meta["S_rating_pu"], dtype=float)
        candidates = np.flatnonzero((pmax_post > 0.0) & (pmax_post + 0.05 < s_rating))
        if candidates.size > 0:
            j = int(candidates[0])
            pm = np.array(payload["generator_powers"], dtype=float, copy=True)
            pm[-1, j] = 0.5 * (float(pmax_post[j]) + float(s_rating[j]))
            assert pm[-1, j] > pmax_post[j] + 1e-3 and pm[-1, j] < s_rating[j] - 1e-3
            payload["generator_powers"] = pm
            _save(fp, payload, meta)
            return
    raise AssertionError("No candidate unit with Pmax_post_pu < S_rating_pu found in clean_dataset")


def _pm_exceeds_capability_below_nameplate(root: Path) -> None:
    """Mutate a capability-basis scenario so Pm > P_capability_pu while Pm < S_rating_pu."""
    fp = sorted((root / "raw_sim").glob("*.npz"))[0]
    payload, meta = _load(fp)
    pmax_post = np.asarray(meta["Pmax_post_pu"], dtype=float)
    s_rating = np.asarray(meta["S_rating_pu"], dtype=float)
    j = int(np.flatnonzero(pmax_post > 0.0)[0])
    # Set capability below nameplate and push Pm above capability while staying <= Pmax & < S_rating.
    p_cap = np.array(meta["P_capability_pu"], dtype=float, copy=True)
    pm = np.array(payload["generator_powers"], dtype=float, copy=True)
    p_cap[j] = max(0.1, float(pm[-1, j]) - 0.10)
    assert p_cap[j] < float(pm[-1, j]) < float(s_rating[j])
    meta["rating_basis"] = "capability"
    meta["P_capability_pu"] = [float(x) for x in p_cap]
    _save(fp, payload, meta)


CASES = [
    ("1_duplicate_scenario_ids", _mut_pmu(_rename_id), N_SCEN),
    ("2_missing_scenarios", _drop_sim_file, N_SCEN),
    ("3_duplicate_feature_rows", _mut_processed(_dup_row), N_SCEN),
    ("4_nan_inf_and_channel_separation", _mut_pmu(_nan_channel), N_SCEN),
    ("5_frequency_angle_rocof_units", _mut_pmu(_bad_units), N_SCEN),
    ("6_uniform_sampling_intervals", _mut_pmu(_jitter_time), N_SCEN),
    ("7_expected_window_sample_counts", _mut_pmu(_wrong_fps_meta), N_SCEN),
    ("8_valid_coi_nadir_labels", _mut_pmu(_nadir_label_off), N_SCEN),
    ("9_security_label_consistency", _mut_pmu(_flip_security), N_SCEN),
    ("10_renewable_penetration_consistency", _mut_pmu(_ren_mismatch), N_SCEN),
    ("11_zero_partition_overlap_and_window_consistency", _mut_pmu(_id_in_ood), N_SCEN),
    ("12_canonical_14_feature_ordering", _mut_processed(_reorder_features), N_SCEN),
    ("13_physical_target_bounds", _mut_pmu(_nadir_out_of_bounds), N_SCEN),
    ("14_pre_nadir_causality_audit", _mut_pmu(_nadir_inside_window), N_SCEN),
    ("15_turbine_limits_and_nadir_arrest", _pm_exceeds_pmax_below_nameplate, N_SCEN),
]


@pytest.mark.parametrize("check_key, mutate, expected_n", CASES, ids=[c[0] for c in CASES])
def test_each_validator_check_can_fail(clean_dataset: Path, tmp_path: Path, check_key, mutate, expected_n):
    work = tmp_path / "ds"
    shutil.copytree(clean_dataset, work)
    mutate(work)
    rep = _run(work, expected_n)
    assert rep["checks"][check_key]["passed"] is False, rep["checks"][check_key]
    assert rep["all_passed"] is False


def test_check15_capability_violation_and_fast_mode_markdown(clean_dataset: Path, tmp_path: Path):
    work_cap = tmp_path / "ds_cap"
    shutil.copytree(clean_dataset, work_cap)
    _pm_exceeds_capability_below_nameplate(work_cap)
    rep_cap = _run(work_cap, N_SCEN)
    chk15 = rep_cap["checks"]["15_turbine_limits_and_nadir_arrest"]
    assert chk15["passed"] is False
    assert chk15["nameplate_violations"] >= 1
    assert any("pm_over_capability_mw" in e for e in chk15["errors"])

    work_fast = tmp_path / "ds_fast"
    shutil.copytree(clean_dataset, work_fast)
    fp = sorted((work_fast / "raw_sim").glob("*.npz"))[0]
    payload, meta = _load(fp)
    meta["synthetic_fast_mode"] = True
    _save(fp, payload, meta)
    rep_fast = _run(work_fast, N_SCEN)
    assert rep_fast["checks"]["15_turbine_limits_and_nadir_arrest"]["synthetic_fast_mode_skipped"] == 1
    md_path = tmp_path / "quality.md"
    man_path = tmp_path / "manifest.json"
    write_dataset_quality_report(rep_fast, md_path, man_path)
    assert "synthetic_fast_mode_skipped=1" in md_path.read_text(encoding="utf-8")
