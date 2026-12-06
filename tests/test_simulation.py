"""Tests for the 50 Hz IEEE 39-bus dynamic simulator, renewables, and dataset validator."""

from __future__ import annotations

import json

import shutil
from pathlib import Path

import numpy as np
import pytest

from pmu_fsa.features.extractor import CANONICAL_FEATURE_NAMES, FeatureExtractor
from pmu_fsa.simulation.dataset_validator import (
    validate_dataset,
    write_dataset_quality_report,
)
from pmu_fsa.simulation.dynamic_engine import (
    DynamicSimulator,
    compute_kron_reduction,
    solve_power_flow,
)
from pmu_fsa.simulation.ieee39_data import (
    AREA_PARTITION,
    BASE_MVA,
    BUS_TO_AREA,
    DEFAULT_RESERVE_MARGIN,
    GENERATOR_BUSES,
    N_BRANCHES,
    N_BUSES,
    N_GENERATORS,
    NOMINAL_FREQ,
    PHYSICAL_FREQ_BOUNDS,
    SECURITY_THRESHOLD_HZ,
    compute_system_droop_pu,
    get_ieee39_branch_data,
    get_ieee39_bus_data,
    get_ieee39_gen_data,
    get_total_system_inertia,
)
from pmu_fsa.simulation.pmu_recorder import PMUNoiseConfig
from pmu_fsa.simulation.renewables import (
    DEFAULT_DISPLACED_BUSES,
    RenewablePenetrationConfig,
    apply_renewable_displacement,
    compute_effective_inertias,
    summarize_renewable_dispatch,
)
from pmu_fsa.simulation.scenario_generator import (
    ScenarioGenerator,
    assign_scenario_partition,
    classify_ood_regime,
    export_raw_and_pmu_scenario,
    parse_reserve_margin,
)


def test_ieee39_50hz_constants_and_system_droop():
    assert NOMINAL_FREQ == 50.0
    assert SECURITY_THRESHOLD_HZ == 49.50
    assert PHYSICAL_FREQ_BOUNDS == (45.0, 50.5)
    assert BASE_MVA == 100.0
    assert N_BUSES == 39
    assert N_GENERATORS == 10
    assert N_BRANCHES == 46
    assert len(get_ieee39_bus_data()) == 39
    assert len(get_ieee39_branch_data()) == 46
    assert len(BUS_TO_AREA) == 39

    gens = get_ieee39_gen_data()
    assert [g["bus"] for g in gens] == GENERATOR_BUSES
    for g in gens:
        assert g["S_mva"] > 0.0
        assert g["R"] == 0.05
        assert g["R_sys_pu"] == pytest.approx(compute_system_droop_pu(0.05, g["S_mva"]))
        assert g["Tg"] == pytest.approx(4.20)

    with pytest.raises(ValueError, match="positive"):
        compute_system_droop_pu(0.05, 0.0)


def test_macro_intertie_false_vs_true_inertia_and_dynamics():
    gens_reg = get_ieee39_gen_data(macro_intertie=False)
    gens_mac = get_ieee39_gen_data(macro_intertie=True)

    g39_reg = [g for g in gens_reg if g["bus"] == 39][0]
    g39_mac = [g for g in gens_mac if g["bus"] == 39][0]

    assert g39_reg["H"] == pytest.approx(42.0)
    assert g39_reg["Xdp"] == pytest.approx(0.0400)
    assert g39_mac["H"] == pytest.approx(500.0)
    assert g39_mac["Xdp"] == pytest.approx(0.0060)

    assert get_total_system_inertia(macro_intertie=False) == pytest.approx(324.7)
    assert get_total_system_inertia(macro_intertie=True) == pytest.approx(782.7)

    sim_reg = DynamicSimulator(load_scaling=1.0)
    assert sim_reg.macro_intertie is False
    assert sim_reg.H_tot == pytest.approx(324.7)

    sim_mac = DynamicSimulator(load_scaling=1.0, macro_intertie=True)
    assert sim_mac.macro_intertie is True
    assert sim_mac.H_tot == pytest.approx(782.7)

    res_reg = sim_reg.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=35, loss_fraction=1.0, fps=50)
    res_mac = sim_mac.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=35, loss_fraction=1.0, fps=50)

    assert res_reg["metadata"]["ground_truth_nadir"] < res_mac["metadata"]["ground_truth_nadir"]
    idx0 = int(np.searchsorted(res_reg["timestamps"], 1.0))
    dt = res_reg["timestamps"][idx0 + 1] - res_reg["timestamps"][idx0]
    rocof_reg = (res_reg["coi_frequency"][idx0 + 1] - res_reg["coi_frequency"][idx0]) / dt
    rocof_mac = (res_mac["coi_frequency"][idx0 + 1] - res_mac["coi_frequency"][idx0]) / dt
    assert rocof_reg < rocof_mac < 0.0


@pytest.mark.parametrize("load_scale", [0.80, 1.00, 1.20])
def test_nr_power_flow_steady_state_equilibrium_and_balance(load_scale: float):
    V0, p_gen_mw, q_gen_mvar, diag = solve_power_flow(load_scaling=load_scale)
    assert diag["converged"] is True
    assert diag["max_mismatch_pu"] < 1e-10
    assert len(V0) == N_BUSES
    assert len(p_gen_mw) == N_GENERATORS
    assert len(q_gen_mvar) == N_GENERATORS
    assert diag["total_gen_mw"] > diag["total_load_mw"]
    assert 10.0 <= diag["losses_mw"] <= 120.0

    sim = DynamicSimulator(load_scaling=load_scale)
    assert sim.pf_diagnostics["converged"] is True
    assert sim.max_pm0_mismatch_mw < 1e-6

    res = sim.simulate(t_span=(0.0, 2.0), tripped_bus=None, fps=50)
    bus_freq = res["bus_frequencies"]
    coi_freq = res["coi_frequency"]
    bus_rocof = res["bus_rocof"]

    assert bus_freq.shape == (len(res["timestamps"]), N_BUSES)
    assert np.max(np.abs(bus_freq - 50.0)) < 1e-9
    assert np.max(np.abs(coi_freq - 50.0)) < 1e-9
    assert np.max(np.abs(bus_rocof)) < 1e-9
    assert res["metadata"]["ground_truth_nadir"] == pytest.approx(50.0, abs=1e-9)
    assert res["metadata"]["is_secure"] == 1


def test_theoretical_initial_rocof_after_unit_disconnection():
    sim = DynamicSimulator(load_scaling=1.0)
    t_disturb = 1.0
    res = sim.simulate(
        t_span=(0.0, 5.0),
        t_disturb=t_disturb,
        tripped_bus=35,
        loss_fraction=1.0,
        fps=50,
    )

    t = res["timestamps"]
    f_coi = res["coi_frequency"]
    idx0 = int(np.searchsorted(t, t_disturb))
    dt = t[idx0 + 1] - t[idx0]
    sim_initial_rocof = (f_coi[idx0 + 1] - f_coi[idx0]) / dt

    h_post = res["metadata"]["effective_H_post"]
    p_loss_pu = res["metadata"]["active_loss_pu"]
    theo_rocof = -NOMINAL_FREQ * p_loss_pu / (2.0 * h_post)

    rel_error = abs(sim_initial_rocof - theo_rocof) / abs(theo_rocof)
    assert rel_error < 0.02, (
        f"Initial COI ROCOF mismatch: sim={sim_initial_rocof:.5f}, "
        f"theo={theo_rocof:.5f}, rel_error={rel_error:.4f}"
    )


@pytest.mark.parametrize("tripped_bus", [30, 31, 35, 38, 39])
def test_complete_generator_trip_zero_post_electrical_power(tripped_bus: int):
    sim = DynamicSimulator(load_scaling=1.0)
    trip_idx = list(sim.gen_buses).index(tripped_bus)
    res = sim.simulate(
        t_span=(0.0, 4.0),
        t_disturb=1.0,
        tripped_bus=tripped_bus,
        loss_fraction=1.0,
        fps=50,
    )

    meta = res["metadata"]
    assert meta["event_type"] == "complete_generator_trip"
    assert meta["loss_fraction"] == pytest.approx(1.0)
    assert meta["effective_H_post"] == pytest.approx(sim.H_tot - sim.H[trip_idx])

    post_mask = res["timestamps"] >= 1.0
    pe_tripped_post = res["generator_electrical_powers"][post_mask, trip_idx]
    pm_tripped_post = res["generator_powers"][post_mask, trip_idx]

    assert np.max(np.abs(pe_tripped_post)) == 0.0
    assert np.max(np.abs(pm_tripped_post)) == 0.0


def test_partial_loss_scaling_and_coi_vs_bus_nadir():
    sim = DynamicSimulator(load_scaling=1.0)
    trip_idx = list(sim.gen_buses).index(35)

    res_04 = sim.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=35, loss_fraction=0.40, fps=50)
    res_07 = sim.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=35, loss_fraction=0.70, fps=50)
    res_10 = sim.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=35, loss_fraction=1.00, fps=50)

    assert res_04["metadata"]["event_type"] == "partial_generation_loss"
    assert res_07["metadata"]["event_type"] == "partial_generation_loss"
    assert res_04["metadata"]["effective_H_post"] == pytest.approx(sim.H_tot - 0.40 * sim.H[trip_idx])
    assert res_07["metadata"]["effective_H_post"] == pytest.approx(sim.H_tot - 0.70 * sim.H[trip_idx])

    post_mask = res_04["timestamps"] >= 1.0
    assert np.min(np.abs(res_04["generator_electrical_powers"][post_mask, trip_idx])) > 0.5

    n04 = res_04["metadata"]["ground_truth_nadir"]
    n07 = res_07["metadata"]["ground_truth_nadir"]
    n10 = res_10["metadata"]["ground_truth_nadir"]
    assert 50.0 > n04 > n07 > n10 >= 45.0

    coi_post_min = float(np.min(res_10["coi_frequency"][res_10["timestamps"] >= 1.0]))
    bus_post_min = float(np.min(res_10["bus_frequencies"][res_10["timestamps"] >= 1.0]))
    assert res_10["metadata"]["sampled_50fps_nadir"] == pytest.approx(coi_post_min, abs=1e-9)
    assert n10 <= coi_post_min + 1e-12
    assert 0.0 <= res_10["metadata"]["dense_nadir_delta_hz"] < 1e-3
    assert res_10["metadata"]["dense_nadir_delta_hz"] == pytest.approx(coi_post_min - n10, abs=1e-12)
    assert res_10["metadata"]["bus_min_nadir"] == pytest.approx(bus_post_min, abs=1e-9)
    assert res_10["metadata"]["bus_min_nadir"] <= n10 + 1e-6


def test_renewable_penetration_linear_scaling_and_droop_option():
    assert DEFAULT_DISPLACED_BUSES == [30, 32, 33, 34, 35, 36, 37, 38, 39]
    gen_data = get_ieee39_gen_data(macro_intertie=False)

    penetrations = [0.10, 0.20, 0.30, 0.40, 0.50]
    realized = []
    inertias = []
    for p in penetrations:
        cfg = RenewablePenetrationConfig(p_ren=p)
        mod_gens = apply_renewable_displacement(gen_data, cfg, load_scaling=1.0)
        summary = summarize_renewable_dispatch(mod_gens, load_scaling=1.0)
        realized.append(summary["p_ren_realized"])
        inertias.append(summary["h_eff_total"])
        assert abs(summary["p_ren_realized"] - p) < 0.005

    second_diffs = np.diff(realized, n=2)
    assert np.max(np.abs(second_diffs)) < 1e-12
    assert all(inertias[i] > inertias[i + 1] for i in range(len(inertias) - 1))

    mod_10 = apply_renewable_displacement(gen_data, RenewablePenetrationConfig(p_ren=0.30), load_scaling=1.0)
    mod_12 = apply_renewable_displacement(gen_data, RenewablePenetrationConfig(p_ren=0.30), load_scaling=1.2)
    sum_10 = summarize_renewable_dispatch(mod_10, load_scaling=1.0)
    sum_12 = summarize_renewable_dispatch(mod_12, load_scaling=1.2)
    assert sum_12["p_ren_realized"] == pytest.approx(sum_10["p_ren_realized"], abs=1e-12)
    assert sum_12["displaced_mw"] == pytest.approx(1.2 * sum_10["displaced_mw"], rel=1e-9)

    sim_no_droop = DynamicSimulator(
        load_scaling=1.0,
        renewable_config=RenewablePenetrationConfig(p_ren=0.40, enable_droop=False),
    )
    sim_droop = DynamicSimulator(
        load_scaling=1.0,
        renewable_config=RenewablePenetrationConfig(p_ren=0.40, enable_droop=True, r_ren=0.05, t_inv=0.02),
    )
    assert sim_no_droop.has_ren_droop is False
    assert sim_droop.has_ren_droop is True

    r_no = sim_no_droop.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=35, loss_fraction=1.0, fps=50)
    r_dr = sim_droop.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=35, loss_fraction=1.0, fps=50)
    assert r_dr["metadata"]["ground_truth_nadir"] > r_no["metadata"]["ground_truth_nadir"]


def test_dynamic_generator_trip_across_all_3_areas_and_voltage_bounds():
    sim = DynamicSimulator(load_scaling=1.0)
    for area_id, gen_bus in [(1, 32), (2, 35), (3, 38)]:
        res = sim.simulate(
            t_span=(0.0, 6.0),
            t_disturb=1.0,
            tripped_bus=gen_bus,
            loss_fraction=1.0,
            fps=50,
        )
        bf = res["bus_frequencies"]
        vm = res["voltage_magnitudes"]
        assert np.all(np.isfinite(bf))
        assert np.all(np.isfinite(vm))
        assert np.all((bf >= 45.0) & (bf <= 50.5))
        assert np.all((vm >= 0.80) & (vm <= 1.25))

        nadir = res["metadata"]["ground_truth_nadir"]
        t_nadir = res["metadata"]["ground_truth_t_nadir"]
        assert 45.0 <= nadir < 50.0
        assert 2.5 < t_nadir < 6.0
        assert area_id in res["area_frequencies"]


def test_kron_reduction_shape_and_conditioning():
    Y_red, K, E_mag0, delta0, Pm0 = compute_kron_reduction(load_scaling=1.0, return_all=True)
    assert Y_red.shape == (10, 10)
    assert K.shape == (39, 10)
    assert len(E_mag0) == 10
    assert len(delta0) == 10
    assert len(Pm0) == 10
    assert np.linalg.cond(Y_red) < 30.0


def test_dataset_reproducibility_channel_separation_and_validator(tmp_path: Path):
    noise_cfg = PMUNoiseConfig(sigma_f=0.005, seed=101)
    gen_a = ScenarioGenerator(fps=50, t_span=(0.0, 6.0), noise_config=noise_cfg, seed=101)
    gen_b = ScenarioGenerator(fps=50, t_span=(0.0, 6.0), noise_config=noise_cfg, seed=101)

    pairs_a = gen_a.generate_scenario_batch(
        gen_buses=[30, 35, 38],
        loss_fractions=[1.0, 0.40],
        penetrations=[0.10, 0.30, 0.50],
        load_scales=[0.70, 1.00, 1.10],
        max_scenarios=8,
        inject_noise=True,
        return_raw=True,
    )
    pairs_b = gen_b.generate_scenario_batch(
        gen_buses=[30, 35, 38],
        loss_fractions=[1.0, 0.40],
        penetrations=[0.10, 0.30, 0.50],
        load_scales=[0.70, 1.00, 1.10],
        max_scenarios=8,
        inject_noise=True,
        return_raw=True,
    )

    assert len(pairs_a) == 8
    ids_a = [pmu["metadata"]["scenario_id"] for _, pmu in pairs_a]
    ids_b = [pmu["metadata"]["scenario_id"] for _, pmu in pairs_b]
    assert ids_a == ids_b
    assert len(set(ids_a)) == 8

    for (_, pmu_1), (_, pmu_2) in zip(pairs_a, pairs_b):
        np.testing.assert_allclose(pmu_1["bus_frequencies"], pmu_2["bus_frequencies"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(pmu_1["voltage_angles"], pmu_2["voltage_angles"], rtol=1e-11, atol=1e-11)

    raw_sim_dir = tmp_path / "raw_sim"
    raw_pmu_dir = tmp_path / "raw_pmu"
    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    pmu_scenarios = []
    for raw_traj, pmu_traj in pairs_a:
        sim_path, pmu_path = export_raw_and_pmu_scenario(raw_traj, pmu_traj, raw_sim_dir, raw_pmu_dir)
        with np.load(sim_path, allow_pickle=True) as s_npz:
            assert "generator_speeds" in s_npz.files
            assert "bus_frequencies_true" in s_npz.files
        with np.load(pmu_path, allow_pickle=True) as p_npz:
            assert "pmu_sys_frequency" in p_npz.files
            assert "soc" in p_npz.files
            for forbidden in ("generator_deltas", "generator_speeds", "generator_powers", "bus_frequencies_true"):
                assert forbidden not in p_npz.files
        pmu_scenarios.append(pmu_traj)

    extractor = FeatureExtractor(f_nominal=50.0)
    partitions_ref = None
    for w in (0.5, 1.0, 1.5, 2.0):
        X_df, y_nadir, y_sec, meta_df = extractor.transform_batch(pmu_scenarios, t_obs=w, as_dataframe=True)
        parts = meta_df["partition"].to_numpy(dtype=str)
        if partitions_ref is None:
            partitions_ref = parts
        else:
            np.testing.assert_array_equal(parts, partitions_ref)

        np.savez_compressed(
            proc_dir / f"features_t{w:.1f}s.npz",
            X=X_df.to_numpy(dtype=float),
            y_nadir=y_nadir,
            y_secure=y_sec,
            feature_names=np.asarray(CANONICAL_FEATURE_NAMES, dtype=str),
            scenario_ids=meta_df["scenario_id"].to_numpy(dtype=str),
            partitions=parts,
        )

    report = validate_dataset(
        raw_pmu_dir=raw_pmu_dir,
        processed_dir=proc_dir,
        windows=(0.5, 1.0, 1.5, 2.0),
        f_nominal=50.0,
        threshold=49.50,
        raw_sim_dir=raw_sim_dir,
        expected_n_scenarios=8,
    )
    assert report["all_passed"] is True, f"Failed checks: {[k for k, v in report['checks'].items() if not v['passed']]}"
    assert len(report["checks"]) == 15

    md_path, man_path = write_dataset_quality_report(
        report,
        md_path=tmp_path / "quality_report.md",
        manifest_path=tmp_path / "manifest.json",
    )
    assert Path(md_path).exists()
    assert Path(man_path).exists()

    # Verify negative detection when internal ODE state leaks into raw_pmu
    bad_pmu_dir = tmp_path / "bad_pmu"
    shutil.copytree(raw_pmu_dir, bad_pmu_dir)
    target_fp = sorted(bad_pmu_dir.glob("*.npz"))[0]
    with np.load(target_fp, allow_pickle=True) as orig:
        payload = {k: orig[k] for k in orig.files}
    payload["generator_speeds"] = np.zeros((10, 10))
    bad_meta = dict(payload["metadata"].item())
    bad_meta["is_secure"] = 1 - int(bad_meta["is_secure"])
    payload["metadata"] = bad_meta
    np.savez_compressed(target_fp, **payload)

    bad_report = validate_dataset(raw_pmu_dir=bad_pmu_dir, f_nominal=50.0, threshold=49.50)
    assert bad_report["all_passed"] is False
    assert bad_report["checks"]["4_nan_inf_and_channel_separation"]["passed"] is False
    assert bad_report["checks"]["9_security_label_consistency"]["passed"] is False


def test_ood_regime_and_partition_rules():
    assert classify_ood_regime(0.20, 1.00) == "id"
    assert classify_ood_regime(0.45, 1.00) == "ood_res"
    assert classify_ood_regime(0.20, 0.80) == "ood_load"
    assert classify_ood_regime(0.50, 1.20) == "ood_combined"

    assert assign_scenario_partition(0.45, 1.00, "scen_ood_1") == "ood_test"
    assert assign_scenario_partition(0.20, 1.20, "scen_ood_2") == "ood_test"

    id_parts = {assign_scenario_partition(0.20, 1.00, f"scen_id_{k:03d}") for k in range(80)}
    assert id_parts == {"train", "val", "test"}


def test_rhs_complete_trip_with_renewable_droop_zeros_fourth_state():
    ren_cfg = RenewablePenetrationConfig(p_ren=0.30, enable_droop=True, r_ren=0.04, t_inv=0.05)
    sim = DynamicSimulator(load_scaling=1.0, renewable_config=ren_cfg)
    assert sim.has_ren_droop is True

    m = sim.n_gen
    state = np.zeros(4 * m, dtype=float)
    state[:m] = sim.delta0
    state[3 * m :] = 0.25  # Non-zero converter droop state prior to trip

    trip_idx = 4
    deriv = sim.rhs(2.0, state, t_disturb=1.0, trip_gen_idx=trip_idx, p_loss_mw=500.0, loss_fraction=1.0)
    assert len(deriv) == 4 * m
    assert np.all(np.isfinite(deriv))
    assert deriv[trip_idx] == 0.0
    assert deriv[m + trip_idx] == 0.0
    assert deriv[2 * m + trip_idx] == 0.0
    assert deriv[3 * m + trip_idx] == 0.0

    traj = sim.simulate(t_span=(0.0, 4.0), t_disturb=1.0, tripped_bus=35, loss_fraction=1.0, fps=50)
    assert traj["metadata"]["ground_truth_nadir"] < 50.0
    assert np.all(np.isfinite(traj["coi_frequency"]))


def test_turbine_output_limits_enforced_under_heavy_contingency():
    assert DEFAULT_RESERVE_MARGIN == pytest.approx(0.20)
    assert parse_reserve_margin("0.20") == pytest.approx(0.20)
    assert parse_reserve_margin("unlimited") is None
    assert parse_reserve_margin("none") is None
    assert parse_reserve_margin(None) is None
    with pytest.raises(ValueError, match="reserve_margin"):
        DynamicSimulator(reserve_margin=-0.05)

    for ld, p_ren, expect_saturation in (
        (1.10, 0.10, False),
        (1.10, 0.50, True),
        (1.00, 0.50, True),
    ):
        ren_cfg = RenewablePenetrationConfig(p_ren=p_ren)
        sim_lim = DynamicSimulator(load_scaling=ld, renewable_config=ren_cfg, reserve_margin=0.20)
        sim_unlim = DynamicSimulator(load_scaling=ld, renewable_config=ren_cfg, reserve_margin=None)

        rating = sim_lim.S_mva / 100.0
        np.testing.assert_allclose(
            sim_lim.Pmax, np.minimum(1.20 * np.abs(sim_lim.Pm0), rating), rtol=1e-12, atol=1e-12
        )
        assert np.all(sim_lim.Pmax <= rating + 1e-12)
        np.testing.assert_array_equal(sim_lim.Pmin, np.zeros(sim_lim.n_gen))
        # "Unlimited" reserve removes the dispatch-relative ceiling but never the nameplate rating
        np.testing.assert_allclose(sim_unlim.Pmax, sim_unlim.S_mva / 100.0, rtol=1e-12)
        np.testing.assert_array_equal(sim_unlim.Pmin, np.zeros(sim_unlim.n_gen))

        res_lim = sim_lim.simulate(t_span=(0.0, 10.0), t_disturb=1.0, tripped_bus=38, loss_fraction=1.0, fps=50)
        res_unlim = sim_unlim.simulate(t_span=(0.0, 10.0), t_disturb=1.0, tripped_bus=38, loss_fraction=1.0, fps=50)

        meta_lim = res_lim["metadata"]
        pmax_pre = np.asarray(meta_lim["Pmax_pre_pu"], dtype=float)
        pmax_post = np.asarray(meta_lim["Pmax_post_pu"], dtype=float)
        post_mask = res_lim["timestamps"] >= (1.0 - 1e-12)
        pmax_t = np.where(post_mask[:, None], pmax_post[None, :], pmax_pre[None, :])
        pm_lim = res_lim["generator_powers"]

        # Zero exceedance on exported saturated valve positions
        max_excess = float(np.max(np.maximum(0.0, pm_lim - pmax_t)))
        assert max_excess == 0.0
        # Raw (pre-clip) governor-state overshoot is reported honestly and stays small
        assert 0.0 <= meta_lim["max_pm_excess_pu"] <= 1e-2
        assert meta_lim["max_pm_over_rating_pu"] == 0.0
        assert meta_lim["reserve_margin"] == pytest.approx(0.20)
        assert float(np.min(pm_lim)) >= 0.0

        # Tripped unit (Bus 38, idx 8) has zero post-fault ceiling
        trip_idx = list(sim_lim.gen_buses).index(38)
        assert pmax_post[trip_idx] == 0.0
        assert float(np.max(np.abs(pm_lim[post_mask, trip_idx]))) == 0.0

        # Trajectory still arrests cleanly strictly before t_sim = 10.0 s within physical bounds
        assert 45.0 <= meta_lim["ground_truth_nadir"] < 50.0
        assert 1.0 < meta_lim["ground_truth_t_nadir"] < 10.0 - 1e-6

        # "Unlimited" mode removes the 20% reserve ceiling (units can rise above it) but is still
        # bounded by nameplate rating
        pm_unlim = res_unlim["generator_powers"]
        unlim_excess_over_20pct = float(np.max(pm_unlim[post_mask] - pmax_post[None, :]))
        if expect_saturation:
            assert unlim_excess_over_20pct > 0.0
        assert float(np.max(pm_unlim - sim_unlim.S_mva[None, :] / 100.0)) <= 1e-12
        assert res_lim["metadata"]["ground_truth_nadir"] <= res_unlim["metadata"]["ground_truth_nadir"] + 1e-9
        if ld == 1.00 and p_ren == 0.50:
            # Active saturation deepens nadir relative to unconstrained governor
            assert res_lim["metadata"]["ground_truth_nadir"] < res_unlim["metadata"]["ground_truth_nadir"] - 0.01


def test_governor_anti_windup_at_pmax_and_pmin_and_partial_trip_scaling():
    sim = DynamicSimulator(load_scaling=1.0, reserve_margin=0.20)
    m = sim.n_gen
    inv_r = sim._compute_current_inv_r()

    # Case 1: At Pmax with negative domega (command > Pmax) -> d_Pm frozen to 0.0
    state_hi = np.concatenate([sim.delta0, np.full(m, -0.05), sim.Pmax.copy()])
    deriv_hi = sim._rhs_segment(
        state_hi,
        Y_red_seg=sim.Y_red,
        H_seg=sim.H,
        D_seg=sim.D,
        Pm0_seg=sim.Pm0,
        inv_R_seg=inv_r,
        inv_R_ren_seg=sim.inv_R_ren,
        Pmax_seg=sim.Pmax,
        Pmin_seg=sim.Pmin,
    )
    np.testing.assert_array_equal(deriv_hi[2 * m : 3 * m], np.zeros(m))

    # Case 2: At Pmax with positive domega (command < Pmax) -> d_Pm relaxes downward (< 0)
    state_hi_rec = np.concatenate([sim.delta0, np.full(m, 0.05), sim.Pmax.copy()])
    deriv_hi_rec = sim._rhs_segment(
        state_hi_rec,
        Y_red_seg=sim.Y_red,
        H_seg=sim.H,
        D_seg=sim.D,
        Pm0_seg=sim.Pm0,
        inv_R_seg=inv_r,
        inv_R_ren_seg=sim.inv_R_ren,
        Pmax_seg=sim.Pmax,
        Pmin_seg=sim.Pmin,
    )
    assert np.all(deriv_hi_rec[2 * m : 3 * m] < 0.0)

    # Case 3: At Pmin (0.0) with large positive domega (command < 0) -> d_Pm frozen to 0.0
    state_lo = np.concatenate([sim.delta0, np.full(m, 0.50), sim.Pmin.copy()])
    deriv_lo = sim._rhs_segment(
        state_lo,
        Y_red_seg=sim.Y_red,
        H_seg=sim.H,
        D_seg=sim.D,
        Pm0_seg=sim.Pm0,
        inv_R_seg=inv_r,
        inv_R_ren_seg=sim.inv_R_ren,
        Pmax_seg=sim.Pmax,
        Pmin_seg=sim.Pmin,
    )
    np.testing.assert_array_equal(deriv_lo[2 * m : 3 * m], np.zeros(m))

    # Case 4: Partial trip scales Pmax_post[trip_idx] by rem = 1 - lf
    trip_idx = list(sim.gen_buses).index(35)
    res_part = sim.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=35, loss_fraction=0.40, fps=50)
    pmax_pre = np.asarray(res_part["metadata"]["Pmax_pre_pu"], dtype=float)
    pmax_post = np.asarray(res_part["metadata"]["Pmax_post_pu"], dtype=float)
    assert pmax_post[trip_idx] == pytest.approx(0.60 * pmax_pre[trip_idx], rel=1e-12)
    assert 0.0 <= res_part["metadata"]["max_pm_excess_pu"] <= 1e-2

    # Case 5: Zero pre-fault drift still holds exactly (0.0000 Hz)
    res_flat = sim.simulate(t_span=(0.0, 3.0), t_disturb=1.0, tripped_bus=None, fps=50)
    assert float(np.max(np.abs(res_flat["coi_frequency"] - 50.0))) < 1e-9
    assert float(np.max(np.abs(res_flat["bus_frequencies"] - 50.0))) < 1e-9


def test_parallel_scenario_generation_bitwise_identical_to_sequential():
    noise_cfg = PMUNoiseConfig(sigma_f=0.005, seed=77)
    gen = ScenarioGenerator(fps=50, t_span=(0.0, 5.0), noise_config=noise_cfg, seed=77, reserve_margin=0.20)
    common = dict(
        gen_buses=[30, 35, 38],
        loss_fractions=[1.0, 0.40],
        penetrations=[0.10, 0.30, 0.50],
        load_scales=[0.70, 1.00, 1.10],
        max_scenarios=8,
        inject_noise=True,
        return_raw=True,
    )
    seq_pairs = gen.generate_scenario_batch(**common, n_workers=1)
    par_pairs = gen.generate_scenario_batch(**common, n_workers=4)

    assert len(seq_pairs) == len(par_pairs) == 8
    for (raw_s, pmu_s), (raw_p, pmu_p) in zip(seq_pairs, par_pairs):
        assert pmu_s["metadata"]["scenario_id"] == pmu_p["metadata"]["scenario_id"]
        assert pmu_s["metadata"]["seed"] == pmu_p["metadata"]["seed"]
        assert pmu_s["metadata"]["noise_config"] == pmu_p["metadata"]["noise_config"]
        assert pmu_s["metadata"]["reserve_margin"] == pytest.approx(0.20)
        assert pmu_p["metadata"]["reserve_margin"] == pytest.approx(0.20)
        # Allow <=1e-12 float64 ULP tolerance from Apple Accelerate BLAS alignment in RK45
        np.testing.assert_allclose(raw_s["generator_powers"], raw_p["generator_powers"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(raw_s["coi_frequency"], raw_p["coi_frequency"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pmu_s["bus_frequencies"], pmu_p["bus_frequencies"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pmu_s["voltage_angles"], pmu_p["voltage_angles"], rtol=1e-12, atol=1e-12)
        # Verify identical per-scenario RNG noise draws
        noise_s = pmu_s["bus_frequencies"] - raw_s["bus_frequencies"]
        noise_p = pmu_p["bus_frequencies"] - raw_p["bus_frequencies"]
        np.testing.assert_allclose(noise_s, noise_p, rtol=0.0, atol=1e-13)


def test_dataset_validator_check15_and_check14_reporting(tmp_path: Path):
    gen = ScenarioGenerator(fps=50, t_span=(0.0, 6.0), seed=42, reserve_margin=0.20)
    pairs = gen.generate_scenario_batch(
        gen_buses=[30, 38],
        loss_fractions=[1.0, 0.40],
        penetrations=[0.10, 0.50],
        load_scales=[1.00, 1.10],
        max_scenarios=4,
        return_raw=True,
    )
    raw_sim_dir = tmp_path / "raw_sim"
    raw_pmu_dir = tmp_path / "raw_pmu"
    for raw_t, pmu_t in pairs:
        export_raw_and_pmu_scenario(raw_t, pmu_t, raw_sim_dir, raw_pmu_dir)

    clean_rep = validate_dataset(
        raw_pmu_dir=raw_pmu_dir,
        raw_sim_dir=raw_sim_dir,
        windows=(0.5, 1.0, 1.5, 2.0),
        expected_n_scenarios=4,
    )
    assert clean_rep["all_passed"] is True
    chk15 = clean_rep["checks"]["15_turbine_limits_and_nadir_arrest"]
    assert chk15["passed"] is True
    assert 0.0 <= chk15["max_pm_excess_pu"] <= chk15["tolerance_pu"]
    assert chk15["max_pm_over_nameplate_mw"] == 0.0
    assert chk15["nameplate_violations"] == 0
    assert chk15["non_arresting_count"] == 0

    # Synthetic Check 15 failure 1: applied Pm above NAMEPLATE rating (independent of stored Pmax)
    bad_pm_sim = tmp_path / "bad_pm_sim"
    shutil.copytree(raw_sim_dir, bad_pm_sim)
    fp_sim = sorted(bad_pm_sim.glob("*.npz"))[0]
    with np.load(fp_sim, allow_pickle=True) as orig:
        payload = {k: orig[k] for k in orig.files}
    pm_bad = np.array(payload["generator_powers"], dtype=float, copy=True)
    pm_bad[-1, 0] = 350.0 / 100.0 + 0.25  # bus 30 is rated 350 MVA
    payload["generator_powers"] = pm_bad
    np.savez_compressed(fp_sim, **payload)

    rep_bad_pm = validate_dataset(raw_pmu_dir=raw_pmu_dir, raw_sim_dir=bad_pm_sim)
    chk_bad = rep_bad_pm["checks"]["15_turbine_limits_and_nadir_arrest"]
    assert rep_bad_pm["all_passed"] is False
    assert chk_bad["passed"] is False
    assert chk_bad["nameplate_violations"] == 1
    assert chk_bad["max_pm_over_nameplate_mw"] == pytest.approx(25.0, abs=1e-6)

    # Synthetic Check 15 failure 1b: raw governor overshoot above tolerance (pre-clip metric)
    bad_raw_sim = tmp_path / "bad_raw_sim"
    shutil.copytree(raw_sim_dir, bad_raw_sim)
    fp_raw = sorted(bad_raw_sim.glob("*.npz"))[0]
    with np.load(fp_raw, allow_pickle=True) as orig:
        payload = {k: orig[k] for k in orig.files}
    meta_obj = payload["metadata"].item()
    meta_bad = json.loads(meta_obj) if isinstance(meta_obj, str) else dict(meta_obj)
    meta_bad["max_pm_excess_pu"] = 0.05
    payload["metadata"] = np.array(json.dumps(meta_bad) if isinstance(meta_obj, str) else meta_bad, dtype=object)
    np.savez_compressed(fp_raw, **payload)

    rep_bad_raw = validate_dataset(raw_pmu_dir=raw_pmu_dir, raw_sim_dir=bad_raw_sim)
    chk_raw = rep_bad_raw["checks"]["15_turbine_limits_and_nadir_arrest"]
    assert chk_raw["passed"] is False
    assert chk_raw["turbine_limit_violations"] == 1
    assert chk_raw["max_pm_excess_pu"] == pytest.approx(0.05)

    # Synthetic Check 15 failure 2: non-arresting collapse (t_nadir == t_sim)
    bad_arr_pmu = tmp_path / "bad_arr_pmu"
    shutil.copytree(raw_pmu_dir, bad_arr_pmu)
    fp_pmu = sorted(bad_arr_pmu.glob("*.npz"))[0]
    with np.load(fp_pmu, allow_pickle=True) as orig:
        payload = {k: orig[k] for k in orig.files}
    meta_bad = dict(payload["metadata"].item())
    meta_bad["ground_truth_t_nadir"] = float(meta_bad["t_sim"])
    payload["metadata"] = meta_bad
    np.savez_compressed(fp_pmu, **payload)

    rep_bad_arr = validate_dataset(raw_pmu_dir=bad_arr_pmu, raw_sim_dir=raw_sim_dir)
    assert rep_bad_arr["all_passed"] is False
    assert rep_bad_arr["checks"]["15_turbine_limits_and_nadir_arrest"]["passed"] is False
    assert rep_bad_arr["checks"]["15_turbine_limits_and_nadir_arrest"]["non_arresting_count"] == 1

    # Check 14 markdown summary reports documented secondary-window exclusions instead of "0 violations"
    excl_pmu = tmp_path / "excl_pmu"
    shutil.copytree(raw_pmu_dir, excl_pmu)
    fp_excl = sorted(excl_pmu.glob("*.npz"))[0]
    with np.load(fp_excl, allow_pickle=True) as orig:
        payload = {k: orig[k] for k in orig.files}
    meta_e = dict(payload["metadata"].item())
    meta_e["ground_truth_t_nadir"] = 2.80  # Causal at T_obs=1.0s (2.0 < 2.8), excluded at T_obs=2.0s (3.0 >= 2.8)
    payload["metadata"] = meta_e
    np.savez_compressed(fp_excl, **payload)

    rep_excl = validate_dataset(raw_pmu_dir=excl_pmu, windows=(0.5, 1.0, 1.5, 2.0))
    assert rep_excl["checks"]["14_pre_nadir_causality_audit"]["passed"] is True
    md_out, _ = write_dataset_quality_report(
        rep_excl,
        md_path=tmp_path / "excl_report.md",
        manifest_path=tmp_path / "excl_manifest.json",
    )
    md_text = Path(md_out).read_text(encoding="utf-8")
    assert "PASS with 1 documented exclusion at T_obs=2.0s" in md_text
    assert "(15 Automated Checks)" in md_text

    # Check 11 rule_errors are surfaced in markdown report (never misreported as "0 violations")
    bad_part_pmu = tmp_path / "bad_part_pmu"
    shutil.copytree(raw_pmu_dir, bad_part_pmu)
    fp_bp = sorted(bad_part_pmu.glob("*.npz"))[0]
    with np.load(fp_bp, allow_pickle=True) as orig:
        payload = {k: orig[k] for k in orig.files}
    meta_bp = dict(payload["metadata"].item())
    meta_bp["partition"] = "invalid_split"
    payload["metadata"] = meta_bp
    np.savez_compressed(fp_bp, **payload)

    rep_bp = validate_dataset(raw_pmu_dir=bad_part_pmu)
    assert rep_bp["checks"]["11_zero_partition_overlap_and_window_consistency"]["passed"] is False
    md_bp, _ = write_dataset_quality_report(
        rep_bp,
        md_path=tmp_path / "bp_report.md",
        manifest_path=tmp_path / "bp_manifest.json",
    )
    bp_text = Path(md_bp).read_text(encoding="utf-8")
    assert "| `11_zero_partition_overlap_and_window_consistency` | **FAIL** | 1 issue(s):" in bp_text


def test_dense_integrator_nadir_refinement_and_fine_rk45_agreement():
    cases = [
        (35, 1.0, 0.10, 1.00),
        (38, 1.0, 0.50, 1.10),
        (30, 0.40, 0.30, 0.90),
    ]
    for bus, lf, p_ren, ld in cases:
        sim = DynamicSimulator(
            load_scaling=ld,
            renewable_config=RenewablePenetrationConfig(p_ren=p_ren),
            reserve_margin=0.20,
        )
        res_50 = sim.simulate(t_span=(0.0, 10.0), t_disturb=1.0, tripped_bus=bus, loss_fraction=lf, fps=50)
        res_1000 = sim.simulate(t_span=(0.0, 10.0), t_disturb=1.0, tripped_bus=bus, loss_fraction=lf, fps=1000)

        m50 = res_50["metadata"]
        m1k = res_1000["metadata"]

        assert m50["dense_nadir_refined"] is True
        assert m50["ground_truth_nadir"] <= m50["sampled_50fps_nadir"] + 1e-12
        assert m50["dense_nadir_delta_hz"] >= 0.0
        assert m50["dense_nadir_delta_hz"] == pytest.approx(
            m50["sampled_50fps_nadir"] - m50["ground_truth_nadir"], abs=1e-12
        )
        # Continuous 50-fps dense nadir agrees with 1000-fps RK45 dense output to < 1 uHz and < 0.1 ms
        assert abs(m50["ground_truth_nadir"] - m1k["ground_truth_nadir"]) < 1e-6
        assert abs(m50["ground_truth_t_nadir"] - m1k["ground_truth_t_nadir"]) < 1e-4
        assert m50["ground_truth_nadir"] <= m1k["sampled_50fps_nadir"] + 1e-8
        assert 1.0 < m50["ground_truth_t_nadir"] < 10.0
        assert 0.0 <= m50["max_pm_excess_pu"] <= 1e-2
        assert m50["governor_pmax_total_mw"] == pytest.approx(sum(m50["Pmax_post_pu"]) * 100.0, rel=1e-9)

    # Verify ScenarioGenerator propagates dense nadir audit fields to both raw and PMU metadata
    gen = ScenarioGenerator(fps=50, t_span=(0.0, 10.0), seed=42, reserve_margin=0.20)
    raw_t, pmu_t = gen.generate_single_scenario(
        tripped_bus=38, loss_fraction=1.0, renewable_penetration=0.50, load_scale=1.10, return_raw=True
    )
    for meta in (raw_t["metadata"], pmu_t["metadata"]):
        assert meta["dense_nadir_refined"] is True
        assert meta["ground_truth_nadir"] <= meta["sampled_50fps_nadir"] + 1e-12
        assert meta["dense_nadir_delta_hz"] == pytest.approx(
            meta["sampled_50fps_nadir"] - meta["ground_truth_nadir"], abs=1e-12
        )
    assert raw_t["metadata"]["ground_truth_nadir"] == pytest.approx(pmu_t["metadata"]["ground_truth_nadir"], abs=1e-12)
    assert raw_t["metadata"]["ground_truth_t_nadir"] == pytest.approx(pmu_t["metadata"]["ground_truth_t_nadir"], abs=1e-12)

    # No-disturbance flat trajectory keeps exact 50.0 Hz with zero discretization delta
    sim_flat = DynamicSimulator(load_scaling=1.0, reserve_margin=0.20)
    res_flat = sim_flat.simulate(t_span=(0.0, 3.0), t_disturb=1.0, tripped_bus=None, fps=50)
    assert res_flat["metadata"]["ground_truth_nadir"] == pytest.approx(50.0, abs=1e-9)
    assert res_flat["metadata"]["dense_nadir_delta_hz"] == 0.0






@pytest.mark.parametrize("load_scale", [0.70, 0.80, 0.90, 1.00, 1.10])
def test_default_grid_dispatch_and_ceilings_within_nameplate(load_scale):
    """No unit may start above, or be allowed to rise above, its nameplate rating on the shipped grid."""
    sim = DynamicSimulator(load_scaling=load_scale, reserve_margin=0.20)
    rating = sim.S_mva / 100.0
    assert sim.rating_basis == "mva"
    assert sim.pm0_over_rating_buses == []
    assert np.all(np.abs(sim.Pm0) <= rating + 1e-9)
    assert np.all(sim.Pmax <= rating + 1e-12)
    # The stricter capability basis is also feasible pre-fault at every shipped load level
    cap = DynamicSimulator(load_scaling=load_scale, reserve_margin=0.20, rating_basis="capability")
    q0 = np.asarray(cap.Q_gen_solved_mvar) / 100.0
    np.testing.assert_allclose(cap.P_capability_pu, np.sqrt(rating ** 2 - q0 ** 2), rtol=1e-12)
    assert cap.pm0_over_rating_buses == []
    assert np.all(cap.Pmax <= cap.P_capability_pu + 1e-12)
    assert np.all(cap.P_capability_pu <= rating + 1e-12)


def test_infeasible_dispatch_above_nameplate_is_flagged():
    """1.20x load pushes bus 33 above its 750 MVA rating; the engine must say so, not hide it."""
    with pytest.warns(UserWarning, match="exceeds the active-power rating"):
        sim = DynamicSimulator(load_scaling=1.20, reserve_margin=0.20)
    assert 33 in sim.pm0_over_rating_buses


def test_rating_basis_validation_and_capability_trajectory_bound():
    with pytest.raises(ValueError):
        DynamicSimulator(rating_basis="pf")
    sim = DynamicSimulator(load_scaling=1.10, renewable_config=RenewablePenetrationConfig(p_ren=0.50),
                           reserve_margin=None, rating_basis="capability")
    res = sim.simulate(t_span=(0.0, 6.0), t_disturb=1.0, tripped_bus=38, loss_fraction=1.0, fps=50)
    assert res["metadata"]["rating_basis"] == "capability"
    assert float(np.max(res["generator_powers"] - sim.P_capability_pu[None, :])) <= 1e-12
    assert res["metadata"]["max_pm_over_rating_pu"] == 0.0
