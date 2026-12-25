"""Automated unit tests verifying the Linear Algebra & Power Grid engines."""

import numpy as np
import pytest

from src.analytics import (
    compute_24h_forecast,
    compute_lodf_matrix,
    compute_n_minus_1_contingency,
    predict_blackout_risk,
    run_monte_carlo_risk_simulation,
)
from src.grid_data import get_grid_presets
from src.linear_algebra import (
    build_incidence_and_susceptance,
    compute_linear_algebra_diagnostics,
    solve_dc_power_flow,
)
from src.optimizer import optimize_power_distribution
from src.simulator import simulate_cascading_failure


@pytest.mark.parametrize("preset_name", list(get_grid_presets().keys()))
def test_laplacian_properties(preset_name: str):
    grid = get_grid_presets()[preset_name]
    A, D_b, B, active = build_incidence_and_susceptance(grid)

    assert A.shape == (grid.num_buses, grid.num_lines)
    assert D_b.shape == (grid.num_lines, grid.num_lines)
    assert B.shape == (grid.num_buses, grid.num_buses)
    assert len(active) == grid.num_lines

    # Symmetry: B = B^T
    np.testing.assert_allclose(B, B.T, atol=1e-10)
    # Row sum zero: B * 1 = 0
    np.testing.assert_allclose(B @ np.ones(grid.num_buses), 0.0, atol=1e-10)
    # Positive semi-definite & connected -> lambda_1 = 0, lambda_2 > 0
    eigvals = np.linalg.eigvalsh(B)
    assert abs(eigvals[0]) < 1e-9
    assert eigvals[1] > 1e-4


@pytest.mark.parametrize("preset_name", list(get_grid_presets().keys()))
def test_dc_power_flow_conservation(preset_name: str):
    grid = get_grid_presets()[preset_name]
    flow = solve_dc_power_flow(grid)
    A, _, B, _ = build_incidence_and_susceptance(grid)

    # Power conservation: total generation == total served demand
    assert abs(flow.total_generation_mw - flow.total_served_mw) < 1e-6
    # DC flow residual ||B*theta - p_pu||_2 must be tiny
    assert flow.residual_norm < 1e-9
    # KCL nodal balance: A * f == net_injection
    np.testing.assert_allclose(A @ flow.line_flows_mw, flow.net_injection_mw, atol=1e-6)
    # Slack bus angle is zero
    slack_idx = grid.bus_index_map()[grid.slack_bus_id]
    assert abs(flow.theta_rad[slack_idx]) < 1e-12


def test_diagnostics_lu_cholesky_svd_nullspace():
    grid = get_grid_presets()["6-Bus Compact Grid"]
    flow = solve_dc_power_flow(grid)
    diag = compute_linear_algebra_diagnostics(grid, flow)

    assert diag.rank == grid.num_buses - 1
    assert diag.num_islands == 1
    assert diag.null_space.shape[1] == 1
    assert diag.lu_reconstruction_error < 1e-10
    assert diag.cholesky_is_spd is True
    assert diag.cholesky_l is not None
    np.testing.assert_allclose(
        diag.cholesky_l @ diag.cholesky_l.T, diag.reduced_laplacian, atol=1e-10
    )
    reconstructed = diag.svd_u @ np.diag(diag.svd_singular_values) @ diag.svd_vt
    np.testing.assert_allclose(reconstructed, diag.reduced_laplacian, atol=1e-10)


def test_ptdf_matches_exact_resolve():
    grid = get_grid_presets()["10-Bus Regional Grid"]
    base_flow = solve_dc_power_flow(grid)
    diag = compute_linear_algebra_diagnostics(grid, base_flow)

    delta_mw = 40.0
    target_bus = 5
    bus_idx = grid.bus_index_map()
    delta_p = np.zeros(grid.num_buses)
    delta_p[bus_idx[target_bus]] = -delta_mw
    delta_p[bus_idx[grid.slack_bus_id]] = delta_mw

    delta_f_ptdf = diag.ptdf_matrix @ delta_p
    mod_demands = {
        b.id: b.base_demand_mw + (delta_mw if b.id == target_bus else 0.0)
        for b in grid.buses
    }
    exact_flow = solve_dc_power_flow(grid.copy_with_state(bus_demand_override=mod_demands))
    exact_delta = exact_flow.line_flows_mw - base_flow.line_flows_mw

    np.testing.assert_allclose(delta_f_ptdf, exact_delta, atol=1e-6)


def test_lodf_matches_exact_line_outage():
    grid = get_grid_presets()["6-Bus Compact Grid"]
    base_flow = solve_dc_power_flow(grid)
    diag = compute_linear_algebra_diagnostics(grid, base_flow)
    lodf = compute_lodf_matrix(grid, diag)

    # Line L06 (Hospital -> City) does not split the grid
    outage_idx = 5
    outage_id = grid.lines[outage_idx].id
    predicted = base_flow.line_flows_mw + lodf[:, outage_idx] * base_flow.line_flows_mw[outage_idx]
    exact = solve_dc_power_flow(grid.copy_with_state(tripped_lines={outage_id})).line_flows_mw
    np.testing.assert_allclose(predicted, exact, atol=1e-5)


def test_islanding_detection_via_rank_and_nullspace():
    # Disconnect Hospital (B5) in 10-Bus grid by tripping all incident lines: L08, L09, L12, L13
    grid = get_grid_presets()["10-Bus Regional Grid"].copy_with_state(
        tripped_lines={"L08", "L09", "L12", "L13"}
    )
    flow = solve_dc_power_flow(grid)
    diag = compute_linear_algebra_diagnostics(grid, flow)

    assert len(flow.islands) == 2
    assert diag.num_islands == 2
    assert diag.rank == grid.num_buses - 2
    assert diag.null_space.shape[1] == 2
    assert flow.total_shed_mw > 0.0  # Isolated load bus has no generator


def test_smart_opf_eliminates_overloads_and_protects_critical():
    # Stress 10-bus grid with high demand multiplier
    grid = get_grid_presets()["10-Bus Regional Grid"].copy_with_state(demand_multiplier=1.35)
    opt = optimize_power_distribution(grid, max_loading_limit_pct=100.0)

    assert opt.success is True
    assert opt.after_max_loading_pct <= 100.1
    assert opt.after_overloads == 0
    assert opt.critical_buses_protected == opt.total_critical_buses


def test_cascade_simulator_and_risk_and_mc():
    grid = get_grid_presets()["10-Bus Regional Grid"].copy_with_state(demand_multiplier=1.2)
    steps = simulate_cascading_failure(
        grid,
        initial_tripped_generators={"G1"},
        initial_tripped_lines={"L04"},
        overload_trip_threshold_pct=100.0,
    )
    assert len(steps) >= 1
    assert steps[-1].status in ("Stabilized", "Blackout")

    flow = solve_dc_power_flow(grid)
    diag = compute_linear_algebra_diagnostics(grid, flow)
    cont = compute_n_minus_1_contingency(grid, flow, diag)
    risk = predict_blackout_risk(grid, flow, diag, cont)
    assert 0.0 <= risk.overall_score <= 100.0
    assert risk.risk_tier in ("LOW", "MODERATE", "HIGH", "CRITICAL")

    df_24h = compute_24h_forecast(grid, extra_multiplier=1.0)
    assert len(df_24h) == 24

    mc_df, summary = run_monte_carlo_risk_simulation(grid, num_trials=50, seed=7)
    assert len(mc_df) == 50
    assert 0.0 <= summary["blackout_probability_pct"] <= 100.0
    assert "islanding_probability_pct" in summary
    assert "Islands" in mc_df.columns
    assert "Unserved Shed (MW)" in mc_df.columns


def test_actual_balanced_generator_dispatch_matches_served_load():
    # At peak surge (1.25x) and with one generator offline, actual balanced dispatch must equal served MW
    grid = get_grid_presets()["10-Bus Regional Grid"].copy_with_state(
        demand_multiplier=1.25,
        tripped_generators={"G4"},
    )
    flow = solve_dc_power_flow(grid)
    assert flow.generator_dispatch_mw["G4"] == 0.0
    assert abs(sum(flow.generator_dispatch_mw.values()) - flow.total_served_mw) < 1e-6


def test_opf_cost_uses_consistent_balanced_dispatch():
    grid = get_grid_presets()["10-Bus Regional Grid"].copy_with_state(demand_multiplier=1.22)
    opt = optimize_power_distribution(grid, max_loading_limit_pct=100.0)
    expected_before_cost = sum(
        opt.before_flow.generator_dispatch_mw.get(g.id, 0.0) * g.cost_per_mwh
        for g in grid.generators
        if g.online
    )
    expected_after_cost = sum(
        opt.after_flow.generator_dispatch_mw.get(g.id, 0.0) * g.cost_per_mwh
        for g in grid.generators
        if g.online
    )
    assert abs(opt.before_cost_per_hr - round(expected_before_cost, 2)) < 0.02
    assert abs(opt.after_cost_per_hr - round(expected_after_cost, 2)) < 0.02
    assert abs(opt.cost_delta_per_hr - round(expected_after_cost - expected_before_cost, 2)) < 0.02


def test_bus_shed_override_propagates_exactly():
    grid = get_grid_presets()["10-Bus Regional Grid"]
    shed_override = {7: 45.0}
    flow = solve_dc_power_flow(grid, bus_shed_override=shed_override)
    bus_idx = grid.bus_index_map()
    assert abs(flow.shed_demand_mw[bus_idx[7]] - 45.0) < 1e-6
    assert abs(flow.total_shed_mw - 45.0) < 1e-6
    assert abs((flow.total_served_mw + flow.total_shed_mw) - flow.total_demand_mw) < 1e-6
    assert abs(sum(flow.generator_dispatch_mw.values()) - flow.total_served_mw) < 1e-6


def test_alternate_solvers_lu_and_pinv_match_cholesky():
    grid = get_grid_presets()["10-Bus Regional Grid"]
    f_chol = solve_dc_power_flow(grid, preferred_solver="cholesky")
    f_lu = solve_dc_power_flow(grid, preferred_solver="lu")
    f_pinv = solve_dc_power_flow(grid, preferred_solver="pinv")

    assert f_chol.solver_method == "Cholesky"
    assert f_lu.solver_method == "LU"
    assert f_pinv.solver_method == "Pseudoinverse"
    np.testing.assert_allclose(f_chol.theta_rad, f_lu.theta_rad, atol=1e-9)
    np.testing.assert_allclose(f_chol.theta_rad, f_pinv.theta_rad, atol=1e-9)
    np.testing.assert_allclose(f_chol.line_flows_mw, f_lu.line_flows_mw, atol=1e-7)


def test_monte_carlo_multi_line_failure_and_islanding():
    # High outage probability forces simultaneous multi-line outages and islanding events
    grid = get_grid_presets()["6-Bus Compact Grid"]
    mc_df, summary = run_monte_carlo_risk_simulation(
        grid,
        num_trials=80,
        load_volatility_pct=10.0,
        line_outage_prob=0.35,
        seed=123,
    )
    assert (mc_df["Random Outages"] >= 2).any()
    assert (mc_df["Islands"] >= 2).any()
    assert summary["islanding_probability_pct"] > 0.0
    # Any islanding event must be flagged as a severe/blackout event
    islanded_rows = mc_df[mc_df["Islands"] >= 2]
    assert islanded_rows["Severe / Blackout Event"].all()


def test_24h_forecast_consistent_with_single_hour():
    from src.grid_data import build_hourly_bus_demands

    base = get_grid_presets()["10-Bus Regional Grid"]
    df_24h = compute_24h_forecast(base, extra_multiplier=1.1)
    hr_demands = build_hourly_bus_demands(base, hour=14, extra_multiplier=1.1)
    hr_flow = solve_dc_power_flow(base.copy_with_state(bus_demand_override=hr_demands))
    row_14 = df_24h[df_24h["Hour"] == 14].iloc[0]
    assert abs(row_14["Total Demand (MW)"] - round(hr_flow.total_demand_mw, 1)) < 0.2


def test_14bus_opf_and_critical_protection():
    grid = get_grid_presets()["14-Bus Metro Ring"].copy_with_state(demand_multiplier=1.2)
    opt = optimize_power_distribution(grid, max_loading_limit_pct=100.0)
    assert opt.success is True
    assert opt.after_overloads == 0
    assert opt.critical_buses_protected == opt.total_critical_buses
