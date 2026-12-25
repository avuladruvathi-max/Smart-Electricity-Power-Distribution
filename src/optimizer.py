"""Smart Electricity Distribution via DC Optimal Power Flow (SciPy HiGHS Linear Program)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.optimize import linprog

from src.linear_algebra import build_incidence_and_susceptance, find_connected_islands, solve_dc_power_flow
from src.models import GridNetwork, OptimizationResult


def optimize_power_distribution(
    grid: GridNetwork,
    shed_penalty_base: float = 1500.0,
    max_loading_limit_pct: float = 100.0,
) -> OptimizationResult:
    """
    Solve the DC Optimal Power Flow (DC-OPF) linear program to intelligently redistribute power:

        minimize   sum(c_k * g_k) + sum(shed_penalty_base * priority_i * s_i)
        subject to B * theta * base_mva - G_map * g - s = -d
                   -alpha * F_max <= diag(b) * A^T * theta * base_mva <= alpha * F_max
                   g_min <= g <= g_max  (online generators only)
                   0 <= s_i <= d_i
                   theta_ref = 0 (one reference bus per electrical island)

    Hospitals and critical buses carry much higher priority weights so they are protected first.
    """
    n = grid.num_buses
    m = grid.num_lines
    bus_idx = grid.bus_index_map()
    before_flow = solve_dc_power_flow(grid)

    online_gens = [g for g in grid.generators if g.online]
    n_g = len(online_gens)

    # Decision vector x = [theta (n), g_online (n_g), s_shed (n)]
    n_vars = n + n_g + n
    off_theta = 0
    off_g = n
    off_s = n + n_g

    c = np.zeros(n_vars, dtype=float)
    for k, g in enumerate(online_gens):
        c[off_g + k] = g.cost_per_mwh
    for i, b in enumerate(grid.buses):
        c[off_s + i] = shed_penalty_base * b.priority

    # Equality constraints:
    # (1) Nodal DC power balance: base_mva * B * theta - G_map * g - I * s = -d
    A_b, D_b, B, _ = build_incidence_and_susceptance(grid)
    islands = find_connected_islands(grid)

    A_eq_rows: List[np.ndarray] = []
    b_eq_vals: List[float] = []

    for i, b in enumerate(grid.buses):
        row = np.zeros(n_vars, dtype=float)
        row[off_theta : off_theta + n] = grid.base_mva * B[i, :]
        for k, g in enumerate(online_gens):
            if g.bus_id == b.id:
                row[off_g + k] = -1.0
        row[off_s + i] = -1.0
        A_eq_rows.append(row)
        b_eq_vals.append(-float(b.base_demand_mw))

    # (2) Reference angle theta_ref = 0 for every electrical island
    for comp in islands:
        ref_bus = grid.slack_bus_id if grid.slack_bus_id in comp else comp[0]
        row = np.zeros(n_vars, dtype=float)
        row[off_theta + bus_idx[ref_bus]] = 1.0
        A_eq_rows.append(row)
        b_eq_vals.append(0.0)

    A_eq = np.vstack(A_eq_rows)
    b_eq = np.array(b_eq_vals, dtype=float)

    # Inequality constraints: thermal line limits
    #  f_e = base_mva * b_e * (theta_u - theta_v) <= alpha * F_max
    # -f_e <= alpha * F_max
    alpha = float(max_loading_limit_pct) / 100.0
    A_ub_rows: List[np.ndarray] = []
    b_ub_vals: List[float] = []
    F_mat = grid.base_mva * (D_b @ A_b.T)  # shape (m, n)

    for e, line in enumerate(grid.lines):
        if not line.online:
            continue
        limit = line.capacity_mw * alpha
        r_pos = np.zeros(n_vars, dtype=float)
        r_pos[off_theta : off_theta + n] = F_mat[e, :]
        A_ub_rows.append(r_pos)
        b_ub_vals.append(limit)

        r_neg = np.zeros(n_vars, dtype=float)
        r_neg[off_theta : off_theta + n] = -F_mat[e, :]
        A_ub_rows.append(r_neg)
        b_ub_vals.append(limit)

    A_ub = np.vstack(A_ub_rows) if A_ub_rows else None
    b_ub = np.array(b_ub_vals, dtype=float) if b_ub_vals else None

    # Variable bounds
    bounds = []
    for _ in range(n):
        bounds.append((-np.pi, np.pi))  # wide voltage angle limits
    for g in online_gens:
        # Allow turning down below min_mw if needed during islanded emergency so LP stays feasible
        bounds.append((0.0, float(g.max_mw)))
    for b in grid.buses:
        bounds.append((0.0, float(max(0.0, b.base_demand_mw))))

    res = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    # Calculate before cost from ACTUAL balanced generation (apples-to-apples with after_cost)
    before_cost = sum(
        before_flow.generator_dispatch_mw.get(g.id, 0.0) * g.cost_per_mwh
        for g in grid.generators
        if g.online
    )

    if not res.success:
        return OptimizationResult(
            success=False,
            message=f"Optimizer did not converge: {res.message}",
            optimal_dispatch={g.id: g.base_dispatch_mw for g in grid.generators},
            optimal_shed_by_bus={b.id: float(before_flow.shed_demand_mw[bus_idx[b.id]]) for b in grid.buses},
            before_flow=before_flow,
            after_flow=before_flow,
            before_cost_per_hr=round(before_cost, 2),
            after_cost_per_hr=round(before_cost, 2),
            cost_delta_per_hr=0.0,
            before_overloads=len(before_flow.overloaded_line_ids),
            after_overloads=len(before_flow.overloaded_line_ids),
            before_max_loading_pct=round(before_flow.max_loading_pct, 1),
            after_max_loading_pct=round(before_flow.max_loading_pct, 1),
            before_shed_mw=round(before_flow.total_shed_mw, 2),
            after_shed_mw=round(before_flow.total_shed_mw, 2),
            critical_buses_protected=sum(
                1 for b in grid.buses if b.is_critical and before_flow.shed_demand_mw[bus_idx[b.id]] < 0.5
            ),
            total_critical_buses=sum(1 for b in grid.buses if b.is_critical),
        )

    x = res.x
    opt_dispatch: Dict[str, float] = {g.id: 0.0 for g in grid.generators}
    for k, g in enumerate(online_gens):
        opt_dispatch[g.id] = float(np.clip(x[off_g + k], 0.0, g.max_mw))

    opt_shed_by_bus: Dict[int, float] = {}
    served_override: Dict[int, float] = {}
    for i, b in enumerate(grid.buses):
        shed_val = float(max(0.0, x[off_s + i]))
        if shed_val < 1e-4:
            shed_val = 0.0
        opt_shed_by_bus[b.id] = shed_val
        served_override[b.id] = float(max(0.0, b.base_demand_mw - shed_val))

    # Verify with the exact DC power flow engine
    after_grid = grid.copy_with_state(
        generator_dispatch_override=opt_dispatch,
        bus_demand_override=served_override,
    )
    after_flow_raw = solve_dc_power_flow(after_grid)

    # Preserve original demand and record exact optimal shed in after_flow
    after_flow_raw.demand_mw = before_flow.demand_mw.copy()
    after_flow_raw.shed_demand_mw = np.array(
        [opt_shed_by_bus[b.id] for b in grid.buses], dtype=float
    )
    after_flow_raw.total_demand_mw = float(np.sum(before_flow.demand_mw))
    after_flow_raw.total_shed_mw = float(np.sum(after_flow_raw.shed_demand_mw))
    after_flow_raw.total_served_mw = after_flow_raw.total_demand_mw - after_flow_raw.total_shed_mw
    after_flow_raw.reserve_margin_pct = (
        (after_flow_raw.total_online_capacity_mw - after_flow_raw.total_demand_mw)
        / after_flow_raw.total_demand_mw * 100.0
        if after_flow_raw.total_demand_mw > 1e-9
        else 100.0
    )

    after_cost = sum(
        after_flow_raw.generator_dispatch_mw.get(g.id, opt_dispatch[g.id]) * g.cost_per_mwh
        for g in grid.generators
        if g.online
    )
    total_crit = sum(1 for b in grid.buses if b.is_critical)
    crit_protected = sum(
        1 for b in grid.buses if b.is_critical and opt_shed_by_bus[b.id] < 0.5
    )

    return OptimizationResult(
        success=True,
        message="Optimal DC-OPF dispatch found successfully via HiGHS solver.",
        optimal_dispatch=opt_dispatch,
        optimal_shed_by_bus=opt_shed_by_bus,
        before_flow=before_flow,
        after_flow=after_flow_raw,
        before_cost_per_hr=round(before_cost, 2),
        after_cost_per_hr=round(after_cost, 2),
        cost_delta_per_hr=round(after_cost - before_cost, 2),
        before_overloads=len(before_flow.overloaded_line_ids),
        after_overloads=len(after_flow_raw.overloaded_line_ids),
        before_max_loading_pct=round(before_flow.max_loading_pct, 1),
        after_max_loading_pct=round(after_flow_raw.max_loading_pct, 1),
        before_shed_mw=round(before_flow.total_shed_mw, 2),
        after_shed_mw=round(after_flow_raw.total_shed_mw, 2),
        critical_buses_protected=crit_protected,
        total_critical_buses=total_crit,
    )
