"""Core Linear Algebra engine for DC power flow, graph Laplacians, and matrix diagnostics."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg

from src.models import GridNetwork, LinearAlgebraDiagnostics, PowerFlowResult


def build_incidence_and_susceptance(
    grid: GridNetwork,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Construct the node-edge incidence matrix A (n x m), diagonal susceptance matrix D_b (m x m),
    and weighted graph Laplacian B = A @ D_b @ A.T (n x n).
    """
    n = grid.num_buses
    m = grid.num_lines
    bus_idx = grid.bus_index_map()

    A = np.zeros((n, m), dtype=float)
    b_vec = np.zeros(m, dtype=float)
    active_line_indices: List[int] = []

    for e, line in enumerate(grid.lines):
        if not line.online:
            continue
        u = bus_idx[line.from_bus]
        v = bus_idx[line.to_bus]
        A[u, e] = 1.0
        A[v, e] = -1.0
        b_vec[e] = line.susceptance
        active_line_indices.append(e)

    D_b = np.diag(b_vec)
    B = A @ D_b @ A.T
    # Enforce exact symmetry to remove tiny floating-point asymmetry
    B = 0.5 * (B + B.T)
    return A, D_b, B, active_line_indices


def find_connected_islands(grid: GridNetwork) -> List[List[int]]:
    """Find connected components (electrical islands) of bus IDs using online lines."""
    adj: Dict[int, List[int]] = {b.id: [] for b in grid.buses}
    for line in grid.lines:
        if line.online:
            adj[line.from_bus].append(line.to_bus)
            adj[line.to_bus].append(line.from_bus)

    visited = set()
    islands: List[List[int]] = []
    for b in grid.buses:
        if b.id in visited:
            continue
        comp: List[int] = []
        queue = deque([b.id])
        visited.add(b.id)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        islands.append(sorted(comp))
    return islands


def _classify_line_status(loading_pct: float, online: bool) -> str:
    if not online:
        return "Offline"
    if loading_pct > 100.0 + 1e-6:
        return "Overloaded"
    if loading_pct >= 90.0:
        return "Critical"
    if loading_pct >= 70.0:
        return "Warning"
    return "Normal"


def _balance_island_generation_and_load(
    grid: GridNetwork,
    island_bus_ids: List[int],
    gen_by_id: Dict[str, float],
    bus_demand: np.ndarray,
    bus_idx: Dict[int, int],
    pre_shed_mw: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Dict[str, float]]:
    """
    Ensure nodal balance sum(g_i - d_i) = 0 inside an electrical island.
    - Respects optional pre_shed_mw (e.g., from an applied OPF solution).
    - Sheds lowest-priority loads first if remaining demand exceeds online max generation.
    - Dispatches slack/headroom generators when feasible.
    Returns (generation_mw, served_demand_mw, shed_demand_mw, slack_bus_id_used, actual_gen_dispatch).
    """
    island_set = set(island_bus_ids)
    island_indices = [bus_idx[bid] for bid in island_bus_ids]
    island_gens = [g for g in grid.generators if g.online and g.bus_id in island_set]
    offline_island_gens = [g for g in grid.generators if not g.online and g.bus_id in island_set]

    g_bus = np.zeros(grid.num_buses, dtype=float)
    d_served = np.zeros(grid.num_buses, dtype=float)
    d_shed = np.zeros(grid.num_buses, dtype=float)
    actual_dispatch: Dict[str, float] = {g.id: 0.0 for g in offline_island_gens}

    # Start by applying any explicit OPF shed override inside this island
    effective_demand = bus_demand.copy()
    if pre_shed_mw is not None:
        for i in island_indices:
            cut = float(np.clip(pre_shed_mw[i], 0.0, effective_demand[i]))
            d_shed[i] += cut
            effective_demand[i] -= cut

    total_demand = float(np.sum(effective_demand[island_indices]))

    # Dead island: no online generation
    if not island_gens:
        for i in island_indices:
            d_shed[i] += effective_demand[i]
        return g_bus, d_served, d_shed, island_bus_ids[0], actual_dispatch

    total_max_cap = float(sum(g.max_mw for g in island_gens))
    total_min_cap = float(sum(g.min_mw for g in island_gens))

    # Choose slack bus: prefer global slack if in island & has online gen, else largest gen bus
    slack_bus = island_bus_ids[0]
    online_gen_buses = {g.bus_id for g in island_gens}
    if grid.slack_bus_id in online_gen_buses:
        slack_bus = grid.slack_bus_id
    else:
        best_gen = max(island_gens, key=lambda g: g.max_mw)
        slack_bus = best_gen.bus_id

    # Step 1: Handle demand exceeding total available generation (priority load shedding)
    if total_demand > total_max_cap:
        deficit = total_demand - total_max_cap
        # Start with all remaining effective demand served, shed lowest-priority buses first
        for i in island_indices:
            d_served[i] = effective_demand[i]

        sorted_buses = sorted(
            [b for b in grid.buses if b.id in island_set],
            key=lambda b: (b.priority, b.id),
        )
        for b in sorted_buses:
            if deficit <= 1e-9:
                break
            idx = bus_idx[b.id]
            cut = min(d_served[idx], deficit)
            d_served[idx] -= cut
            d_shed[idx] += cut
            deficit -= cut

        for g in island_gens:
            g_bus[bus_idx[g.bus_id]] += g.max_mw
            actual_dispatch[g.id] = float(g.max_mw)
        return g_bus, d_served, d_shed, slack_bus, actual_dispatch

    # Step 2: Normal island — serve all remaining effective demand and balance generators
    for i in island_indices:
        d_served[i] = effective_demand[i]

    current_dispatch = {
        g.id: float(np.clip(gen_by_id.get(g.id, g.base_dispatch_mw), 0.0, g.max_mw))
        for g in island_gens
    }
    total_current = sum(current_dispatch.values())
    mismatch = total_demand - total_current  # >0 means need more gen, <0 means reduce gen

    # First absorb mismatch with slack bus generator(s), then distribute by merit/cost
    ordered_gens = sorted(
        island_gens,
        key=lambda g: (0 if g.bus_id == slack_bus else 1, g.cost_per_mwh if mismatch > 0 else -g.cost_per_mwh),
    )

    if mismatch > 1e-9:
        for g in ordered_gens:
            if mismatch <= 1e-9:
                break
            headroom = g.max_mw - current_dispatch[g.id]
            add = min(headroom, mismatch)
            current_dispatch[g.id] += add
            mismatch -= add
    elif mismatch < -1e-9:
        excess = -mismatch
        # First respect min_mw bounds
        for g in ordered_gens:
            if excess <= 1e-9:
                break
            reducible = max(0.0, current_dispatch[g.id] - g.min_mw)
            sub = min(reducible, excess)
            current_dispatch[g.id] -= sub
            excess -= sub
        # If total demand < total min_mw (or pre-shed lowered load), allow scaling down below min_mw to keep balance
        if excess > 1e-9:
            for g in ordered_gens:
                if excess <= 1e-9:
                    break
                reducible = current_dispatch[g.id]
                sub = min(reducible, excess)
                current_dispatch[g.id] -= sub
                excess -= sub

    for g in island_gens:
        g_bus[bus_idx[g.bus_id]] += current_dispatch[g.id]
        actual_dispatch[g.id] = float(current_dispatch[g.id])

    return g_bus, d_served, d_shed, slack_bus, actual_dispatch


def solve_dc_power_flow(
    grid: GridNetwork,
    generator_dispatch: Optional[Dict[str, float]] = None,
    bus_demand_override: Optional[Dict[int, float]] = None,
    preferred_solver: str = "auto",
    bus_shed_override: Optional[Dict[int, float]] = None,
) -> PowerFlowResult:
    """
    Solve the Linear Algebra DC Power Flow system:
        B * theta = p_pu = (g - d_served) / base_mva
        f = diag(b) * A^T * theta * base_mva

    Handles both fully connected grids and multi-island failure states cleanly.
    """
    n = grid.num_buses
    m = grid.num_lines
    bus_idx = grid.bus_index_map()
    A, D_b, B, _ = build_incidence_and_susceptance(grid)

    raw_demand = np.array(
        [
            float(bus_demand_override.get(b.id, b.base_demand_mw))
            if bus_demand_override
            else float(b.base_demand_mw)
            for b in grid.buses
        ],
        dtype=float,
    )
    pre_shed_mw = None
    if bus_shed_override is not None:
        pre_shed_mw = np.array(
            [float(max(0.0, bus_shed_override.get(b.id, 0.0))) for b in grid.buses],
            dtype=float,
        )
    gen_by_id = generator_dispatch or {g.id: g.base_dispatch_mw for g in grid.generators}

    islands = find_connected_islands(grid)

    g_total = np.zeros(n, dtype=float)
    d_served = np.zeros(n, dtype=float)
    d_shed = np.zeros(n, dtype=float)
    theta_rad = np.zeros(n, dtype=float)
    actual_gen_dispatch: Dict[str, float] = {g.id: 0.0 for g in grid.generators}
    solver_used = "Cholesky"
    slack_bus_used = grid.slack_bus_id

    for island_idx, comp in enumerate(islands):
        g_isl, ds_isl, dsh_isl, comp_slack, isl_dispatch = _balance_island_generation_and_load(
            grid, comp, gen_by_id, raw_demand, bus_idx, pre_shed_mw=pre_shed_mw
        )
        g_total += g_isl
        d_served += ds_isl
        d_shed += dsh_isl
        actual_gen_dispatch.update(isl_dispatch)
        if grid.slack_bus_id in comp or island_idx == 0:
            slack_bus_used = comp_slack

        if len(comp) == 1:
            theta_rad[bus_idx[comp[0]]] = 0.0
            continue

        p_isl_pu = (g_isl - ds_isl) / grid.base_mva
        comp_indices = [bus_idx[bid] for bid in comp]
        slack_pos = bus_idx[comp_slack]
        red_indices = [i for i in comp_indices if i != slack_pos]

        B_red = B[np.ix_(red_indices, red_indices)]
        p_red = p_isl_pu[red_indices]

        theta_red = None
        if preferred_solver in ("auto", "cholesky"):
            try:
                c, lower = linalg.cho_factor(B_red, lower=True, check_finite=True)
                theta_red = linalg.cho_solve((c, lower), p_red)
                solver_used = "Cholesky"
            except (linalg.LinAlgError, ValueError):
                theta_red = None

        if theta_red is None and preferred_solver in ("auto", "cholesky", "lu"):
            try:
                lu, piv = linalg.lu_factor(B_red)
                theta_red = linalg.lu_solve((lu, piv), p_red)
                solver_used = "LU"
            except (linalg.LinAlgError, ValueError):
                theta_red = None

        if theta_red is None:
            theta_red = np.linalg.pinv(B_red) @ p_red
            solver_used = "Pseudoinverse"

        theta_rad[slack_pos] = 0.0
        for local_i, global_i in enumerate(red_indices):
            theta_rad[global_i] = float(theta_red[local_i])

    net_inj = g_total - d_served
    p_pu = net_inj / grid.base_mva
    residual_norm = float(np.linalg.norm(B @ theta_rad - p_pu, ord=2))

    # Transmission line flows: f = diag(b) * A^T * theta * base_mva
    line_flows_mw = (D_b @ (A.T @ theta_rad)) * grid.base_mva
    line_loading_pct = np.zeros(m, dtype=float)
    line_losses_mw = np.zeros(m, dtype=float)
    line_statuses: List[str] = []
    overloaded_ids: List[str] = []
    warning_ids: List[str] = []
    critical_ids: List[str] = []

    for e, line in enumerate(grid.lines):
        if not line.online:
            line_flows_mw[e] = 0.0
            line_loading_pct[e] = 0.0
            line_losses_mw[e] = 0.0
            line_statuses.append("Offline")
            continue
        loading = abs(line_flows_mw[e]) / line.capacity_mw * 100.0
        line_loading_pct[e] = float(loading)
        # Approximate resistive loss: (P / base_mva)^2 * R * base_mva
        f_pu = line_flows_mw[e] / grid.base_mva
        line_losses_mw[e] = float((f_pu ** 2) * line.resistance_pu * grid.base_mva)
        status = _classify_line_status(loading, True)
        line_statuses.append(status)
        if status == "Overloaded":
            overloaded_ids.append(line.id)
        elif status == "Critical":
            critical_ids.append(line.id)
        elif status == "Warning":
            warning_ids.append(line.id)

    total_gen = float(np.sum(g_total))
    total_dem = float(np.sum(raw_demand))
    total_served = float(np.sum(d_served))
    total_shed = float(np.sum(d_shed))
    total_losses = float(np.sum(line_losses_mw))
    total_online_cap = float(sum(g.max_mw for g in grid.generators if g.online))
    reserve_margin_pct = (
        (total_online_cap - total_dem) / total_dem * 100.0 if total_dem > 1e-9 else 100.0
    )
    max_loading = float(np.max(line_loading_pct)) if m > 0 else 0.0

    return PowerFlowResult(
        theta_rad=theta_rad,
        theta_deg=np.degrees(theta_rad),
        net_injection_mw=net_inj,
        generation_mw=g_total,
        demand_mw=raw_demand,
        served_demand_mw=d_served,
        shed_demand_mw=d_shed,
        line_flows_mw=line_flows_mw,
        line_loading_pct=line_loading_pct,
        line_losses_mw=line_losses_mw,
        line_statuses=line_statuses,
        islands=islands,
        residual_norm=residual_norm,
        solver_method=solver_used,
        slack_bus_used=slack_bus_used,
        total_generation_mw=total_gen,
        total_demand_mw=total_dem,
        total_served_mw=total_served,
        total_shed_mw=total_shed,
        total_losses_mw=total_losses,
        total_online_capacity_mw=total_online_cap,
        reserve_margin_pct=reserve_margin_pct,
        max_loading_pct=max_loading,
        overloaded_line_ids=overloaded_ids,
        warning_line_ids=warning_ids,
        critical_line_ids=critical_ids,
        generator_dispatch_mw=actual_gen_dispatch,
    )


def compute_linear_algebra_diagnostics(
    grid: GridNetwork,
    flow: Optional[PowerFlowResult] = None,
) -> LinearAlgebraDiagnostics:
    """
    Compute full Linear Algebra diagnostics of the power grid:
    - Incidence matrix A, susceptance diag(b), Laplacian B, reduced B_red
    - Power Transfer Distribution Factor (PTDF) matrix H
    - LU factorization (P, L, U) and reconstruction error
    - Cholesky factorization (when SPD)
    - SVD (U, Sigma, V^T)
    - Eigenvalue decomposition (Fiedler value lambda_2 & Fiedler vector v_2)
    - Null space ker(B) (dimension equals number of electrical islands)
    - Rank, determinant, trace, norms, condition number kappa(B_red)
    """
    n = grid.num_buses
    bus_idx = grid.bus_index_map()
    A, D_b, B, active_line_indices = build_incidence_and_susceptance(grid)

    slack_pos = bus_idx[grid.slack_bus_id]
    reduced_bus_indices = [i for i in range(n) if i != slack_pos]
    B_red = B[np.ix_(reduced_bus_indices, reduced_bus_indices)]

    # Eigen-decomposition of symmetric Laplacian B
    eigenvalues, eigenvectors = np.linalg.eigh(B)
    eigenvalues = np.where(np.abs(eigenvalues) < 1e-12, 0.0, eigenvalues)
    fiedler_value = float(eigenvalues[1]) if n >= 2 else 0.0
    fiedler_vector = eigenvectors[:, 1] if n >= 2 else np.zeros(n)

    # Null space basis of B
    null_sp = linalg.null_space(B, rcond=1e-9)
    rank = int(np.linalg.matrix_rank(B, tol=1e-9))
    num_islands = int(n - rank)

    # LU factorization of B_red
    lu_p, lu_l, lu_u = linalg.lu(B_red)
    lu_err = float(np.linalg.norm(lu_p @ lu_l @ lu_u - B_red, ord="fro"))

    # Cholesky factorization of B_red (valid iff strictly SPD)
    cholesky_l: Optional[np.ndarray] = None
    cholesky_is_spd = False
    try:
        cholesky_l = np.linalg.cholesky(B_red)
        cholesky_is_spd = True
    except np.linalg.LinAlgError:
        cholesky_l = None
        cholesky_is_spd = False

    # SVD of B_red
    svd_u, svd_s, svd_vt = np.linalg.svd(B_red, full_matrices=True)
    min_sv = float(np.min(svd_s)) if len(svd_s) > 0 else 0.0
    max_sv = float(np.max(svd_s)) if len(svd_s) > 0 else 0.0
    cond_num = float(max_sv / min_sv) if min_sv > 1e-12 else float("inf")

    # Determinant (sign * exp(logdet) or direct for small/medium n)
    try:
        det_red = float(np.linalg.det(B_red))
    except np.linalg.LinAlgError:
        det_red = 0.0

    # PTDF matrix H = diag(b) * A^T * B_red^+ (embedded into n x n)
    B_inv_full = np.zeros((n, n), dtype=float)
    if min_sv > 1e-10:
        B_red_inv = np.linalg.inv(B_red)
    else:
        B_red_inv = np.linalg.pinv(B_red)
    B_inv_full[np.ix_(reduced_bus_indices, reduced_bus_indices)] = B_red_inv
    ptdf = D_b @ A.T @ B_inv_full

    # Norms
    trace_b = float(np.trace(B))
    frob_norm = float(np.linalg.norm(B_red, ord="fro"))
    spec_norm = float(np.linalg.norm(B_red, ord=2))

    if flow is None:
        flow = solve_dc_power_flow(grid)

    p_l1 = float(np.linalg.norm(flow.net_injection_mw, ord=1))
    p_l2 = float(np.linalg.norm(flow.net_injection_mw, ord=2))
    f_linf = float(np.linalg.norm(flow.line_flows_mw, ord=np.inf)) if len(flow.line_flows_mw) > 0 else 0.0

    return LinearAlgebraDiagnostics(
        incidence_matrix=A,
        susceptance_diag=D_b,
        laplacian_matrix=B,
        reduced_laplacian=B_red,
        ptdf_matrix=ptdf,
        lu_p=lu_p,
        lu_l=lu_l,
        lu_u=lu_u,
        lu_reconstruction_error=lu_err,
        cholesky_l=cholesky_l,
        cholesky_is_spd=cholesky_is_spd,
        svd_u=svd_u,
        svd_singular_values=svd_s,
        svd_vt=svd_vt,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
        fiedler_value=fiedler_value,
        fiedler_vector=fiedler_vector,
        null_space=null_sp,
        rank=rank,
        num_islands=num_islands,
        determinant_red=det_red,
        trace_b=trace_b,
        condition_number=cond_num,
        frobenius_norm=frob_norm,
        spectral_norm=spec_norm,
        min_singular_value=min_sv,
        injection_l1_norm=p_l1,
        injection_l2_norm=p_l2,
        flow_linf_norm=f_linf,
        active_line_indices=active_line_indices,
        reduced_bus_indices=reduced_bus_indices,
    )
