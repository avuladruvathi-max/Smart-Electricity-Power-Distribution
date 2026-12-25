"""Overload detection, N-1 contingency screening (LODF/Sherman-Morrison), risk scoring & Monte Carlo."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.grid_data import build_hourly_bus_demands
from src.linear_algebra import compute_linear_algebra_diagnostics, solve_dc_power_flow
from src.models import (
    ContingencyRecord,
    GridNetwork,
    LinearAlgebraDiagnostics,
    PowerFlowResult,
    RiskAssessment,
)


def build_line_status_table(grid: GridNetwork, flow: PowerFlowResult) -> pd.DataFrame:
    """Create a structured DataFrame of all transmission lines and their live electrical metrics."""
    rows = []
    for e, line in enumerate(grid.lines):
        from_name = grid.bus_by_id(line.from_bus).name
        to_name = grid.bus_by_id(line.to_bus).name
        rows.append(
            {
                "Line ID": line.id,
                "Corridor": line.name,
                "From": f"B{line.from_bus} ({from_name})",
                "To": f"B{line.to_bus} ({to_name})",
                "Flow (MW)": round(float(flow.line_flows_mw[e]), 2),
                "Abs Flow (MW)": round(abs(float(flow.line_flows_mw[e])), 2),
                "Capacity (MW)": round(line.capacity_mw, 1),
                "Loading (%)": round(float(flow.line_loading_pct[e]), 1),
                "Headroom (MW)": round(
                    line.capacity_mw - abs(float(flow.line_flows_mw[e])), 2
                )
                if line.online
                else 0.0,
                "Reactance (pu)": round(line.reactance_pu, 3),
                "Susceptance b": round(line.susceptance, 2),
                "Loss (MW)": round(float(flow.line_losses_mw[e]), 3),
                "Status": flow.line_statuses[e],
            }
        )
    return pd.DataFrame(rows)


def compute_n_minus_1_contingency(
    grid: GridNetwork,
    base_flow: Optional[PowerFlowResult] = None,
    base_diag: Optional[LinearAlgebraDiagnostics] = None,
) -> List[ContingencyRecord]:
    """
    Perform N-1 single-line contingency analysis using the Linear Algebra PTDF/LODF
    (Sherman-Morrison rank-1 update) formula:
        LODF_{k, e} = (H_{k, u} - H_{k, v}) / (1 - (H_{e, u} - H_{e, v}))
        f_k' = f_k + LODF_{k, e} * f_e
    Falls back to direct island-aware DC power flow solve if removing line e splits the grid.
    """
    if base_flow is None:
        base_flow = solve_dc_power_flow(grid)
    if base_diag is None:
        base_diag = compute_linear_algebra_diagnostics(grid, base_flow)

    H = base_diag.ptdf_matrix
    bus_idx = grid.bus_index_map()
    base_overloaded = set(base_flow.overloaded_line_ids)
    records: List[ContingencyRecord] = []

    for e, line in enumerate(grid.lines):
        if not line.online:
            continue

        u = bus_idx[line.from_bus]
        v = bus_idx[line.to_bus]
        denom = 1.0 - (H[e, u] - H[e, v])

        if abs(denom) < 1e-6:
            # Rank-1 update is singular -> removing line splits the grid (islanding!)
            alt_grid = grid.copy_with_state(tripped_lines={line.id})
            alt_flow = solve_dc_power_flow(alt_grid)
            causes_island = len(alt_flow.islands) > len(base_flow.islands)
            post_loading = alt_flow.line_loading_pct
            lodf_max = 0.0
        else:
            causes_island = False
            ptdf_diff = H[:, u] - H[:, v]
            lodf_col = ptdf_diff / denom
            lodf_col[e] = -1.0  # Flow on tripped line drops to 0
            post_flows = base_flow.line_flows_mw + lodf_col * base_flow.line_flows_mw[e]
            post_loading = np.array(
                [
                    abs(post_flows[k]) / grid.lines[k].capacity_mw * 100.0
                    if (grid.lines[k].online and k != e)
                    else 0.0
                    for k in range(grid.num_lines)
                ],
                dtype=float,
            )
            lodf_mask = np.ones(grid.num_lines, dtype=bool)
            lodf_mask[e] = False
            lodf_max = float(np.max(np.abs(lodf_col[lodf_mask]))) if grid.num_lines > 1 else 0.0

        worst_idx = int(np.argmax(post_loading)) if len(post_loading) > 0 else 0
        max_load_after = float(post_loading[worst_idx]) if len(post_loading) > 0 else 0.0
        worst_line_id = grid.lines[worst_idx].id if len(post_loading) > 0 else "-"

        overloaded_after = [
            grid.lines[k].id
            for k in range(grid.num_lines)
            if grid.lines[k].online and k != e and post_loading[k] > 100.0 + 1e-6
        ]
        new_overloads = [lid for lid in overloaded_after if lid not in base_overloaded]

        if causes_island or max_load_after > 125.0 or len(new_overloads) >= 2:
            risk = "Critical"
        elif len(new_overloads) == 1 or max_load_after > 100.0:
            risk = "Severe"
        elif max_load_after > 85.0:
            risk = "Moderate"
        else:
            risk = "Safe"

        records.append(
            ContingencyRecord(
                tripped_line_id=line.id,
                tripped_line_name=line.name,
                causes_island=causes_island,
                max_loading_after_pct=round(max_load_after, 1),
                worst_affected_line=worst_line_id,
                num_new_overloads=len(new_overloads),
                overloaded_lines=overloaded_after,
                risk_level=risk,
                lodf_max=round(lodf_max, 3),
            )
        )

    records.sort(key=lambda r: (r.causes_island, r.max_loading_after_pct), reverse=True)
    return records


def compute_lodf_matrix(grid: GridNetwork, diag: LinearAlgebraDiagnostics) -> np.ndarray:
    """Return full m x m Line Outage Distribution Factor matrix using Sherman-Morrison formula."""
    m = grid.num_lines
    H = diag.ptdf_matrix
    bus_idx = grid.bus_index_map()
    lodf = np.zeros((m, m), dtype=float)

    for e, line in enumerate(grid.lines):
        if not line.online:
            continue
        u = bus_idx[line.from_bus]
        v = bus_idx[line.to_bus]
        denom = 1.0 - (H[e, u] - H[e, v])
        if abs(denom) < 1e-6:
            lodf[e, e] = -1.0
            continue
        col = (H[:, u] - H[:, v]) / denom
        col[e] = -1.0
        lodf[:, e] = col
    return lodf


def predict_blackout_risk(
    grid: GridNetwork,
    flow: PowerFlowResult,
    diag: LinearAlgebraDiagnostics,
    contingencies: Optional[List[ContingencyRecord]] = None,
) -> RiskAssessment:
    """
    Calculate a transparent, mathematically weighted Blackout Risk Index (0-100)
    combining DC power flow loading, reserve margin, spectral connectivity (Fiedler value
    & condition number), N-1 contingency fragility, islanding, and load shedding.
    """
    if contingencies is None:
        contingencies = compute_n_minus_1_contingency(grid, flow, diag)

    # 1. Peak Line Loading Component (0 - 100)
    max_load = flow.max_loading_pct
    if max_load <= 60.0:
        loading_comp = max_load * 0.25
    elif max_load <= 90.0:
        loading_comp = 15.0 + (max_load - 60.0) * 1.5
    elif max_load <= 105.0:
        loading_comp = 60.0 + (max_load - 90.0) * 2.0
    else:
        loading_comp = min(100.0, 90.0 + (max_load - 105.0) * 0.5)

    # Bonus pressure for multiple overloaded lines
    loading_comp = min(100.0, loading_comp + 4.0 * len(flow.overloaded_line_ids))

    # 2. Reserve Margin Component (0 - 100)
    rm = flow.reserve_margin_pct
    if rm >= 30.0:
        reserve_comp = 5.0
    elif rm >= 15.0:
        reserve_comp = 5.0 + (30.0 - rm) * 1.8
    elif rm >= 0.0:
        reserve_comp = 32.0 + (15.0 - rm) * 3.8
    else:
        reserve_comp = min(100.0, 89.0 + abs(rm) * 0.5)

    # 3. Spectral Vulnerability (Fiedler value + Condition number) (0 - 100)
    if diag.num_islands > 1 or diag.fiedler_value < 1e-6:
        spectral_comp = 95.0
    else:
        # Healthy 6-14 bus grids typically have lambda_2 in [4, 25], kappa in [5, 50]
        lam_penalty = float(np.clip(100.0 * np.exp(-diag.fiedler_value / 6.0), 0.0, 100.0))
        cond_penalty = (
            100.0
            if not np.isfinite(diag.condition_number)
            else float(np.clip((np.log10(max(diag.condition_number, 1.0)) - 0.6) * 45.0, 0.0, 100.0))
        )
        spectral_comp = 0.6 * lam_penalty + 0.4 * cond_penalty

    # 4. N-1 Contingency Fragility (0 - 100)
    if contingencies:
        bad = sum(1 for c in contingencies if c.risk_level in ("Severe", "Critical"))
        island_triggers = sum(1 for c in contingencies if c.causes_island)
        contingency_comp = min(
            100.0, (bad / len(contingencies)) * 110.0 + island_triggers * 12.0
        )
    else:
        contingency_comp = 100.0

    # 5. Islanding Component (0 - 100)
    islanding_comp = 0.0 if diag.num_islands <= 1 else min(100.0, 45.0 + 30.0 * (diag.num_islands - 1))

    # 6. Active Load Shedding Component (0 - 100)
    shed_ratio = flow.total_shed_mw / flow.total_demand_mw if flow.total_demand_mw > 1e-6 else 0.0
    shedding_comp = min(100.0, shed_ratio * 250.0)

    weights = {
        "Line Loading": 0.30,
        "Reserve Margin": 0.20,
        "Spectral Stability": 0.12,
        "N-1 Contingency": 0.18,
        "Islanding": 0.10,
        "Load Shedding": 0.10,
    }

    score = (
        weights["Line Loading"] * loading_comp
        + weights["Reserve Margin"] * reserve_comp
        + weights["Spectral Stability"] * spectral_comp
        + weights["N-1 Contingency"] * contingency_comp
        + weights["Islanding"] * islanding_comp
        + weights["Load Shedding"] * shedding_comp
    )
    score = float(np.clip(score, 0.0, 100.0))

    if score >= 75.0 or flow.total_shed_mw > 1.0 or diag.num_islands > 1:
        tier = "CRITICAL"
    elif score >= 50.0 or len(flow.overloaded_line_ids) > 0:
        tier = "HIGH"
    elif score >= 28.0:
        tier = "MODERATE"
    else:
        tier = "LOW"

    recs: List[str] = []
    if flow.overloaded_line_ids:
        recs.append(
            f"Run Smart Distribution (DC-OPF) immediately to relieve overloaded line(s): {', '.join(flow.overloaded_line_ids)}."
        )
    if rm < 15.0:
        recs.append(
            f"Spinning reserve is tight ({rm:.1f}%). Bring peaking units online or shed non-critical industrial demand."
        )
    if diag.num_islands > 1:
        recs.append(
            f"Grid is split into {diag.num_islands} electrical islands (rank={diag.rank} < n={grid.num_buses}). Restore tie-lines to re-synchronize."
        )
    if contingencies:
        crit = [c.tripped_line_id for c in contingencies if c.risk_level == "Critical"]
        if crit:
            recs.append(
                f"Reinforce or monitor critical N-1 corridors ({', '.join(crit[:4])}); any trip risks cascading failure."
            )
    if not recs:
        recs.append("Grid is operating securely within thermal limits with healthy N-1 redundancy.")

    return RiskAssessment(
        overall_score=round(score, 1),
        risk_tier=tier,
        loading_component=round(loading_comp, 1),
        reserve_component=round(reserve_comp, 1),
        spectral_component=round(spectral_comp, 1),
        contingency_component=round(contingency_comp, 1),
        islanding_component=round(islanding_comp, 1),
        shedding_component=round(shedding_comp, 1),
        weights=weights,
        recommendations=recs,
    )


def compute_24h_forecast(
    grid: GridNetwork,
    extra_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Evaluate grid demand, generation, max loading, and blackout risk across all 24 hours."""
    rows = []
    for hr in range(24):
        demands = build_hourly_bus_demands(grid, hr, extra_multiplier)
        hr_grid = grid.copy_with_state(bus_demand_override=demands)
        flow = solve_dc_power_flow(hr_grid)
        diag = compute_linear_algebra_diagnostics(hr_grid, flow)
        # Fast proxy for 24h curve without recomputing full island fallback 24x unnecessarily
        risk = predict_blackout_risk(hr_grid, flow, diag)
        rows.append(
            {
                "Hour": hr,
                "Time": f"{hr:02d}:00",
                "Total Demand (MW)": round(flow.total_demand_mw, 1),
                "Served (MW)": round(flow.total_served_mw, 1),
                "Online Capacity (MW)": round(flow.total_online_capacity_mw, 1),
                "Shed (MW)": round(flow.total_shed_mw, 1),
                "Max Line Loading (%)": round(flow.max_loading_pct, 1),
                "Overloaded Lines": len(flow.overloaded_line_ids),
                "Reserve Margin (%)": round(flow.reserve_margin_pct, 1),
                "Blackout Risk": round(risk.overall_score, 1),
                "Risk Tier": risk.risk_tier,
            }
        )
    return pd.DataFrame(rows)


def run_monte_carlo_risk_simulation(
    grid: GridNetwork,
    num_trials: int = 300,
    load_volatility_pct: float = 12.0,
    line_outage_prob: float = 0.04,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Fast vectorized/batched Monte Carlo stress test using the PTDF sensitivity matrix
    to estimate blackout probability under random demand fluctuations and line faults.
    """
    rng = np.random.default_rng(seed)
    base_flow = solve_dc_power_flow(grid)
    diag = compute_linear_algebra_diagnostics(grid, base_flow)
    H = diag.ptdf_matrix

    base_d = base_flow.demand_mw
    base_f = base_flow.line_flows_mw
    caps = np.array([ln.capacity_mw for ln in grid.lines], dtype=float)
    online_mask = np.array([ln.online for ln in grid.lines], dtype=bool)
    online_cap = base_flow.total_online_capacity_mw
    slack_pos = grid.bus_index_map()[grid.slack_bus_id]

    sigma = load_volatility_pct / 100.0
    max_loadings = np.zeros(num_trials, dtype=float)
    overload_counts = np.zeros(num_trials, dtype=int)
    deficits = np.zeros(num_trials, dtype=float)
    sheds = np.zeros(num_trials, dtype=float)
    island_counts = np.zeros(num_trials, dtype=int)
    is_islanded = np.zeros(num_trials, dtype=bool)
    is_blackout = np.zeros(num_trials, dtype=bool)
    num_outages = np.zeros(num_trials, dtype=int)

    lodf_mat = compute_lodf_matrix(grid, diag)
    base_num_islands = len(base_flow.islands)
    bus_idx = grid.bus_index_map()

    # Precompute which single lines would cause a singular LODF update (islanding cut edges)
    singular_lines = np.zeros(grid.num_lines, dtype=bool)
    for e, ln in enumerate(grid.lines):
        if not ln.online:
            continue
        u = bus_idx[ln.from_bus]
        v = bus_idx[ln.to_bus]
        if abs(1.0 - (H[e, u] - H[e, v])) < 1e-6:
            singular_lines[e] = True

    for t in range(num_trials):
        # Random Gaussian demand perturbation (clipped >= 0.4x)
        noise = rng.normal(loc=1.0, scale=sigma, size=grid.num_buses)
        pert_d = base_d * np.clip(noise, 0.4, 1.8)
        delta_d = pert_d - base_d

        # Detect random simultaneous line outages across online lines
        failed = np.array([], dtype=int)
        if line_outage_prob > 0.0 and np.any(online_mask):
            online_indices = np.where(online_mask)[0]
            rand_draws = rng.random(len(online_indices))
            failed = online_indices[rand_draws < line_outage_prob]

        n_out = int(len(failed))
        trial_islands = base_num_islands
        trial_shed = 0.0

        # Case A: Fast PTDF update (0 outages) or non-singular single-line LODF update
        use_exact_solve = (n_out >= 2) or (n_out == 1 and singular_lines[int(failed[0])])

        if not use_exact_solve:
            delta_p = -delta_d.copy()
            delta_p[slack_pos] += float(np.sum(delta_d))
            f_trial = base_f + H @ delta_p
            active = online_mask.copy()

            if n_out == 1:
                e = int(failed[0])
                active[e] = False
                f_trial = f_trial + lodf_mat[:, e] * f_trial[e]
                f_trial[e] = 0.0

            loading = np.zeros(grid.num_lines, dtype=float)
            loading[active] = np.abs(f_trial[active]) / caps[active] * 100.0
            mx = float(np.max(loading)) if np.any(active) else 0.0
            ov = int(np.sum(loading > 100.0))
            tot_d = float(np.sum(pert_d))
            deficit = max(0.0, tot_d - online_cap)
            trial_shed = deficit
        else:
            # Case B: Multiple simultaneous line failures OR island-splitting single failure
            # Use exact island-aware DC power flow for true multi-outage & islanding fidelity
            failed_ids = {grid.lines[int(e)].id for e in failed}
            pert_demand_map = {b.id: float(pert_d[bus_idx[b.id]]) for b in grid.buses}
            trial_grid = grid.copy_with_state(
                tripped_lines=failed_ids,
                bus_demand_override=pert_demand_map,
            )
            trial_flow = solve_dc_power_flow(trial_grid)
            mx = float(trial_flow.max_loading_pct)
            ov = len(trial_flow.overloaded_line_ids)
            tot_d = float(np.sum(pert_d))
            deficit = max(0.0, tot_d - trial_flow.total_online_capacity_mw)
            trial_shed = float(trial_flow.total_shed_mw)
            trial_islands = len(trial_flow.islands)

        island_split = trial_islands > base_num_islands
        max_loadings[t] = mx
        overload_counts[t] = ov
        deficits[t] = deficit
        sheds[t] = trial_shed
        island_counts[t] = trial_islands
        is_islanded[t] = island_split
        num_outages[t] = n_out
        is_blackout[t] = (
            (deficit > 1.0)
            or (trial_shed > 1.0)
            or island_split
            or (ov >= 2)
            or (mx >= 120.0)
        )

    df = pd.DataFrame(
        {
            "Trial": np.arange(1, num_trials + 1),
            "Max Loading (%)": np.round(max_loadings, 2),
            "Overloaded Lines": overload_counts,
            "Supply Deficit (MW)": np.round(deficits, 2),
            "Unserved Shed (MW)": np.round(sheds, 2),
            "Random Outages": num_outages,
            "Islands": island_counts,
            "Severe / Blackout Event": is_blackout,
        }
    )

    summary = {
        "blackout_probability_pct": round(float(np.mean(is_blackout) * 100.0), 1),
        "overload_probability_pct": round(float(np.mean(overload_counts > 0) * 100.0), 1),
        "islanding_probability_pct": round(float(np.mean(is_islanded) * 100.0), 1),
        "mean_max_loading_pct": round(float(np.mean(max_loadings)), 1),
        "p95_max_loading_pct": round(float(np.percentile(max_loadings, 95)), 1),
        "worst_loading_pct": round(float(np.max(max_loadings)), 1),
        "avg_deficit_mw": round(float(np.mean(deficits)), 2),
        "avg_shed_mw": round(float(np.mean(sheds)), 2),
    }
    return df, summary
