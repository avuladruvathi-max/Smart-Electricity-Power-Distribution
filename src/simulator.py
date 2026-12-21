"""Power station & transmission line failure cascading blackout simulation engine."""

from __future__ import annotations

from typing import List, Optional, Set

from src.analytics import predict_blackout_risk
from src.linear_algebra import compute_linear_algebra_diagnostics, solve_dc_power_flow
from src.models import CascadeStep, GridNetwork


def simulate_cascading_failure(
    grid: GridNetwork,
    initial_tripped_generators: Optional[Set[str]] = None,
    initial_tripped_lines: Optional[Set[str]] = None,
    overload_trip_threshold_pct: float = 100.0,
    max_steps: int = 12,
    trip_all_overloaded_per_step: bool = True,
) -> List[CascadeStep]:
    """
    Simulate step-by-step cascading failure propagation after generator and/or line outages.

    At each step k:
      1. Rebuild network Laplacian B and detect electrical islands via null-space / connectivity.
      2. Balance each island (priority load shedding if island capacity < demand).
      3. Solve DC power flow B * theta = p.
      4. Trip transmission lines whose loading exceeds overload_trip_threshold_pct.
      5. Repeat until no new lines trip (Stabilized) or served power collapses (< 20% served -> Blackout).
    """
    offline_gens: Set[str] = set(initial_tripped_generators or set())
    offline_lines: Set[str] = set(initial_tripped_lines or set())

    # Include any already-offline components on the input grid
    for g in grid.generators:
        if not g.online:
            offline_gens.add(g.id)
    for ln in grid.lines:
        if not ln.online:
            offline_lines.add(ln.id)

    steps: List[CascadeStep] = []
    prev_tripped_lines: List[str] = sorted(list(initial_tripped_lines or set()))
    prev_tripped_gens: List[str] = sorted(list(initial_tripped_generators or set()))

    for step in range(max_steps + 1):
        sim_grid = grid.copy_with_state(
            tripped_generators=offline_gens,
            tripped_lines=offline_lines,
        )
        flow = solve_dc_power_flow(sim_grid)
        diag = compute_linear_algebra_diagnostics(sim_grid, flow)
        risk = predict_blackout_risk(sim_grid, flow, diag)

        # Find newly overloaded lines above protection relay trip threshold
        candidates = []
        for e, ln in enumerate(sim_grid.lines):
            if ln.online and flow.line_loading_pct[e] > overload_trip_threshold_pct + 1e-6:
                candidates.append((ln.id, float(flow.line_loading_pct[e])))
        candidates.sort(key=lambda item: item[1], reverse=True)

        served_ratio = flow.total_served_mw / flow.total_demand_mw if flow.total_demand_mw > 1e-6 else 1.0

        if served_ratio < 0.25 or flow.total_online_capacity_mw < 1e-6:
            status = "Blackout"
            desc = (
                f"BLACKOUT: Only {flow.total_served_mw:.1f} MW ({served_ratio*100:.1f}%) served "
                f"across {diag.num_islands} island(s)."
            )
        elif not candidates:
            status = "Stabilized"
            if step == 0:
                desc = (
                    "Grid absorbed initial fault with no thermal relay trips. "
                    f"Max loading: {flow.max_loading_pct:.1f}%."
                )
            else:
                desc = (
                    f"Cascade stabilized after {step} step(s). "
                    f"Served: {flow.total_served_mw:.1f}/{flow.total_demand_mw:.1f} MW ({served_ratio*100:.1f}%)."
                )
        else:
            status = "Initial Fault" if step == 0 else "Propagating"
            if trip_all_overloaded_per_step:
                to_trip_desc = ", ".join(f"{lid} ({pct:.0f}%)" for lid, pct in candidates)
            else:
                to_trip_desc = f"{candidates[0][0]} ({candidates[0][1]:.0f}%)"
            desc = (
                f"Protection relays detect thermal overload above {overload_trip_threshold_pct:.0f}% "
                f"on: {to_trip_desc}. Tripping next..."
            )

        steps.append(
            CascadeStep(
                step=step,
                description=desc,
                tripped_lines_this_step=prev_tripped_lines,
                tripped_generators_this_step=prev_tripped_gens,
                cumulative_offline_lines=sorted(list(offline_lines)),
                cumulative_offline_generators=sorted(list(offline_gens)),
                flow_result=flow,
                diagnostics=diag,
                risk_score=risk.overall_score,
                status=status,
            )
        )

        if status in ("Stabilized", "Blackout") or not candidates:
            break

        if trip_all_overloaded_per_step:
            next_trips = [lid for lid, _ in candidates]
        else:
            next_trips = [candidates[0][0]]

        offline_lines.update(next_trips)
        prev_tripped_lines = next_trips
        prev_tripped_gens = []

    return steps
