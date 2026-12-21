"""Page 1: Live Electricity Monitoring & Grid Topology Control Center."""

import pandas as pd
import streamlit as st

from src.analytics import build_line_status_table, compute_24h_forecast
from src.ui import render_hero
from src.visualizations import (
    create_24h_forecast_figure,
    create_generation_mix_bar,
    create_grid_topology_figure,
    create_line_loading_bar,
)

grid = st.session_state["_active_grid"]
flow = st.session_state["_active_flow"]
diag = st.session_state["_active_diag"]
risk = st.session_state["_active_risk"]

render_hero(
    "⚡ Smart Electricity Power Distribution & Blackout Prevention",
    f"{grid.name} — Live SCADA Monitor • Hour {st.session_state['hour_of_day']:02d}:00 • "
    f"DC Solver: {flow.solver_method} (‖Bθ − p‖₂ = {flow.residual_norm:.2e})",
    risk,
)

# Top KPI row
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Total Demand", f"{flow.total_demand_mw:.1f} MW", f"Surge: {st.session_state['demand_multiplier']:.2f}×")
k2.metric("Served Power", f"{flow.total_served_mw:.1f} MW", delta=f"-{flow.total_shed_mw:.1f} MW shed" if flow.total_shed_mw > 0.1 else "100% served", delta_color="inverse" if flow.total_shed_mw > 0.1 else "normal")
k3.metric("Online Capacity", f"{flow.total_online_capacity_mw:.1f} MW", f"Margin: {flow.reserve_margin_pct:.1f}%")
k4.metric("Peak Line Loading", f"{flow.max_loading_pct:.1f}%", f"{len(flow.overloaded_line_ids)} overloaded", delta_color="inverse" if flow.overloaded_line_ids else "normal")
k5.metric("Electrical Islands", f"{diag.num_islands}", f"Rank {diag.rank}/{grid.num_buses}", delta_color="inverse" if diag.num_islands > 1 else "normal")
k6.metric("Resistive Loss", f"{flow.total_losses_mw:.2f} MW", f"λ₂ = {diag.fiedler_value:.2f}")

if flow.overloaded_line_ids:
    st.error(
        f"**OVERLOAD ALERT:** Transmission line(s) {', '.join(flow.overloaded_line_ids)} exceed 100% thermal capacity! "
        "Open **Smart Distribution (OPF)** to automatically rebalance generation."
    )
elif diag.num_islands > 1:
    st.warning(
        f"**ISLANDING DETECTED:** The network has split into **{diag.num_islands} disconnected islands**. "
        "Inspect the Null Space basis in the **Linear Algebra Lab**."
    )

# Interactive network topology + controls
col_t1, col_t2 = st.columns([4, 1])
with col_t2:
    show_labels = st.toggle("Show MW/% labels", value=True)
    color_by_fiedler = st.toggle("Fiedler cut view (v₂)", value=False, help="Color buses by the sign of the 2nd eigenvector of Laplacian B to reveal the weakest graph cut.")
with col_t1:
    st.caption(grid.description)

fig_topo = create_grid_topology_figure(
    grid,
    flow,
    title=f"Live Network Topology — {grid.name} ({st.session_state['hour_of_day']:02d}:00)",
    fiedler_vector=diag.fiedler_vector if color_by_fiedler else None,
    height=500,
    show_line_labels=show_labels,
)
st.plotly_chart(fig_topo, width="stretch")

# Mid charts
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(create_line_loading_bar(grid, flow), width="stretch")
with c2:
    st.plotly_chart(create_generation_mix_bar(grid, flow), width="stretch")

# 24-hour demand & risk curve (use unscaled base grid with active outages to avoid double-scaling)
base_grid_for_24h = st.session_state.get("_base_grid_with_outages", grid)
df_24h = compute_24h_forecast(
    base_grid_for_24h,
    extra_multiplier=float(st.session_state["demand_multiplier"]),
)
st.plotly_chart(
    create_24h_forecast_figure(df_24h, active_hour=int(st.session_state["hour_of_day"])),
    width="stretch",
)

# Live status tables
t_bus, t_gen, t_line = st.tabs(["🏢 Bus Telemetry", "🏭 Power Stations", "🔌 Transmission Lines"])

with t_bus:
    bus_idx = grid.bus_index_map()
    bus_rows = [
        {
            "Bus": f"B{b.id}",
            "Name": b.name,
            "Type": b.bus_type.title(),
            "Zone": b.zone,
            "Critical": "★ Yes" if b.is_critical else "No",
            "Priority": b.priority,
            "Gen (MW)": round(float(flow.generation_mw[bus_idx[b.id]]), 2),
            "Demand (MW)": round(float(flow.demand_mw[bus_idx[b.id]]), 2),
            "Served (MW)": round(float(flow.served_demand_mw[bus_idx[b.id]]), 2),
            "Shed (MW)": round(float(flow.shed_demand_mw[bus_idx[b.id]]), 2),
            "Angle θ (°)": round(float(flow.theta_deg[bus_idx[b.id]]), 3),
        }
        for b in grid.buses
    ]
    st.dataframe(pd.DataFrame(bus_rows), width="stretch", hide_index=True)

with t_gen:
    bus_idx = grid.bus_index_map()
    gen_rows = []
    for g in grid.generators:
        # Show actual balanced bus generation when online
        gen_rows.append(
            {
                "Unit ID": g.id,
                "Power Station": g.name,
                "Bus": f"B{g.bus_id}",
                "Fuel": g.fuel_type,
                "Status": "Online" if g.online else "TRIPPED",
                "Min (MW)": g.min_mw,
                "Max (MW)": g.max_mw,
                "Scheduled (MW)": round(g.base_dispatch_mw, 1) if g.online else 0.0,
                "Cost ($/MWh)": g.cost_per_mwh,
            }
        )
    st.dataframe(pd.DataFrame(gen_rows), width="stretch", hide_index=True)

with t_line:
    df_lines = build_line_status_table(grid, flow)
    st.dataframe(df_lines, width="stretch", hide_index=True)
