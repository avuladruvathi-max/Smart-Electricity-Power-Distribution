"""Page 3: Smart Electricity Distribution via DC Optimal Power Flow (SciPy HiGHS)."""

import pandas as pd
import streamlit as st

from src.optimizer import optimize_power_distribution
from src.ui import get_current_opf_context_key, render_hero
from src.visualizations import create_grid_topology_figure, create_opf_comparison_charts

grid = st.session_state["_active_grid"]
flow = st.session_state["_active_flow"]
risk = st.session_state["_active_risk"]

render_hero(
    "🧠 Smart Electricity Distribution (DC-OPF)",
    "Linear Programming Redispatch via SciPy HiGHS — Minimizes Cost & Overloads While Protecting Critical Buses",
    risk,
)

st.markdown(
    r"""
    <div class="math-card">
    <b>Optimization Formulation (Linear Program):</b><br>
    Minimize &nbsp; <code>∑ cₖ·gₖ + ∑ (Penalty · Priorityᵢ)·sᵢ</code> &nbsp;&nbsp; subject to:<br>
    • Nodal DC Balance: &nbsp; <code>B·θ − g − s = −d</code> &nbsp; (<i>θ<sub>ref</sub> = 0</i> per island)<br>
    • Thermal Line Limits: &nbsp; <code>−α·Fₘₐₓ ≤ diag(b)·Aᵀ·θ ≤ α·Fₘₐₓ</code><br>
    • Generator & Shed Bounds: &nbsp; <code>0 ≤ gₖ ≤ Gₖ,ₘₐₓ</code>, &nbsp; <code>0 ≤ sᵢ ≤ dᵢ</code>
    </div>
    """,
    unsafe_allow_html=True,
)

c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.2, 1.2, 1.0])
with c_ctrl1:
    thermal_cap_pct = st.slider(
        "Target Max Line Loading α (%)",
        min_value=75,
        max_value=100,
        value=95,
        step=5,
        help="Setting α = 90–95% leaves an N-1 safety buffer on every transmission line.",
    )
with c_ctrl2:
    shed_penalty = st.slider(
        "Base Load-Shedding Penalty ($/MWh)",
        min_value=500,
        max_value=5000,
        value=1500,
        step=250,
    )
with c_ctrl3:
    st.write("")
    st.write("")
    apply_clicked = st.button("🚀 Apply Optimal Dispatch to Live Grid", type="primary", width="stretch")

opt = optimize_power_distribution(
    grid,
    shed_penalty_base=float(shed_penalty),
    max_loading_limit_pct=float(thermal_cap_pct),
)

if apply_clicked and opt.success:
    st.session_state["dispatch_override"] = opt.optimal_dispatch
    st.session_state["shed_override"] = opt.optimal_shed_by_bus
    st.session_state["_opf_context_key"] = get_current_opf_context_key()
    st.rerun()

if opt.success:
    st.success(f"✅ {opt.message}")
else:
    st.error(opt.message)

# Before vs After KPIs
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Overloaded Lines",
    f"{opt.after_overloads}",
    delta=f"{opt.after_overloads - opt.before_overloads:+d} vs before",
    delta_color="inverse",
)
k2.metric(
    "Peak Line Loading",
    f"{opt.after_max_loading_pct:.1f}%",
    delta=f"{opt.after_max_loading_pct - opt.before_max_loading_pct:+.1f}%",
    delta_color="inverse",
)
k3.metric(
    "Generation Cost",
    f"${opt.after_cost_per_hr:,.0f}/hr",
    delta=f"{opt.cost_delta_per_hr:+,.0f}/hr",
    delta_color="inverse",
)
k4.metric(
    "Load Shedding",
    f"{opt.after_shed_mw:.1f} MW",
    delta=f"{opt.after_shed_mw - opt.before_shed_mw:+.1f} MW",
    delta_color="inverse",
)
k5.metric(
    "Critical Buses Protected",
    f"{opt.critical_buses_protected} / {opt.total_critical_buses}",
    "Hospitals / Airports",
)

# Comparison charts
fig_gen, fig_line = create_opf_comparison_charts(grid, opt)
ch1, ch2 = st.columns(2)
with ch1:
    st.plotly_chart(fig_gen, width="stretch")
with ch2:
    st.plotly_chart(fig_line, width="stretch")

# Side-by-side topology maps (Before vs After)
st.markdown("### Before vs. After Network Flow Comparison")
t1, t2 = st.columns(2)
with t1:
    st.plotly_chart(
        create_grid_topology_figure(
            grid,
            opt.before_flow,
            title=f"BEFORE Optimization (Max: {opt.before_max_loading_pct:.1f}%)",
            height=440,
            show_line_labels=True,
            show_flow_arrows=True,
            only_alert_labels=(grid.num_buses >= 14),
        ),
        width="stretch",
    )
with t2:
    served_override = {
        b.id: float(max(0.0, b.base_demand_mw - opt.optimal_shed_by_bus.get(b.id, 0.0)))
        for b in grid.buses
    }
    after_grid = grid.copy_with_state(
        generator_dispatch_override=opt.optimal_dispatch,
        bus_demand_override=served_override,
    )
    st.plotly_chart(
        create_grid_topology_figure(
            after_grid,
            opt.after_flow,
            title=f"AFTER Smart OPF (Max: {opt.after_max_loading_pct:.1f}%)",
            height=440,
            show_line_labels=True,
            show_flow_arrows=True,
            only_alert_labels=(grid.num_buses >= 14),
        ),
        width="stretch",
    )

# Dispatch & Load-Shedding tables
tb1, tb2 = st.tabs(["Generator Redispatch Table", "Priority Load Protection Table"])
with tb1:
    rows = []
    for g in grid.generators:
        before_mw = float(opt.before_flow.generator_dispatch_mw.get(g.id, 0.0)) if g.online else 0.0
        after_mw = float(opt.after_flow.generator_dispatch_mw.get(g.id, opt.optimal_dispatch.get(g.id, 0.0))) if g.online else 0.0
        rows.append(
            {
                "Unit": f"{g.id} — {g.name}",
                "Fuel": g.fuel_type,
                "Status": "Online" if g.online else "TRIPPED",
                "Cost ($/MWh)": g.cost_per_mwh,
                "Max Cap (MW)": g.max_mw if g.online else 0.0,
                "Before (MW)": round(before_mw, 2),
                "Optimal (MW)": round(after_mw, 2),
                "Change (MW)": round(after_mw - before_mw, 2),
            }
        )
    disp_df = pd.DataFrame(rows)
    st.dataframe(disp_df, width="stretch", hide_index=True)

with tb2:
    bus_idx = grid.bus_index_map()
    srows = []
    for b in grid.buses:
        dem = float(opt.before_flow.demand_mw[bus_idx[b.id]])
        shed = float(opt.optimal_shed_by_bus.get(b.id, 0.0))
        srows.append(
            {
                "Bus": f"B{b.id} — {b.name}",
                "Zone": b.zone,
                "Critical": "★ CRITICAL" if b.is_critical else "Standard",
                "Priority Weight": b.priority,
                "Demand (MW)": round(dem, 2),
                "Served After OPF (MW)": round(dem - shed, 2),
                "Shed After OPF (MW)": round(shed, 2),
                "Protection Status": "100% Protected" if shed < 0.5 else "Partial Shed",
            }
        )
    shed_df = pd.DataFrame(srows)
    st.dataframe(shed_df, width="stretch", hide_index=True)

st.divider()
st.markdown("#### 📥 Export OPF Distribution Reports (CSV)")
de1, de2 = st.columns(2)
with de1:
    st.download_button(
        "Download OPF Generator Redispatch CSV",
        data=disp_df.to_csv(index=False).encode("utf-8"),
        file_name=f"opf_dispatch_{grid.num_buses}bus.csv",
        mime="text/csv",
        width="stretch",
    )
with de2:
    st.download_button(
        "Download Priority Load Protection CSV",
        data=shed_df.to_csv(index=False).encode("utf-8"),
        file_name=f"opf_load_protection_{grid.num_buses}bus.csv",
        mime="text/csv",
        width="stretch",
    )
