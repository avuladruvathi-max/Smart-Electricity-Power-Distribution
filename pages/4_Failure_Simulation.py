"""Page 4: Power Station & Transmission Line Failure Cascading Blackout Simulator."""

import pandas as pd
import streamlit as st

from src.optimizer import optimize_power_distribution
from src.simulator import simulate_cascading_failure
from src.ui import render_hero
from src.visualizations import create_cascade_timeline_figure, create_grid_topology_figure

grid = st.session_state["_active_grid"]
risk = st.session_state["_active_risk"]

render_hero(
    "💥 Power Station Failure & Cascading Blackout Simulation",
    "Fault Injection, Automated Relay Tripping, Island Detection & Smart OPF Auto-Mitigation Testing",
    risk,
)

st.markdown("#### Configure Initial Fault Scenario")
c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.0, 0.9])

with c1:
    online_gens = [g for g in grid.generators if g.online]
    gen_opts = {f"{g.id}: {g.name} ({g.max_mw:.0f} MW)": g.id for g in online_gens}
    default_gen_pick = [list(gen_opts.keys())[0]] if len(gen_opts) >= 1 else []
    fault_gens_lbl = st.multiselect(
        "Trip Power Station(s)",
        list(gen_opts.keys()),
        default=default_gen_pick,
    )
    fault_gens = {gen_opts[x] for x in fault_gens_lbl}

with c2:
    online_lines = [ln for ln in grid.lines if ln.online]
    line_opts = {f"{ln.id}: {ln.name}": ln.id for ln in online_lines}
    default_line_pick = [list(line_opts.keys())[0]] if len(line_opts) >= 2 else []
    fault_lines_lbl = st.multiselect(
        "Trip Transmission Line(s)",
        list(line_opts.keys()),
        default=default_line_pick,
    )
    fault_lines = {line_opts[x] for x in fault_lines_lbl}

with c3:
    trip_threshold = st.slider(
        "Relay Trip Threshold (%)",
        min_value=90,
        max_value=130,
        value=100,
        step=5,
        help="Lines loaded above this % automatically trip at the next cascade step.",
    )

with c4:
    trip_mode = st.radio("Trip Mode", ["All Overloaded", "Worst Line Only"])

# Run simulation
steps = simulate_cascading_failure(
    grid,
    initial_tripped_generators=fault_gens,
    initial_tripped_lines=fault_lines,
    overload_trip_threshold_pct=float(trip_threshold),
    trip_all_overloaded_per_step=(trip_mode == "All Overloaded"),
)

final_step = steps[-1]
init_step = steps[0]

# Summary metrics
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Final Grid State", final_step.status)
m2.metric("Cascade Rounds", f"{len(steps) - 1}")
m3.metric("Total Lines Offline", f"{len(final_step.cumulative_offline_lines)} / {grid.num_lines}")
m4.metric("Final Islands", f"{final_step.diagnostics.num_islands}")
served_pct = (
    final_step.flow_result.total_served_mw / final_step.flow_result.total_demand_mw * 100.0
    if final_step.flow_result.total_demand_mw > 1e-6
    else 100.0
)
m5.metric("Power Retained", f"{served_pct:.1f}%", f"{final_step.flow_result.total_shed_mw:.1f} MW lost", delta_color="inverse" if final_step.flow_result.total_shed_mw > 0.5 else "normal")

# Timeline chart
st.plotly_chart(create_cascade_timeline_figure(steps), width="stretch")

# Interactive Step-by-Step Replay
st.markdown("### Step-by-Step Cascade Replay")
if len(steps) > 1:
    chosen_idx = st.slider("Inspect Cascade Step", 0, len(steps) - 1, len(steps) - 1)
else:
    chosen_idx = 0

snap = steps[chosen_idx]
st.info(f"**Step {snap.step} — [{snap.status}]:** {snap.description}")

snap_grid = grid.copy_with_state(
    tripped_generators=set(snap.cumulative_offline_generators),
    tripped_lines=set(snap.cumulative_offline_lines),
)
st.plotly_chart(
    create_grid_topology_figure(
        snap_grid,
        snap.flow_result,
        title=f"Cascade Snapshot — Step {snap.step} ({snap.diagnostics.num_islands} Island(s), Risk: {snap.risk_score:.1f}/100)",
        highlight_lines=set(snap.tripped_lines_this_step),
        height=490,
    ),
    width="stretch",
)

# Log table
log_rows = [
    {
        "Step": s.step,
        "State": s.status,
        "Tripped Lines (This Step)": ", ".join(s.tripped_lines_this_step) or "—",
        "Total Offline Lines": len(s.cumulative_offline_lines),
        "Islands (n − rank)": s.diagnostics.num_islands,
        "Served (MW)": round(s.flow_result.total_served_mw, 1),
        "Lost (MW)": round(s.flow_result.total_shed_mw, 1),
        "Max Loading (%)": round(s.flow_result.max_loading_pct, 1),
        "Fiedler λ₂": round(s.diagnostics.fiedler_value, 3),
        "Risk Score": s.risk_score,
    }
    for s in steps
]
st.dataframe(pd.DataFrame(log_rows), width="stretch", hide_index=True)

st.divider()

# Smart Auto-Mitigation Comparison
st.markdown("### Can Smart Electricity Distribution (DC-OPF) Prevent This Cascade?")
if st.button("🛡️ Simulate With Smart OPF Auto-Mitigation", type="primary"):
    post_fault_grid = grid.copy_with_state(
        tripped_generators=fault_gens,
        tripped_lines=fault_lines,
    )
    opt = optimize_power_distribution(post_fault_grid, max_loading_limit_pct=float(trip_threshold))
    if opt.success:
        mitigated_served_pct = (
            opt.after_flow.total_served_mw / opt.after_flow.total_demand_mw * 100.0
            if opt.after_flow.total_demand_mw > 1e-6
            else 100.0
        )
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Without Mitigation (Power Served)", f"{served_pct:.1f}%", f"{final_step.flow_result.total_shed_mw:.1f} MW lost", delta_color="inverse")
        mc2.metric("With Smart OPF (Power Served)", f"{mitigated_served_pct:.1f}%", f"{opt.after_shed_mw:.1f} MW shed", delta_color="inverse" if opt.after_shed_mw > 0.5 else "normal")
        saved_mw = final_step.flow_result.total_shed_mw - opt.after_shed_mw
        mc3.metric("Load Saved by Smart OPF", f"{saved_mw:.1f} MW", f"Overloads: {opt.after_overloads}")

        if saved_mw > 1.0:
            st.success(f"🛡️ Smart OPF prevented **{saved_mw:.1f} MW** of cascading blackout loss and kept {opt.critical_buses_protected}/{opt.total_critical_buses} critical buses powered!")
        else:
            st.info("Post-fault grid survived without further cascading loss, or remained strictly capacity-limited.")
    else:
        st.error(opt.message)
