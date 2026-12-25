"""Page 2: Overload Detection, N-1 Contingency Screening & Blackout Risk Prediction."""

import pandas as pd
import streamlit as st

from src.analytics import (
    build_line_status_table,
    compute_lodf_matrix,
)
from src.ui import cached_monte_carlo, render_hero
from src.visualizations import (
    create_matrix_heatmap,
    create_monte_carlo_histogram,
    create_risk_breakdown_chart,
    create_risk_gauge,
)

grid = st.session_state["_active_grid"]
flow = st.session_state["_active_flow"]
diag = st.session_state["_active_diag"]
risk = st.session_state["_active_risk"]
contingencies = st.session_state["_active_contingencies"]

render_hero(
    "⚠️ Overload Detection & Blackout Risk Prediction",
    "Composite Spectral + Thermal + Reserve + N-1 Contingency Risk Engine with Monte Carlo Stress Testing",
    risk,
)

# Risk Gauge + Breakdown
c1, c2 = st.columns([1.05, 1.65])
with c1:
    st.plotly_chart(create_risk_gauge(risk.overall_score, risk.risk_tier), width="stretch")
with c2:
    st.plotly_chart(create_risk_breakdown_chart(risk), width="stretch")

# Actionable engineering recommendations
st.markdown("#### Recommended Preventive Actions")
for rec in risk.recommendations:
    if risk.risk_tier in ("CRITICAL", "HIGH"):
        st.warning(f"• {rec}")
    else:
        st.info(f"• {rec}")

st.divider()

# Overload Detection Section
st.markdown("### 1. Live Thermal Overload Detection")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Overloaded (>100%)", len(flow.overloaded_line_ids))
m2.metric("Critical (90–100%)", len(flow.critical_line_ids))
m3.metric("Warning (70–90%)", len(flow.warning_line_ids))
normal_count = sum(1 for s in flow.line_statuses if s == "Normal")
m4.metric("Normal (<70%)", normal_count)

df_lines = build_line_status_table(grid, flow)
filter_choice = st.radio(
    "Filter Lines",
    ["All Lines", "At Risk (Warning / Critical / Overloaded)", "Overloaded Only"],
    horizontal=True,
)
if filter_choice == "At Risk (Warning / Critical / Overloaded)":
    df_show = df_lines[df_lines["Status"].isin(["Warning", "Critical", "Overloaded"])]
elif filter_choice == "Overloaded Only":
    df_show = df_lines[df_lines["Status"] == "Overloaded"]
else:
    df_show = df_lines

if df_show.empty:
    st.success("✅ No lines match this alert filter — all selected corridors are healthy.")
else:
    st.dataframe(df_show, width="stretch", hide_index=True)

st.divider()

# N-1 Contingency Analysis via Sherman-Morrison Rank-1 Update
st.markdown("### 2. N-1 Contingency Screening (Sherman-Morrison / LODF)")
st.markdown(
    r"""
    <div class="math-card">
    Removing transmission line <i>e = (u → v)</i> performs a rank-1 update on Laplacian <b>B</b>.
    Using the <b>PTDF matrix H</b>, the Line Outage Distribution Factor matrix is computed directly as:
    &nbsp; <code>LODF[k, e] = (H[k, u] − H[k, v]) / (1 − (H[e, u] − H[e, v]))</code>, &nbsp;
    predicting post-outage flow: <code>f' = f + LODF[:, e] · f[e]</code>.
    </div>
    """,
    unsafe_allow_html=True,
)

cont_rows = [
    {
        "Outaged Line": f"{c.tripped_line_id} ({c.tripped_line_name})",
        "Splits Grid (Island)?": "YES ⚠️" if c.causes_island else "No",
        "Max Post-Outage Loading (%)": c.max_loading_after_pct,
        "Worst Affected Line": c.worst_affected_line,
        "New Overloads": c.num_new_overloads,
        "Max |LODF|": c.lodf_max,
        "Risk Level": c.risk_level,
    }
    for c in contingencies
]
col_ct1, col_ct2 = st.columns([1.3, 1.1])
cont_df = pd.DataFrame(cont_rows)
with col_ct1:
    st.dataframe(cont_df, width="stretch", hide_index=True, height=400)
    st.download_button(
        "📥 Download N-1 Contingency Report (CSV)",
        data=cont_df.to_csv(index=False).encode("utf-8"),
        file_name=f"n_minus_1_contingency_{grid.num_buses}bus.csv",
        mime="text/csv",
        width="stretch",
    )
with col_ct2:
    lodf_mat = compute_lodf_matrix(grid, diag)
    l_ids = [ln.id for ln in grid.lines]
    st.plotly_chart(
        create_matrix_heatmap(
            lodf_mat,
            row_labels=l_ids,
            col_labels=l_ids,
            title="LODF Sensitivity Matrix (Columns = Outaged Line)",
            colorscale="RdBu_r",
            fmt=".2f",
            height=400,
            show_text=len(l_ids) <= 10,
        ),
        width="stretch",
    )
    lodf_df = pd.DataFrame(lodf_mat, index=l_ids, columns=l_ids)
    st.download_button(
        "📥 Download LODF Matrix (CSV)",
        data=lodf_df.to_csv().encode("utf-8"),
        file_name=f"lodf_matrix_{grid.num_buses}bus.csv",
        mime="text/csv",
        width="stretch",
    )

st.divider()

# Monte Carlo Stochastic Risk Simulation
st.markdown("### 3. Monte Carlo Blackout Probability Stress Test")
mc_c1, mc_c2, mc_c3, mc_c4 = st.columns(4)
with mc_c1:
    n_trials = st.slider("Simulation Trials", 100, 1000, 350, step=50)
with mc_c2:
    load_vol = st.slider("Load Volatility σ (%)", 2.0, 30.0, 12.0, step=1.0)
with mc_c3:
    outage_prob = st.slider("Random Line Fault Prob. (%)", 0.0, 15.0, 4.0, step=0.5) / 100.0
with mc_c4:
    seed = st.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1)

dispatch_items = tuple(sorted((st.session_state.get("dispatch_override") or {}).items()))
shed_items = tuple(sorted((st.session_state.get("shed_override") or {}).items()))
mc_df, mc_summary = cached_monte_carlo(
    preset_name=st.session_state["grid_preset"],
    hour_of_day=int(st.session_state["hour_of_day"]),
    demand_multiplier=float(st.session_state["demand_multiplier"]),
    tripped_generators=tuple(sorted(st.session_state["tripped_generators"])),
    tripped_lines=tuple(sorted(st.session_state["tripped_lines"])),
    dispatch_items=dispatch_items,
    shed_items=shed_items,
    num_trials=n_trials,
    load_volatility_pct=load_vol,
    line_outage_prob=outage_prob,
    seed=int(seed),
)

s1, s2, s3, s4, s5, s6 = st.columns(6)
s1.metric("Blackout Prob.", f"{mc_summary['blackout_probability_pct']:.1f}%")
s2.metric("Overload Prob.", f"{mc_summary['overload_probability_pct']:.1f}%")
s3.metric("Islanding Prob.", f"{mc_summary['islanding_probability_pct']:.1f}%")
s4.metric("Mean Peak Loading", f"{mc_summary['mean_max_loading_pct']:.1f}%")
s5.metric("95th Pct Loading", f"{mc_summary['p95_max_loading_pct']:.1f}%")
s6.metric("Worst Case Loading", f"{mc_summary['worst_loading_pct']:.1f}%")

st.plotly_chart(create_monte_carlo_histogram(mc_df, mc_summary), width="stretch")

st.download_button(
    "📥 Download Monte Carlo Trials (CSV)",
    data=mc_df.to_csv(index=False).encode("utf-8"),
    file_name=f"monte_carlo_{grid.num_buses}bus_{n_trials}trials.csv",
    mime="text/csv",
)

with st.expander("📘 Risk Index Formula & Real-World Utility Applications"):
    st.markdown(
        r"""
        $$\text{Risk} = 0.30 R_{\text{load}} + 0.20 R_{\text{reserve}} + 0.12 R_{\text{spectral}} + 0.18 R_{N-1} + 0.10 R_{\text{island}} + 0.10 R_{\text{shed}}$$
        - **Line Loading ($R_{\text{load}}$):** Tracks thermal stress on conductors; overloaded lines sag and trip relays.
        - **Reserve Margin ($R_{\text{reserve}}$):** Measures spinning backup capacity during sudden heatwaves or plant trips.
        - **Spectral Stability ($R_{\text{spectral}}$):** Uses Fiedler eigenvalue $\lambda_2$ and condition number $\kappa(B_{\text{red}})$ to detect fragile network bottlenecks.
        - **N-1 Fragility ($R_{N-1}$):** Standard utility reliability criterion — can the grid survive *any* single line failure?
        - **Real-world use:** Regional dispatch centers (e.g., ERCOT, PJM, POSOCO/Grid-India) run these exact security screenings every 5–15 minutes to prevent wide-area blackouts.
        """
    )
