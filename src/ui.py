"""Shared Streamlit UI styling, state management, and global sidebar control panel."""

from __future__ import annotations

from typing import Tuple

import streamlit as st

from src.analytics import compute_n_minus_1_contingency, predict_blackout_risk
from src.grid_data import build_hourly_bus_demands, get_grid_presets
from src.linear_algebra import compute_linear_algebra_diagnostics, solve_dc_power_flow
from src.models import GridNetwork, LinearAlgebraDiagnostics, PowerFlowResult, RiskAssessment


CONTROL_ROOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
        max-width: 1440px;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(17, 26, 46, 0.95), rgba(13, 21, 38, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.82rem !important;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    div[data-testid="stMetricValue"] {
        color: #F1F5F9 !important;
        font-weight: 700 !important;
    }
    .grid-hero {
        background: linear-gradient(135deg, rgba(0, 229, 255, 0.12), rgba(56, 189, 248, 0.03) 60%, rgba(17, 26, 46, 0.95));
        border: 1px solid rgba(0, 229, 255, 0.25);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 18px;
    }
    .grid-hero h1 {
        margin: 0 0 4px 0;
        font-size: 1.75rem;
        color: #F8FAFC;
        letter-spacing: -0.01em;
    }
    .grid-hero p {
        margin: 0;
        color: #94A3B8;
        font-size: 0.94rem;
    }
    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.78rem;
        letter-spacing: 0.06em;
    }
    .pill-LOW { background: rgba(0, 230, 118, 0.18); color: #00E676; border: 1px solid #00E676; }
    .pill-MODERATE { background: rgba(255, 179, 0, 0.18); color: #FFB300; border: 1px solid #FFB300; }
    .pill-HIGH { background: rgba(255, 109, 0, 0.18); color: #FF6D00; border: 1px solid #FF6D00; }
    .pill-CRITICAL { background: rgba(255, 23, 68, 0.22); color: #FF5252; border: 1px solid #FF1744; }
    .math-card {
        background: rgba(17, 26, 46, 0.85);
        border-left: 3px solid #00E5FF;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0 14px 0;
    }
</style>
"""


def inject_css() -> None:
    st.markdown(CONTROL_ROOM_CSS, unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize shared live grid control variables in Streamlit session state."""
    defaults = {
        "grid_preset": "10-Bus Regional Grid",
        "hour_of_day": 14,
        "demand_multiplier": 1.0,
        "tripped_generators": [],
        "tripped_lines": [],
        "dispatch_override": None,
        "shed_override": None,
        "solver_choice": "auto",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_grid_state() -> None:
    st.session_state["hour_of_day"] = 14
    st.session_state["demand_multiplier"] = 1.0
    st.session_state["tripped_generators"] = []
    st.session_state["tripped_lines"] = []
    st.session_state["dispatch_override"] = None
    st.session_state["shed_override"] = None


def render_global_sidebar() -> GridNetwork:
    """Render shared live SCADA controls in sidebar and return the configured active GridNetwork."""
    presets = get_grid_presets()

    with st.sidebar:
        st.markdown("### ⚡ Grid Control Panel")

        selected_preset = st.selectbox(
            "Network Topology",
            list(presets.keys()),
            index=list(presets.keys()).index(st.session_state["grid_preset"]),
        )
        if selected_preset != st.session_state["grid_preset"]:
            st.session_state["grid_preset"] = selected_preset
            st.session_state["tripped_generators"] = []
            st.session_state["tripped_lines"] = []
            st.session_state["dispatch_override"] = None
            st.session_state["shed_override"] = None

        base_grid = presets[selected_preset]

        st.slider("Hour of Day (24h Load Profile)", 0, 23, key="hour_of_day", format="%02d:00")
        st.slider(
            "Global Demand Surge Multiplier",
            min_value=0.50,
            max_value=1.80,
            step=0.05,
            key="demand_multiplier",
            help="Scale all bus loads uniformly to test peak/heatwave stress.",
        )

        gen_options = [f"{g.id}: {g.name}" for g in base_grid.generators]
        gen_map = {f"{g.id}: {g.name}": g.id for g in base_grid.generators}
        default_gens = [lbl for lbl, gid in gen_map.items() if gid in st.session_state["tripped_generators"]]
        picked_gens = st.multiselect("Trip Power Stations (Offline)", gen_options, default=default_gens)
        st.session_state["tripped_generators"] = [gen_map[lbl] for lbl in picked_gens]

        line_options = [f"{ln.id}: {ln.name}" for ln in base_grid.lines]
        line_map = {f"{ln.id}: {ln.name}": ln.id for ln in base_grid.lines}
        default_lines = [lbl for lbl, lid in line_map.items() if lid in st.session_state["tripped_lines"]]
        picked_lines = st.multiselect("Trip Transmission Lines (Offline)", line_options, default=default_lines)
        st.session_state["tripped_lines"] = [line_map[lbl] for lbl in picked_lines]

        if st.session_state.get("dispatch_override") is not None:
            st.success("✅ Smart OPF Dispatch Active")
            if st.button("Clear OPF Override", width="stretch"):
                st.session_state["dispatch_override"] = None
                st.session_state["shed_override"] = None
                st.rerun()

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("⚡ Reset Grid", width="stretch"):
                reset_grid_state()
                st.rerun()
        with col_b:
            if st.button("🔥 Peak Stress", width="stretch"):
                st.session_state["hour_of_day"] = 19
                st.session_state["demand_multiplier"] = 1.25
                st.session_state["dispatch_override"] = None
                st.rerun()

        st.caption(
            f"**{base_grid.num_buses} Buses** • **{base_grid.num_lines} Lines** • "
            f"**{len(base_grid.generators)} Generators**"
        )

    # Store unscaled base topology (with outages applied) so 24h forecast doesn't double-scale
    st.session_state["_base_grid_with_outages"] = base_grid.copy_with_state(
        tripped_generators=set(st.session_state["tripped_generators"]),
        tripped_lines=set(st.session_state["tripped_lines"]),
        generator_dispatch_override=st.session_state.get("dispatch_override"),
    )

    # Apply hourly demand profile + multiplier
    hourly_demands = build_hourly_bus_demands(
        base_grid,
        hour=int(st.session_state["hour_of_day"]),
        extra_multiplier=float(st.session_state["demand_multiplier"]),
    )

    active_grid = base_grid.copy_with_state(
        tripped_generators=set(st.session_state["tripped_generators"]),
        tripped_lines=set(st.session_state["tripped_lines"]),
        generator_dispatch_override=st.session_state.get("dispatch_override"),
        bus_demand_override=hourly_demands,
    )
    return active_grid


def evaluate_live_grid(
    grid: GridNetwork,
) -> Tuple[PowerFlowResult, LinearAlgebraDiagnostics, RiskAssessment, list]:
    """Compute live power flow, Linear Algebra diagnostics, N-1 contingencies, and risk score."""
    flow = solve_dc_power_flow(
        grid,
        preferred_solver=st.session_state.get("solver_choice", "auto"),
    )
    diag = compute_linear_algebra_diagnostics(grid, flow)
    contingencies = compute_n_minus_1_contingency(grid, flow, diag)
    risk = predict_blackout_risk(grid, flow, diag, contingencies)
    return flow, diag, risk, contingencies


def render_hero(title: str, subtitle: str, risk: RiskAssessment) -> None:
    st.markdown(
        f"""
        <div class="grid-hero">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <h1>{title}</h1>
                    <p>{subtitle}</p>
                </div>
                <span class="status-pill pill-{risk.risk_tier}">
                    RISK: {risk.overall_score:.1f}/100 • {risk.risk_tier}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
