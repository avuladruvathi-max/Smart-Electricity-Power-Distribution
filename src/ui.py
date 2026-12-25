"""Shared Streamlit UI styling, state management, and global sidebar control panel."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import pandas as pd
import streamlit as st

from src.analytics import (
    compute_24h_forecast,
    compute_n_minus_1_contingency,
    predict_blackout_risk,
    run_monte_carlo_risk_simulation,
)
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
    .pipeline-wrap {
        display: flex;
        align-items: stretch;
        justify-content: space-between;
        gap: 8px;
        margin: 6px 0 16px 0;
        flex-wrap: wrap;
    }
    .pipeline-step {
        flex: 1 1 150px;
        background: linear-gradient(155deg, rgba(17, 26, 46, 0.95), rgba(15, 23, 42, 0.9));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-top: 3px solid #00E5FF;
        border-radius: 10px;
        padding: 10px 12px;
        text-align: center;
    }
    .pipeline-step .p-num {
        font-size: 0.72rem;
        font-weight: 700;
        color: #38BDF8;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .pipeline-step .p-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 2px 0;
    }
    .pipeline-step .p-sub {
        font-size: 0.78rem;
        color: #94A3B8;
    }
    .pipeline-arrow {
        display: flex;
        align-items: center;
        color: #00E5FF;
        font-size: 1.25rem;
        font-weight: 700;
    }
    .sim-badge {
        display: inline-block;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7DD3FC;
        border-radius: 6px;
        padding: 3px 9px;
        font-size: 0.74rem;
        font-weight: 600;
        margin-top: 6px;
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
        "_opf_context_key": None,
        "_widget_nonce": 0,
        "solver_choice": "auto",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_scenario(
    preset: str,
    hour: int,
    mult: float,
    gens: list,
    lines: list,
) -> None:
    """Callback that atomically loads a demo scenario before sidebar widgets render."""
    st.session_state["grid_preset"] = preset
    st.session_state["hour_of_day"] = int(hour)
    st.session_state["demand_multiplier"] = float(mult)
    st.session_state["tripped_generators"] = list(gens)
    st.session_state["tripped_lines"] = list(lines)
    st.session_state["dispatch_override"] = None
    st.session_state["shed_override"] = None
    st.session_state["_opf_context_key"] = None
    st.session_state["_widget_nonce"] = int(st.session_state.get("_widget_nonce", 0)) + 1


def reset_grid_state() -> None:
    apply_scenario("10-Bus Regional Grid", 14, 1.0, [], [])


def render_global_sidebar() -> GridNetwork:
    """Render shared live SCADA controls in sidebar and return the configured active GridNetwork."""
    presets = get_grid_presets()

    with st.sidebar:
        st.markdown("### ⚡ Grid Control Panel")
        nonce = int(st.session_state.get("_widget_nonce", 0))

        selected_preset = st.selectbox(
            "Network Topology",
            list(presets.keys()),
            index=list(presets.keys()).index(st.session_state["grid_preset"]),
            key=f"sb_preset_{nonce}",
        )
        if selected_preset != st.session_state["grid_preset"]:
            st.session_state["grid_preset"] = selected_preset
            st.session_state["tripped_generators"] = []
            st.session_state["tripped_lines"] = []
            st.session_state["dispatch_override"] = None
            st.session_state["shed_override"] = None
            st.session_state["_opf_context_key"] = None
            st.session_state["_widget_nonce"] = nonce + 1
            st.rerun()

        base_grid = presets[selected_preset]

        st.session_state["hour_of_day"] = int(
            st.slider(
                "Hour of Day (24h Load Profile)",
                min_value=0,
                max_value=23,
                value=int(st.session_state["hour_of_day"]),
                format="%02d:00",
                key=f"sb_hour_{nonce}",
            )
        )
        st.session_state["demand_multiplier"] = float(
            st.slider(
                "Global Demand Surge Multiplier",
                min_value=0.50,
                max_value=1.80,
                value=float(st.session_state["demand_multiplier"]),
                step=0.05,
                help="Scale all bus loads uniformly to test peak/heatwave stress.",
                key=f"sb_mult_{nonce}",
            )
        )

        gen_options = [f"{g.id}: {g.name}" for g in base_grid.generators]
        gen_map = {f"{g.id}: {g.name}": g.id for g in base_grid.generators}
        default_gens = [lbl for lbl, gid in gen_map.items() if gid in st.session_state["tripped_generators"]]
        picked_gens = st.multiselect(
            "Trip Power Stations (Offline)",
            gen_options,
            default=default_gens,
            key=f"sb_gens_{nonce}",
        )
        st.session_state["tripped_generators"] = [gen_map[lbl] for lbl in picked_gens]

        line_options = [f"{ln.id}: {ln.name}" for ln in base_grid.lines]
        line_map = {f"{ln.id}: {ln.name}": ln.id for ln in base_grid.lines}
        default_lines = [lbl for lbl, lid in line_map.items() if lid in st.session_state["tripped_lines"]]
        picked_lines = st.multiselect(
            "Trip Transmission Lines (Offline)",
            line_options,
            default=default_lines,
            key=f"sb_lines_{nonce}",
        )
        st.session_state["tripped_lines"] = [line_map[lbl] for lbl in picked_lines]

        if st.session_state.get("dispatch_override") is not None:
            st.success("✅ Smart OPF Dispatch Active")
            if st.button("Clear OPF Override", width="stretch"):
                st.session_state["dispatch_override"] = None
                st.session_state["shed_override"] = None
                st.session_state["_opf_context_key"] = None
                st.rerun()

        st.divider()
        st.markdown("#### 🎓 Presentation Demo Scenarios")
        st.caption("One-click scenarios for classroom demos:")
        sc1, sc2 = st.columns(2)
        with sc1:
            st.button(
                "🟢 Normal 09:00",
                width="stretch",
                on_click=apply_scenario,
                args=("10-Bus Regional Grid", 9, 0.85, [], []),
            )
        with sc2:
            st.button(
                "🔥 Peak 19:00",
                width="stretch",
                on_click=apply_scenario,
                args=("10-Bus Regional Grid", 19, 1.25, [], []),
            )
        sc3, sc4 = st.columns(2)
        with sc3:
            st.button(
                "🏥 Hospital Cut",
                width="stretch",
                help="Disconnects Bus 5 Hospital to prove Rank(B) drops and Null Space dim = 2.",
                on_click=apply_scenario,
                args=("10-Bus Regional Grid", 14, 1.0, [], ["L08", "L09", "L12", "L13"]),
            )
        with sc4:
            st.button(
                "💥 Plant Failure",
                width="stretch",
                help="Trips G1 Thermal Station + L04 Corridor during evening ramp.",
                on_click=apply_scenario,
                args=("10-Bus Regional Grid", 18, 1.15, ["G1"], ["L04"]),
            )

        col_a, col_b = st.columns(2)
        with col_a:
            st.button(
                "⚡ Reset Grid",
                width="stretch",
                on_click=apply_scenario,
                args=("10-Bus Regional Grid", 14, 1.0, [], []),
            )
        with col_b:
            st.button(
                "🏙️ 14-Bus Ring",
                width="stretch",
                on_click=apply_scenario,
                args=("14-Bus Metro Ring", 14, 1.0, [], []),
            )

        st.caption(
            f"**{base_grid.num_buses} Buses** • **{base_grid.num_lines} Lines** • "
            f"**{len(base_grid.generators)} Generators**  \n"
            "ℹ️ *Simulated engineering dataset*"
        )

    # Automatically clear stale OPF dispatch/shed overrides if grid conditions changed
    current_ctx_key = (
        selected_preset,
        int(st.session_state["hour_of_day"]),
        round(float(st.session_state["demand_multiplier"]), 3),
        tuple(sorted(st.session_state["tripped_generators"])),
        tuple(sorted(st.session_state["tripped_lines"])),
    )
    if (
        st.session_state.get("dispatch_override") is not None
        and st.session_state.get("_opf_context_key") is not None
        and st.session_state["_opf_context_key"] != current_ctx_key
    ):
        st.session_state["dispatch_override"] = None
        st.session_state["shed_override"] = None
        st.session_state["_opf_context_key"] = None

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


def get_current_opf_context_key() -> tuple:
    """Hashable snapshot key identifying the grid conditions for an applied OPF override."""
    return (
        st.session_state["grid_preset"],
        int(st.session_state["hour_of_day"]),
        round(float(st.session_state["demand_multiplier"]), 3),
        tuple(sorted(st.session_state["tripped_generators"])),
        tuple(sorted(st.session_state["tripped_lines"])),
    )


def evaluate_live_grid(
    grid: GridNetwork,
) -> Tuple[PowerFlowResult, LinearAlgebraDiagnostics, RiskAssessment, list]:
    """Compute live power flow, Linear Algebra diagnostics, N-1 contingencies, and risk score."""
    flow = solve_dc_power_flow(
        grid,
        preferred_solver=st.session_state.get("solver_choice", "auto"),
        bus_shed_override=st.session_state.get("shed_override"),
    )
    diag = compute_linear_algebra_diagnostics(grid, flow)
    contingencies = compute_n_minus_1_contingency(grid, flow, diag)
    risk = predict_blackout_risk(grid, flow, diag, contingencies)
    return flow, diag, risk, contingencies


@st.cache_data(show_spinner=False, max_entries=32)
def cached_24h_forecast(
    preset_name: str,
    tripped_generators: Tuple[str, ...],
    tripped_lines: Tuple[str, ...],
    dispatch_items: Tuple[Tuple[str, float], ...],
    extra_multiplier: float,
) -> pd.DataFrame:
    """Cached 24-hour demand/risk forecast keyed by immutable grid state."""
    base = get_grid_presets()[preset_name]
    dispatch_override: Optional[Dict[str, float]] = dict(dispatch_items) if dispatch_items else None
    grid_for_24h = base.copy_with_state(
        tripped_generators=set(tripped_generators),
        tripped_lines=set(tripped_lines),
        generator_dispatch_override=dispatch_override,
    )
    return compute_24h_forecast(grid_for_24h, extra_multiplier=extra_multiplier)


@st.cache_data(show_spinner=False, max_entries=24)
def cached_monte_carlo(
    preset_name: str,
    hour_of_day: int,
    demand_multiplier: float,
    tripped_generators: Tuple[str, ...],
    tripped_lines: Tuple[str, ...],
    dispatch_items: Tuple[Tuple[str, float], ...],
    shed_items: Tuple[Tuple[int, float], ...],
    num_trials: int,
    load_volatility_pct: float,
    line_outage_prob: float,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Cached Monte Carlo stress test keyed by immutable simulation inputs."""
    base = get_grid_presets()[preset_name]
    hourly_demands = build_hourly_bus_demands(base, hour=hour_of_day, extra_multiplier=demand_multiplier)
    if shed_items:
        for bid, sh in shed_items:
            hourly_demands[bid] = max(0.0, hourly_demands[bid] - sh)
    dispatch_override: Optional[Dict[str, float]] = dict(dispatch_items) if dispatch_items else None
    active = base.copy_with_state(
        tripped_generators=set(tripped_generators),
        tripped_lines=set(tripped_lines),
        generator_dispatch_override=dispatch_override,
        bus_demand_override=hourly_demands,
    )
    return run_monte_carlo_risk_simulation(
        active,
        num_trials=num_trials,
        load_volatility_pct=load_volatility_pct,
        line_outage_prob=line_outage_prob,
        seed=seed,
    )


def render_hero(title: str, subtitle: str, risk: RiskAssessment) -> None:
    st.markdown(
        f"""
        <div class="grid-hero">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <h1>{title}</h1>
                    <p>{subtitle}</p>
                    <span class="sim-badge">SIMULATED GRID DATA • ACADEMIC LINEAR ALGEBRA MODEL</span>
                </div>
                <span class="status-pill pill-{risk.risk_tier}">
                    RISK: {risk.overall_score:.1f}/100 • {risk.risk_tier}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_architecture_pipeline() -> None:
    """Visual 5-stage system working pipeline for landing page & faculty presentations."""
    st.markdown(
        """
        <div class="pipeline-wrap">
            <div class="pipeline-step">
                <div class="p-num">Stage 1</div>
                <div class="p-title">Grid Topology</div>
                <div class="p-sub">Buses, stations, lines &amp; 24h loads</div>
            </div>
            <div class="pipeline-arrow">➜</div>
            <div class="pipeline-step">
                <div class="p-num">Stage 2</div>
                <div class="p-title">Matrix Model</div>
                <div class="p-sub">Incidence A &amp; Laplacian B = A·D·Aᵀ</div>
            </div>
            <div class="pipeline-arrow">➜</div>
            <div class="pipeline-step">
                <div class="p-num">Stage 3</div>
                <div class="p-title">DC Power Flow</div>
                <div class="p-sub">Solve Bθ = p (Cholesky / LU / SVD)</div>
            </div>
            <div class="pipeline-arrow">➜</div>
            <div class="pipeline-step">
                <div class="p-num">Stage 4</div>
                <div class="p-title">Risk &amp; N-1</div>
                <div class="p-sub">LODF updates, Fiedler λ₂ &amp; Monte Carlo</div>
            </div>
            <div class="pipeline-arrow">➜</div>
            <div class="pipeline-step">
                <div class="p-num">Stage 5</div>
                <div class="p-title">Smart Prevention</div>
                <div class="p-sub">HiGHS DC-OPF protects hospitals</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
