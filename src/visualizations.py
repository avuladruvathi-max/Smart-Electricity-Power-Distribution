"""Interactive Plotly visualization library for the Smart Grid Control Center."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.models import CascadeStep, GridNetwork, OptimizationResult, PowerFlowResult, RiskAssessment


STATUS_COLORS = {
    "Normal": "#00E676",
    "Warning": "#FFB300",
    "Critical": "#FF6D00",
    "Overloaded": "#FF1744",
    "Offline": "#4B5563",
}

BG_PAPER = "rgba(11, 17, 32, 0)"
BG_PLOT = "rgba(17, 26, 46, 0.55)"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEXT_COLOR = "#E6EDF7"
MUTED_TEXT = "#94A3B8"


def _apply_base_layout(fig: go.Figure, title: str = "", height: int = 440) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_COLOR), x=0.01, xanchor="left"),
        height=height,
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_COLOR, family="Inter, Segoe UI, sans-serif", size=12),
        margin=dict(l=40, r=24, t=48, b=36),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#00E5FF", font=dict(color=TEXT_COLOR)),
    )
    return fig


def create_grid_topology_figure(
    grid: GridNetwork,
    flow: PowerFlowResult,
    title: str = "Live Power Grid Topology & Flow Map",
    fiedler_vector: Optional[np.ndarray] = None,
    highlight_lines: Optional[Set[str]] = None,
    height: int = 520,
    show_line_labels: bool = True,
    show_flow_arrows: bool = True,
    only_alert_labels: bool = False,
) -> go.Figure:
    """Interactive schematic network map with directional flow arrows, MW/% labels, thermal colors, and bus legend."""
    fig = go.Figure()
    bus_idx = grid.bus_index_map()
    highlight_lines = highlight_lines or set()

    # Scale label/arrow offsets relative to canvas size so 6-, 10-, and 14-bus grids all stay crisp
    all_x = [b.x for b in grid.buses]
    all_y = [b.y for b in grid.buses]
    span_x = max(max(all_x) - min(all_x), 1.0)
    span_y = max(max(all_y) - min(all_y), 1.0)
    perp_offset = 0.032 * min(span_x, span_y)

    # Draw transmission lines + directional electricity flow arrows
    mid_x, mid_y, mid_text, mid_hover, mid_color = [], [], [], [], []
    lbl_x, lbl_y, lbl_text, lbl_border = [], [], [], []
    annotations = []

    for e, line in enumerate(grid.lines):
        b_from = grid.bus_by_id(line.from_bus)
        b_to = grid.bus_by_id(line.to_bus)
        status = flow.line_statuses[e]
        color = STATUS_COLORS.get(status, "#64748B")
        loading = float(flow.line_loading_pct[e])
        mw = float(flow.line_flows_mw[e])

        if status == "Offline":
            width = 1.8
            dash = "dot"
        elif status == "Overloaded":
            width = 5.0
            dash = "dash"
        elif status == "Critical":
            width = 4.2
            dash = "solid"
        elif status == "Warning":
            width = 3.2
            dash = "solid"
        else:
            width = 2.4
            dash = "solid"

        if line.id in highlight_lines:
            width += 2.2

        # Draw line segment
        fig.add_trace(
            go.Scatter(
                x=[b_from.x, b_to.x],
                y=[b_from.y, b_to.y],
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        # Directional flow arrowhead along the line (points in actual MW flow direction)
        if show_flow_arrows and line.online and abs(mw) > 0.5:
            sx, sy = (b_from.x, b_from.y) if mw >= 0 else (b_to.x, b_to.y)
            tx, ty = (b_to.x, b_to.y) if mw >= 0 else (b_from.x, b_from.y)
            # Place arrowhead ~66% along the line to avoid overlapping bus symbols or midpoint pill
            ax_head = sx + 0.66 * (tx - sx)
            ay_head = sy + 0.66 * (ty - sy)
            ax_tail = sx + 0.54 * (tx - sx)
            ay_tail = sy + 0.54 * (ty - sy)
            annotations.append(
                dict(
                    x=ax_head,
                    y=ay_head,
                    ax=ax_tail,
                    ay=ay_tail,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.35 if status == "Overloaded" else 1.05,
                    arrowwidth=max(1.8, width * 0.52),
                    arrowcolor=color,
                    opacity=0.95,
                )
            )

        # Midpoint hover anchor (always interactive)
        mx = 0.5 * (b_from.x + b_to.x)
        my = 0.5 * (b_from.y + b_to.y)
        direction = f"{b_from.name} → {b_to.name}" if mw >= 0 else f"{b_to.name} → {b_from.name}"
        mid_x.append(mx)
        mid_y.append(my)
        mid_color.append(color)
        mid_hover.append(
            f"<b>{line.id} ({line.name})</b><br>"
            f"Flow: <b>{abs(mw):.1f} MW</b> ({direction})<br>"
            f"Capacity: {line.capacity_mw:.1f} MW<br>"
            f"Loading: <b>{loading:.1f}%</b><br>"
            f"Loss: {flow.line_losses_mw[e]:.2f} MW<br>"
            f"Status: <b>{status}</b>"
        )

        # Offset label perpendicular to the line to minimize overlap on dense rings (14-Bus)
        show_this_label = show_line_labels and (
            (not only_alert_labels) or status in ("Warning", "Critical", "Overloaded", "Offline")
        )
        if show_this_label:
            dx = b_to.x - b_from.x
            dy = b_to.y - b_from.y
            seg_len = max(float(np.hypot(dx, dy)), 1e-6)
            sign = 1.0 if (e % 2 == 0) else -1.0
            nx_vec = -dy / seg_len * perp_offset * sign
            ny_vec = dx / seg_len * perp_offset * sign
            lbl_x.append(mx + nx_vec)
            lbl_y.append(my + ny_vec)
            lbl_text.append(f"{line.id}: {loading:.0f}%" if line.online else f"{line.id}: OFF")
            lbl_border.append(color)

    # Invisible midpoint hover anchors
    fig.add_trace(
        go.Scatter(
            x=mid_x,
            y=mid_y,
            mode="markers",
            marker=dict(size=14, color="rgba(0,0,0,0)"),
            hovertext=mid_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # Crisp offset text labels for lines
    if lbl_x:
        fig.add_trace(
            go.Scatter(
                x=lbl_x,
                y=lbl_y,
                mode="text",
                text=lbl_text,
                textposition="middle center",
                textfont=dict(size=9 if grid.num_buses >= 14 else 10, color="#F8FAFC"),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Draw buses (grouped visually via explicit symbols and crisp labels)
    bx, by, bsize, bsymbol, bcolor, bborder, btext, bhover = [], [], [], [], [], [], [], []
    gens_by_bus: Dict[int, List] = {b.id: [] for b in grid.buses}
    for g in grid.generators:
        gens_by_bus[g.bus_id].append(g)

    for b in grid.buses:
        idx = bus_idx[b.id]
        bx.append(b.x)
        by.append(b.y)

        gen_mw = float(flow.generation_mw[idx])
        dem_mw = float(flow.demand_mw[idx])
        served_mw = float(flow.served_demand_mw[idx])
        shed_mw = float(flow.shed_demand_mw[idx])
        ang_deg = float(flow.theta_deg[idx])
        bus_gens = gens_by_bus[b.id]
        any_gen_offline = any(not g.online for g in bus_gens) and len(bus_gens) > 0
        all_gen_offline = all(not g.online for g in bus_gens) and len(bus_gens) > 0

        if b.is_critical:
            bsymbol.append("star")
            bsize.append(29)
            default_col = "#F43F5E" if shed_mw > 0.5 else "#38BDF8"
            border_col = "#FFFFFF"
        elif b.bus_type in ("slack", "generator"):
            bsymbol.append("diamond")
            bsize.append(26)
            default_col = "#EF4444" if all_gen_offline else ("#F59E0B" if any_gen_offline else "#00E5FF")
            border_col = "#F8FAFC"
        elif b.bus_type == "interconnect":
            bsymbol.append("square")
            bsize.append(21)
            default_col = "#A78BFA"
            border_col = "#E2E8F0"
        else:
            bsymbol.append("circle")
            bsize.append(22)
            default_col = "#EF4444" if shed_mw > 0.5 else "#34D399"
            border_col = "#E2E8F0"

        if fiedler_vector is not None and len(fiedler_vector) == grid.num_buses:
            fv = float(fiedler_vector[idx])
            bcolor.append("#00E5FF" if fv >= 0 else "#FB7185")
            bborder.append("#FFFFFF")
        else:
            bcolor.append(default_col)
            bborder.append(border_col)

        if grid.num_buses >= 14:
            short_tag = f"★ B{b.id}: {b.name}" if b.is_critical else f"B{b.id}: {b.name.split()[0]}"
        else:
            short_tag = f"★ B{b.id}: {b.name}" if b.is_critical else f"B{b.id}: {b.name.split()[0]}"
        btext.append(short_tag)

        gen_str = ""
        if bus_gens:
            gen_details = ", ".join(
                f"{g.id} ({'ON: ' + str(round(flow.generator_dispatch_mw.get(g.id, 0.0), 1)) + ' MW' if g.online else 'TRIPPED'})"
                for g in bus_gens
            )
            gen_str = f"<br>Units: {gen_details}"

        bhover.append(
            f"<b>Bus {b.id} — {b.name}</b><br>"
            f"Role: {b.bus_type.title()} | Zone: {b.zone}<br>"
            f"Generation: <b>{gen_mw:.1f} MW</b><br>"
            f"Demand: {dem_mw:.1f} MW | Served: {served_mw:.1f} MW<br>"
            f"Load Shed: <b>{shed_mw:.1f} MW</b><br>"
            f"Voltage Angle θ: <b>{ang_deg:+.2f}°</b><br>"
            f"Priority Weight: {b.priority:.1f}"
            f"{gen_str}"
        )

    fig.add_trace(
        go.Scatter(
            x=bx,
            y=by,
            mode="markers+text",
            text=btext,
            textposition="top center",
            textfont=dict(size=10 if grid.num_buses >= 14 else 11, color="#F1F5F9"),
            marker=dict(
                size=bsize,
                symbol=bsymbol,
                color=bcolor,
                line=dict(color=bborder, width=2),
            ),
            hovertext=bhover,
            hoverinfo="text",
            showlegend=False,
        )
    )

    # Clear legend for BOTH line thermal states AND bus node roles
    for label, col in [
        ("Normal (<70%)", STATUS_COLORS["Normal"]),
        ("Warning (70–90%)", STATUS_COLORS["Warning"]),
        ("Critical (90–100%)", STATUS_COLORS["Critical"]),
        ("Overloaded (>100%)", STATUS_COLORS["Overloaded"]),
        ("Offline", STATUS_COLORS["Offline"]),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=col, width=4),
                name=label,
            )
        )

    for label, sym, col in [
        ("Generator / Station", "diamond", "#00E5FF"),
        ("Hospital / Airport", "star", "#38BDF8"),
        ("Relay / Substation", "square", "#A78BFA"),
        ("Load Zone", "circle", "#34D399"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=11, symbol=sym, color=col, line=dict(color="#FFFFFF", width=1.2)),
                name=label,
            )
        )

    pad_x = max(1.1, 0.10 * span_x)
    pad_y_bot = max(0.95, 0.14 * span_y)
    pad_y_top = max(1.15, 0.18 * span_y)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_COLOR), x=0.01),
        height=height,
        annotations=annotations,
        paper_bgcolor=BG_PAPER,
        plot_bgcolor="rgba(13, 21, 38, 0.72)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[min(bx) - pad_x, max(bx) + pad_x]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[min(by) - pad_y_bot, max(by) + pad_y_top]),
        margin=dict(l=14, r=14, t=46, b=46),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.02,
            xanchor="center",
            x=0.5,
            font=dict(size=10.5, color=MUTED_TEXT),
            bgcolor="rgba(11, 17, 32, 0.72)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
        ),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#00E5FF", font=dict(color=TEXT_COLOR)),
    )
    return fig


def create_risk_gauge(score: float, tier: str, height: int = 290) -> go.Figure:
    """Blackout Risk Index radial gauge (0 - 100)."""
    color_map = {
        "LOW": "#00E676",
        "MODERATE": "#FFB300",
        "HIGH": "#FF6D00",
        "CRITICAL": "#FF1744",
    }
    bar_color = color_map.get(tier, "#00E5FF")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number=dict(suffix=" / 100", font=dict(size=30, color=bar_color)),
            title=dict(text=f"Blackout Risk Index — {tier}", font=dict(size=14, color=TEXT_COLOR)),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor=MUTED_TEXT, dtick=20),
                bar=dict(color=bar_color, thickness=0.28),
                bgcolor="rgba(30, 41, 59, 0.6)",
                borderwidth=1,
                bordercolor="rgba(148,163,184,0.25)",
                steps=[
                    dict(range=[0, 28], color="rgba(0, 230, 118, 0.16)"),
                    dict(range=[28, 50], color="rgba(255, 179, 0, 0.16)"),
                    dict(range=[50, 75], color="rgba(255, 109, 0, 0.20)"),
                    dict(range=[75, 100], color="rgba(255, 23, 68, 0.22)"),
                ],
                threshold=dict(line=dict(color="#FFFFFF", width=2), thickness=0.75, value=75),
            ),
        )
    )
    fig.update_layout(
        height=height,
        paper_bgcolor=BG_PAPER,
        margin=dict(l=24, r=24, t=54, b=16),
        font=dict(color=TEXT_COLOR),
    )
    return fig


def create_risk_breakdown_chart(risk: RiskAssessment, height: int = 290) -> go.Figure:
    """Horizontal bar breakdown showing weighted contribution of each risk component."""
    labels = list(risk.weights.keys())
    raw_vals = [
        risk.loading_component,
        risk.reserve_component,
        risk.spectral_component,
        risk.contingency_component,
        risk.islanding_component,
        risk.shedding_component,
    ]
    weighted = [round(v * risk.weights[k], 1) for k, v in zip(labels, raw_vals)]

    colors = [
        "#FF1744" if v >= 70 else ("#FF6D00" if v >= 45 else ("#FFB300" if v >= 25 else "#00E676"))
        for v in raw_vals
    ]

    fig = go.Figure(
        go.Bar(
            x=raw_vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.15)", width=1)),
            text=[f"{r:.0f}/100 (wt: {w:.1f})" for r, w in zip(raw_vals, weighted)],
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>Sub-score: %{x:.1f}/100<extra></extra>",
        )
    )
    _apply_base_layout(fig, "Risk Component Breakdown (Sub-score & Weighted Contribution)", height)
    fig.update_xaxes(range=[0, 108], gridcolor=GRID_COLOR, title="Component Score (0–100)")
    fig.update_yaxes(autorange="reversed")
    return fig


def create_24h_forecast_figure(df: pd.DataFrame, active_hour: int, height: int = 380) -> go.Figure:
    """Dual-axis 24-hour demand/capacity and blackout risk curve."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=df["Hour"],
            y=df["Online Capacity (MW)"],
            name="Online Capacity (MW)",
            mode="lines",
            line=dict(color="#38BDF8", width=2, dash="dash"),
            customdata=df["Time"],
            hovertemplate="<b>%{customdata}</b><br>Online Capacity: %{y:.1f} MW<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Hour"],
            y=df["Total Demand (MW)"],
            name="Total Demand (MW)",
            mode="lines+markers",
            line=dict(color="#00E5FF", width=3),
            fill="tozeroy",
            fillcolor="rgba(0, 229, 255, 0.12)",
            customdata=df["Time"],
            hovertemplate="<b>%{customdata}</b><br>Total Demand: %{y:.1f} MW<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Hour"],
            y=df["Blackout Risk"],
            name="Blackout Risk Index",
            mode="lines+markers",
            line=dict(color="#FF5252", width=2.5),
            marker=dict(size=6),
            customdata=df["Time"],
            hovertemplate="<b>%{customdata}</b><br>Blackout Risk: %{y:.1f}/100<extra></extra>",
        ),
        secondary_y=True,
    )

    # Highlight current selected hour (numeric x avoids Plotly 7 string-mean TypeError)
    active_hr_int = int(active_hour)
    active_time = f"{active_hr_int:02d}:00"
    fig.add_vline(
        x=active_hr_int,
        line_width=2,
        line_dash="dot",
        line_color="#FACC15",
        annotation_text=f"Selected: {active_time}",
        annotation_position="top",
        annotation_font=dict(color="#FACC15"),
    )

    _apply_base_layout(fig, "24-Hour Load Profile & Blackout Risk Forecast", height)
    fig.update_yaxes(title_text="Power (MW)", gridcolor=GRID_COLOR, secondary_y=False)
    fig.update_yaxes(title_text="Risk Score (0–100)", range=[0, 105], showgrid=False, secondary_y=True)
    fig.update_xaxes(
        title_text="Hour of Day",
        gridcolor=GRID_COLOR,
        tickmode="array",
        tickvals=list(range(0, 24, 2)),
        ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)],
        range=[-0.4, 23.4],
    )
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0)
    )
    return fig


def create_line_loading_bar(grid: GridNetwork, flow: PowerFlowResult, height: int = 380) -> go.Figure:
    """Bar chart of transmission line thermal loading percentage with 100% overload threshold."""
    ids = [ln.id for ln in grid.lines]
    loadings = [float(flow.line_loading_pct[e]) for e in range(grid.num_lines)]
    colors = [STATUS_COLORS.get(s, "#64748B") for s in flow.line_statuses]
    hover = [
        f"<b>{ln.id}: {ln.name}</b><br>Flow: {abs(flow.line_flows_mw[e]):.1f} / {ln.capacity_mw:.1f} MW<br>Loading: {flow.line_loading_pct[e]:.1f}%<br>Status: {flow.line_statuses[e]}"
        for e, ln in enumerate(grid.lines)
    ]

    fig = go.Figure(
        go.Bar(
            x=ids,
            y=loadings,
            marker=dict(color=colors),
            text=[f"{v:.0f}%" for v in loadings],
            textposition="outside",
            hovertext=hover,
            hoverinfo="text",
        )
    )
    fig.add_hline(y=100, line_dash="dash", line_color="#FF1744", annotation_text="Thermal Limit (100%)", annotation_font=dict(color="#FF1744"))
    fig.add_hline(y=70, line_dash="dot", line_color="#FFB300", annotation_text="Warning (70%)", annotation_font=dict(color="#FFB300"))
    _apply_base_layout(fig, "Transmission Line Thermal Loading (%)", height)
    fig.update_yaxes(title_text="Loading (%)", range=[0, max(120, max(loadings, default=100) + 18)], gridcolor=GRID_COLOR)
    fig.update_xaxes(title_text="Line ID")
    return fig


def create_generation_mix_bar(grid: GridNetwork, flow: PowerFlowResult, height: int = 340) -> go.Figure:
    """Display online generation capacity vs. active demand per bus."""
    bus_labels = [f"B{b.id}" for b in grid.buses]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(name="Generation (MW)", x=bus_labels, y=flow.generation_mw, marker_color="#00E5FF")
    )
    fig.add_trace(
        go.Bar(name="Served Demand (MW)", x=bus_labels, y=flow.served_demand_mw, marker_color="#34D399")
    )
    fig.add_trace(
        go.Bar(name="Load Shed (MW)", x=bus_labels, y=flow.shed_demand_mw, marker_color="#FF1744")
    )
    fig.update_layout(barmode="group")
    _apply_base_layout(fig, "Bus Power Balance: Generation vs. Served Load vs. Shed", height)
    fig.update_yaxes(title_text="Power (MW)", gridcolor=GRID_COLOR)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0))
    return fig


def create_monte_carlo_histogram(mc_df: pd.DataFrame, summary: Dict[str, float], height: int = 350) -> go.Figure:
    """Distribution histogram of peak transmission line loading under Monte Carlo stress test."""
    fig = go.Figure(
        go.Histogram(
            x=mc_df["Max Loading (%)"],
            nbinsx=28,
            marker=dict(color="#00E5FF", opacity=0.78, line=dict(color="#0B1120", width=1)),
            name="Trials",
        )
    )
    fig.add_vline(x=100, line_dash="dash", line_color="#FF1744", annotation_text="Overload (100%)", annotation_font=dict(color="#FF1744"))
    fig.add_vline(x=summary["p95_max_loading_pct"], line_dash="dot", line_color="#FACC15", annotation_text=f"P95: {summary['p95_max_loading_pct']:.1f}%", annotation_font=dict(color="#FACC15"))
    _apply_base_layout(fig, "Monte Carlo Distribution of Peak Line Loading", height)
    fig.update_xaxes(title_text="Peak Line Loading (%)", gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Trial Count", gridcolor=GRID_COLOR)
    return fig


def create_opf_comparison_charts(
    grid: GridNetwork,
    opt: OptimizationResult,
    height: int = 360,
) -> Tuple[go.Figure, go.Figure]:
    """Side-by-side comparison figures for Smart Distribution (DC-OPF)."""
    # 1. Generator redispatch
    g_ids = [f"{g.id}\n({g.fuel_type})" for g in grid.generators]
    before_g = []
    after_g = []
    max_g = []
    for g in grid.generators:
        before_g.append(g.base_dispatch_mw if g.online else 0.0)
        after_g.append(opt.optimal_dispatch.get(g.id, 0.0))
        max_g.append(g.max_mw if g.online else 0.0)

    fig_gen = go.Figure()
    fig_gen.add_trace(go.Bar(name="Max Online Cap", x=g_ids, y=max_g, marker_color="rgba(148,163,184,0.28)"))
    fig_gen.add_trace(go.Bar(name="Before OPF", x=g_ids, y=before_g, marker_color="#F59E0B"))
    fig_gen.add_trace(go.Bar(name="After Smart OPF", x=g_ids, y=after_g, marker_color="#00E676"))
    fig_gen.update_layout(barmode="group")
    _apply_base_layout(fig_gen, "Generator Dispatch: Before vs. Smart OPF (MW)", height)
    fig_gen.update_yaxes(title_text="Output (MW)", gridcolor=GRID_COLOR)
    fig_gen.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0))

    # 2. Line loading before vs after
    l_ids = [ln.id for ln in grid.lines]
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Bar(name="Before OPF (%)", x=l_ids, y=opt.before_flow.line_loading_pct, marker_color="#FF5252")
    )
    fig_line.add_trace(
        go.Bar(name="After Smart OPF (%)", x=l_ids, y=opt.after_flow.line_loading_pct, marker_color="#00E5FF")
    )
    fig_line.add_hline(y=100, line_dash="dash", line_color="#FFFFFF", annotation_text="100% Limit")
    fig_line.update_layout(barmode="group")
    _apply_base_layout(fig_line, "Transmission Line Loading: Before vs. After OPF (%)", height)
    fig_line.update_yaxes(title_text="Loading (%)", gridcolor=GRID_COLOR)
    fig_line.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0))

    return fig_gen, fig_line


def create_cascade_timeline_figure(steps: List[CascadeStep], height: int = 340) -> go.Figure:
    """Plot served MW, shed MW, and blackout risk across cascading failure iterations."""
    x = [f"Step {s.step}" for s in steps]
    served = [s.flow_result.total_served_mw for s in steps]
    shed = [s.flow_result.total_shed_mw for s in steps]
    risk = [s.risk_score for s in steps]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(name="Served Load (MW)", x=x, y=served, marker_color="#00E676"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(name="Lost / Shed Load (MW)", x=x, y=shed, marker_color="#FF1744"),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            name="Risk Score",
            x=x,
            y=risk,
            mode="lines+markers",
            line=dict(color="#FACC15", width=3),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )
    fig.update_layout(barmode="stack")
    _apply_base_layout(fig, "Cascading Failure Progression: Power Served vs. Risk", height)
    fig.update_yaxes(title_text="Power (MW)", gridcolor=GRID_COLOR, secondary_y=False)
    fig.update_yaxes(title_text="Risk Score (0–100)", range=[0, 105], showgrid=False, secondary_y=True)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0))
    return fig


def create_matrix_heatmap(
    matrix: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    colorscale: str = "RdBu_r",
    fmt: str = ".2f",
    height: int = 430,
    show_text: bool = True,
) -> go.Figure:
    """Interactive heatmap for visualizing Linear Algebra matrices (A, B, PTDF, LODF, LU, etc.)."""
    z = np.asarray(matrix, dtype=float)
    max_abs = float(np.max(np.abs(z))) if z.size > 0 else 1.0
    zmid = 0.0 if colorscale in ("RdBu", "RdBu_r", "Picnic", "Balance") else None
    text = (
        [[f"{val:{fmt}}" for val in row] for row in z]
        if show_text and z.shape[0] <= 18 and z.shape[1] <= 18
        else None
    )

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=col_labels,
            y=row_labels,
            colorscale=colorscale,
            zmid=zmid,
            zmin=-max_abs if zmid == 0.0 else None,
            zmax=max_abs if zmid == 0.0 else None,
            text=text,
            texttemplate="%{text}" if text is not None else None,
            textfont=dict(size=9),
            hovertemplate="Row: %{y}<br>Col: %{x}<br>Value: %{z:.4f}<extra></extra>",
        )
    )
    _apply_base_layout(fig, title, height)
    fig.update_yaxes(autorange="reversed")
    return fig


def create_spectrum_figure(
    values: np.ndarray,
    title: str,
    y_label: str,
    x_prefix: str = "λ",
    color: str = "#00E5FF",
    height: int = 330,
) -> go.Figure:
    """Plot Eigenvalue or SVD Singular Value spectrum."""
    labels = [f"{x_prefix}<sub>{i+1}</sub>" for i in range(len(values))]
    bar_colors = [
        "#FF1744" if abs(v) < 1e-8 else (color if i > 1 else "#38BDF8")
        for i, v in enumerate(values)
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color=bar_colors),
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
        )
    )
    _apply_base_layout(fig, title, height)
    fig.update_yaxes(title_text=y_label, gridcolor=GRID_COLOR)
    return fig
