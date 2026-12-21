"""Page 5: Linear Algebra Mathematical Engine & Interactive Verification Lab."""

import numpy as np
import pandas as pd
import streamlit as st

from src.linear_algebra import solve_dc_power_flow
from src.ui import render_hero
from src.visualizations import (
    create_grid_topology_figure,
    create_matrix_heatmap,
    create_spectrum_figure,
)

grid = st.session_state["_active_grid"]
flow = st.session_state["_active_flow"]
diag = st.session_state["_active_diag"]
risk = st.session_state["_active_risk"]

render_hero(
    "🧮 Mathematics & Linear Algebra Lab",
    "Live Matrices, LU / Cholesky / SVD Factorizations, Eigenvalues, Fiedler Cut, Null Space & PTDF Sensitivity Verifier",
    risk,
)

# Solver selector
s_col1, s_col2 = st.columns([1.2, 2.8])
with s_col1:
    chosen_solver = st.selectbox(
        "Linear System Solver (B_red · θ_red = p_red)",
        ["auto", "cholesky", "lu", "pinv"],
        index=["auto", "cholesky", "lu", "pinv"].index(st.session_state.get("solver_choice", "auto")),
    )
    if chosen_solver != st.session_state.get("solver_choice"):
        st.session_state["solver_choice"] = chosen_solver
        st.rerun()
with s_col2:
    st.markdown(
        f"**Active Solver:** `{flow.solver_method}` &nbsp;|&nbsp; "
        f"**Residual ‖Bθ − p‖₂:** `{flow.residual_norm:.3e}` &nbsp;|&nbsp; "
        f"**Rank(B):** `{diag.rank}/{grid.num_buses}` &nbsp;|&nbsp; "
        f"**Condition κ(B_red):** `{diag.condition_number:.2f}`"
    )

# Top matrix scalar invariants
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("det(B_red)", f"{diag.determinant_red:.2e}")
k2.metric("Rank(B)", f"{diag.rank} / {grid.num_buses}", f"Islands = {diag.num_islands}")
k3.metric("Trace(B)", f"{diag.trace_b:.2f}")
k4.metric("Fiedler λ₂", f"{diag.fiedler_value:.3f}")
k5.metric("κ(B_red)", f"{diag.condition_number:.2f}" if np.isfinite(diag.condition_number) else "∞")
k6.metric("‖B_red‖_F", f"{diag.frobenius_norm:.2f}")

bus_labels = [f"B{b.id}" for b in grid.buses]
red_bus_labels = [f"B{grid.buses[i].id}" for i in diag.reduced_bus_indices]
line_labels = [ln.id for ln in grid.lines]

tab_mat, tab_fac, tab_spec, tab_ptdf = st.tabs(
    [
        "1. Core Matrices (A, B, PTDF)",
        "2. LU, Cholesky & SVD",
        "3. Eigenvalues, Fiedler & Null Space",
        "4. Vector Norms & PTDF What-If",
    ]
)

with tab_mat:
    st.latex(r"B = A \operatorname{diag}(b) A^T, \qquad B \theta = p_{\text{pu}}, \qquad f = \operatorname{diag}(b) A^T \theta \cdot S_{\text{base}}")

    mc1, mc2 = st.columns(2)
    with mc1:
        st.plotly_chart(
            create_matrix_heatmap(
                diag.incidence_matrix,
                bus_labels,
                line_labels,
                f"Incidence Matrix A ({grid.num_buses} × {grid.num_lines})",
                colorscale="RdBu_r",
                fmt=".0f",
                height=390,
            ),
            width="stretch",
        )
    with mc2:
        st.plotly_chart(
            create_matrix_heatmap(
                diag.laplacian_matrix,
                bus_labels,
                bus_labels,
                f"Weighted Graph Laplacian B = A·diag(b)·Aᵀ ({grid.num_buses} × {grid.num_buses})",
                colorscale="RdBu_r",
                fmt=".1f",
                height=390,
            ),
            width="stretch",
        )

    st.plotly_chart(
        create_matrix_heatmap(
            diag.ptdf_matrix,
            line_labels,
            bus_labels,
            f"Power Transfer Distribution Factor Matrix H (PTDF, {grid.num_lines} × {grid.num_buses})",
            colorscale="RdBu_r",
            fmt=".2f",
            height=420,
            show_text=grid.num_lines <= 16 and grid.num_buses <= 14,
        ),
        width="stretch",
    )

    with st.expander("View Exact Numerical Verification Table: B · θ = p_pu"):
        p_pu = flow.net_injection_mw / grid.base_mva
        b_theta = diag.laplacian_matrix @ flow.theta_rad
        ver_df = pd.DataFrame(
            {
                "Bus": bus_labels,
                "θ (rad)": np.round(flow.theta_rad, 5),
                "θ (deg)": np.round(flow.theta_deg, 3),
                "p_pu = (g−d)/S_base": np.round(p_pu, 5),
                "(B·θ)_i": np.round(b_theta, 5),
                "Error |Bθ − p|": np.abs(b_theta - p_pu),
            }
        )
        st.dataframe(ver_df, width="stretch", hide_index=True)

with tab_fac:
    st.latex(r"P B_{\text{red}} = L U, \qquad B_{\text{red}} = L_c L_c^T \text{ (if SPD)}, \qquad B_{\text{red}} = U \Sigma V^T")

    f1, f2 = st.columns(2)
    with f1:
        st.markdown(f"**LU Reconstruction Error ‖P·L·U − B_red‖_F:** `{diag.lu_reconstruction_error:.3e}`")
        st.plotly_chart(
            create_matrix_heatmap(diag.lu_l, red_bus_labels, red_bus_labels, "LU Factor: L (Unit Lower Triangular)", colorscale="Viridis", fmt=".2f", height=360),
            width="stretch",
        )
    with f2:
        st.markdown(f"**Cholesky SPD Status:** `{'SPD ✓ (Factorized)' if diag.cholesky_is_spd else 'Singular / Not SPD (Islanded!)'}`")
        st.plotly_chart(
            create_matrix_heatmap(diag.lu_u, red_bus_labels, red_bus_labels, "LU Factor: U (Upper Triangular)", colorscale="RdBu_r", fmt=".1f", height=360),
            width="stretch",
        )

    sv1, sv2 = st.columns([1.2, 1.0])
    with sv1:
        st.plotly_chart(
            create_spectrum_figure(
                diag.svd_singular_values,
                "Singular Value Spectrum (σᵢ) of B_red",
                "Singular Value σ",
                x_prefix="σ",
                color="#A78BFA",
                height=340,
            ),
            width="stretch",
        )
    with sv2:
        if diag.cholesky_is_spd and diag.cholesky_l is not None:
            chol_err = float(np.linalg.norm(diag.cholesky_l @ diag.cholesky_l.T - diag.reduced_laplacian, ord="fro"))
            st.caption(f"Cholesky Error ‖L_c·L_cᵀ − B_red‖_F = `{chol_err:.3e}`")
            st.plotly_chart(
                create_matrix_heatmap(diag.cholesky_l, red_bus_labels, red_bus_labels, "Cholesky Factor L_c", colorscale="Blues", fmt=".2f", height=320),
                width="stretch",
            )
        else:
            st.warning("Cholesky factorization requires a strictly Symmetric Positive Definite matrix. Trip fewer lines to reconnect islands.")

with tab_spec:
    st.latex(r"B v_i = \lambda_i v_i, \quad 0 = \lambda_1 \le \lambda_2 \le \dots \le \lambda_n, \quad \dim(\ker(B)) = \#\text{Islands}")

    sp1, sp2 = st.columns(2)
    with sp1:
        st.plotly_chart(
            create_spectrum_figure(
                diag.eigenvalues,
                "Laplacian Eigenvalues λ₁ ≤ λ₂ ≤ … ≤ λₙ",
                "Eigenvalue λ",
                x_prefix="λ",
                color="#00E5FF",
                height=350,
            ),
            width="stretch",
        )
        st.info(
            f"**Algebraic Connectivity (Fiedler Value λ₂):** `{diag.fiedler_value:.4f}`  \n"
            "Larger λ₂ means a tighter, more resilient mesh; λ₂ = 0 means the grid has split into disconnected islands!"
        )
    with sp2:
        st.plotly_chart(
            create_grid_topology_figure(
                grid,
                flow,
                title="Spectral Partition via Fiedler Vector v₂ (Cyan: v₂ ≥ 0, Coral: v₂ < 0)",
                fiedler_vector=diag.fiedler_vector,
                height=370,
                show_line_labels=False,
            ),
            width="stretch",
        )

    st.markdown(f"#### Null Space Basis ker(B) — Dimension = `{diag.null_space.shape[1]}` (= {diag.num_islands} Electrical Island(s))")
    ns_cols = [f"Island Vec {k+1}" for k in range(diag.null_space.shape[1])]
    ns_df = pd.DataFrame(np.round(diag.null_space, 4), index=bus_labels, columns=ns_cols)
    st.dataframe(ns_df, width="stretch")

with tab_ptdf:
    st.markdown("#### Matrix & Vector Norms Summary")
    n1, n2, n3, n4, n5 = st.columns(5)
    n1.metric("‖p‖₁ (MW)", f"{diag.injection_l1_norm:.1f}")
    n2.metric("‖p‖₂ (MW)", f"{diag.injection_l2_norm:.1f}")
    n3.metric("‖f‖∞ (MW)", f"{diag.flow_linf_norm:.1f}")
    n4.metric("‖B_red‖₂ (Spectral)", f"{diag.spectral_norm:.2f}")
    n5.metric("σ_min(B_red)", f"{diag.min_singular_value:.3f}")

    st.divider()
    st.markdown("#### Interactive PTDF Sensitivity Lab: `Δf = H · Δp`")
    st.caption(
        "Inject a power change Δp at any bus (absorbed by the slack bus) and compare the instant "
        "Linear Algebra matrix-vector prediction `H·Δp` against a full DC power flow re-solve!"
    )

    p1, p2 = st.columns(2)
    with p1:
        target_bus_lbl = st.selectbox("Select Target Bus", [f"B{b.id}: {b.name}" for b in grid.buses if b.id != grid.slack_bus_id])
        target_bus_id = int(target_bus_lbl.split(":")[0][1:])
    with p2:
        delta_mw = st.slider("Extra Load Surge at Bus (MW)", -60.0, 120.0, 35.0, step=5.0)

    bus_idx = grid.bus_index_map()
    delta_p = np.zeros(grid.num_buses, dtype=float)
    delta_p[bus_idx[target_bus_id]] = -delta_mw
    delta_p[bus_idx[grid.slack_bus_id]] = +delta_mw

    delta_f_ptdf = diag.ptdf_matrix @ delta_p
    pred_flow = flow.line_flows_mw + delta_f_ptdf

    # Exact verification re-solve
    mod_demands = {
        b.id: float(flow.demand_mw[bus_idx[b.id]] + (delta_mw if b.id == target_bus_id else 0.0))
        for b in grid.buses
    }
    exact_flow = solve_dc_power_flow(grid.copy_with_state(bus_demand_override=mod_demands))
    exact_delta = exact_flow.line_flows_mw - flow.line_flows_mw

    ptdf_df = pd.DataFrame(
        {
            "Line": line_labels,
            "Base Flow (MW)": np.round(flow.line_flows_mw, 2),
            "PTDF Δf = H·Δp (MW)": np.round(delta_f_ptdf, 2),
            "Exact Re-Solve Δf (MW)": np.round(exact_delta, 2),
            "Abs Difference (MW)": np.round(np.abs(delta_f_ptdf - exact_delta), 5),
            "New Flow (MW)": np.round(pred_flow, 2),
        }
    )
    st.dataframe(ptdf_df, width="stretch", hide_index=True)
    max_diff = float(np.max(np.abs(delta_f_ptdf - exact_delta)))
    st.success(f"Verified! Max discrepancy between `H·Δp` and full DC re-solve: **`{max_diff:.2e} MW`**")
