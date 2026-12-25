"""Page 5: Linear Algebra Mathematical Engine & Interactive Verification Lab."""

import numpy as np
import pandas as pd
import streamlit as st

from src.grid_data import get_grid_presets
from src.linear_algebra import compute_linear_algebra_diagnostics, solve_dc_power_flow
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

tab_mat, tab_fac, tab_spec, tab_ptdf, tab_worked = st.tabs(
    [
        "1. Core Matrices (A, B, PTDF)",
        "2. LU, Cholesky & SVD",
        "3. Eigenvalues, Fiedler & Null Space",
        "4. Vector Norms & PTDF What-If",
        "5. Step-by-Step Worked Math (6-Bus)",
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

with tab_worked:
    st.markdown("### 📘 Step-by-Step Worked Example: 6-Bus Teaching Grid")
    st.caption(
        "Designed for undergraduate students and faculty presentations. Every matrix and vector below "
        "is computed live on the compact 6-Bus, 8-Line network so you can verify every rule by hand!"
    )

    ex_grid = get_grid_presets()["6-Bus Compact Grid"]
    ex_flow = solve_dc_power_flow(ex_grid)
    ex_diag = compute_linear_algebra_diagnostics(ex_grid, ex_flow)
    ex_bus_lbl = [f"B{b.id}" for b in ex_grid.buses]
    ex_red_lbl = [f"B{ex_grid.buses[i].id}" for i in ex_diag.reduced_bus_indices]
    ex_line_lbl = [ln.id for ln in ex_grid.lines]

    with st.expander("Step 1 — Bus & Transmission Line Matrices (Incidence Matrix A)", expanded=True):
        st.markdown(
            """
            Think of the power grid as a graph with **6 nodes (buses)** and **8 edges (transmission lines)**.
            We build the **Incidence Matrix $A$** of size $6 \\times 8$:
            - Put **$+1$** in row $u$ where line $e$ **leaves** bus $u$.
            - Put **$-1$** in row $v$ where line $e$ **enters** bus $v$.
            - Put **$0$** everywhere else.

            **Real-world meaning:** Multiplying $A f$ calculates the *net power leaving every substation* (Kirchhoff's Current Law!).
            """
        )
        st.dataframe(pd.DataFrame(ex_diag.incidence_matrix.astype(int), index=ex_bus_lbl, columns=ex_line_lbl), width="stretch")

    with st.expander("Step 2 — Weighted Susceptance / Graph Laplacian Matrix B = A·diag(b)·Aᵀ"):
        st.markdown(
            """
            Each line has reactance $X_e$ (opposition to AC power flow). Its **susceptance** is $b_e = 1 / X_e$.
            We put all $b_e$ on the diagonal of $D_b = \\operatorname{diag}(b)$ and compute:
            $$B = A \\, D_b \\, A^T$$
            - **Diagonal entry $B_{ii}$** = sum of susceptances of all lines connected to bus $i$ (always positive).
            - **Off-diagonal entry $B_{ij}$** = $-b_{ij}$ if bus $i$ connects to bus $j$, else $0$.
            - **Symmetry:** $B = B^T$ because power can flow either way along a transmission line.
            """
        )
        st.dataframe(pd.DataFrame(np.round(ex_diag.laplacian_matrix, 2), index=ex_bus_lbl, columns=ex_bus_lbl), width="stretch")

    with st.expander("Step 3 — Why B · 1 = 0 (Row Sums Always Equal Zero)"):
        ones = np.ones(ex_grid.num_buses)
        b_ones = ex_diag.laplacian_matrix @ ones
        st.markdown(
            r"""
            Let $\mathbf{1} = [1, 1, 1, 1, 1, 1]^T$ be the all-ones vector. Every column of $A$ contains one $+1$
            and one $-1$, so **$A^T \mathbf{1} = \mathbf{0}$**. Therefore:
            $$B \mathbf{1} = A D_b (A^T \mathbf{1}) = A D_b \mathbf{0} = \mathbf{0}$$
            **Physical meaning:** Adding the same angle shift (say $+10^\circ$) to *every* bus changes no angle *differences*
            $(\theta_u - \theta_v)$, so zero power flows! That is why $B$ is **singular** ($\det(B) = 0$) until we fix a reference bus.
            """
        )
        st.dataframe(
            pd.DataFrame({"Bus": ex_bus_lbl, "Diagonal B_ii": np.round(np.diag(ex_diag.laplacian_matrix), 3), "(B · 1)_i": np.round(b_ones, 12)}),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Step 4 — Reduced Matrix B_red & Cholesky Factorization"):
        st.markdown(
            """
            We choose **Bus 0 (Slack Bus)** as our angle reference ($\\theta_0 = 0$) and delete Row 0 and Column 0 of $B$.
            The resulting $5 \\times 5$ matrix **$B_{\\text{red}}$** is **Symmetric Positive Definite (SPD)** whenever the grid is connected!
            Because it is SPD, we can factor it into a lower triangular matrix $L_c$:
            $$B_{\\text{red}} = L_c L_c^T$$
            **Real-world advantage:** Cholesky is roughly **2× faster** than general LU decomposition and numerically rock-solid — real control centers use it thousands of times per second!
            """
        )
        c_ex1, c_ex2 = st.columns(2)
        with c_ex1:
            st.caption("**Reduced Laplacian B_red (5 × 5)**")
            st.dataframe(pd.DataFrame(np.round(ex_diag.reduced_laplacian, 2), index=ex_red_lbl, columns=ex_red_lbl), width="stretch")
        with c_ex2:
            if ex_diag.cholesky_l is not None:
                st.caption("**Cholesky Factor L_c (B_red = L_c · L_cᵀ)**")
                st.dataframe(pd.DataFrame(np.round(ex_diag.cholesky_l, 3), index=ex_red_lbl, columns=ex_red_lbl), width="stretch")

    with st.expander("Step 5 — Eigenvalues, Eigenvectors & the Fiedler Value (λ₂)"):
        st.markdown(
            """
            Solving $B v_i = \\lambda_i v_i$ gives real, non-negative eigenvalues sorted $0 = \\lambda_1 \\le \\lambda_2 \\le \\dots \\le \\lambda_6$:
            - **$\\lambda_1 = 0$** always corresponds to eigenvector $\\mathbf{1}$ (from Step 3).
            - **$\\lambda_2$ (Fiedler Value)** measures how strongly connected the grid is. Bigger $\\lambda_2$ = stronger mesh. If $\\lambda_2 = 0$, the grid has **broken into islands**!
            - **$v_2$ (Fiedler Vector)** splits buses by sign ($+$ vs $-$) to reveal the **weakest cut** where a blackout could split the city in two.
            """
        )
        eig_df = pd.DataFrame(
            {
                "Mode": [f"λ{i+1}" for i in range(len(ex_diag.eigenvalues))],
                "Eigenvalue": np.round(ex_diag.eigenvalues, 4),
                "Meaning": ["Always 0 (reference shift)"] + ["Fiedler (weakest cut connectivity!)"] + ["Higher structural mode"] * (len(ex_diag.eigenvalues) - 2),
            }
        )
        st.dataframe(eig_df, width="stretch", hide_index=True)

    with st.expander("Step 6 — Null Space ker(B) & Automatic Island Detection"):
        st.markdown(
            """
            The **Rank-Nullity Theorem** states: $\\operatorname{rank}(B) + \\dim(\\ker(B)) = n$.
            For any power grid graph, the number of disconnected **electrical islands** equals the dimension of the null space:
            $$\\#\\text{Islands} = n - \\operatorname{rank}(B) = \\dim(\\ker(B))$$
            For the healthy 6-Bus grid, `rank(B) = 5` and `n = 6`, so **1 island**. Try clicking **Hospital Cut** in the sidebar to see `rank(B)` drop and `dim(ker(B))` jump to **2**!
            """
        )
        st.dataframe(
            pd.DataFrame(np.round(ex_diag.null_space, 4), index=ex_bus_lbl, columns=[f"Null Vec {k+1}" for k in range(ex_diag.null_space.shape[1])]),
            width="stretch",
        )

    with st.expander("Step 7 — Complete DC Power Flow Calculation (B_red · θ_red = p_red)"):
        st.markdown(
            """
            1. Compute net power injection at each bus: $p_i = (g_i - d_i) / S_{\\text{base}}$ (in per-unit, $S_{\\text{base}} = 100\\text{ MVA}$).
            2. Solve **$B_{\\text{red}} \\theta_{\\text{red}} = p_{\\text{red}}$** for voltage angles $\\theta$ (radians).
            3. Compute actual MW flow on every line: **$f_e = b_e (\\theta_u - \\theta_v) \\cdot S_{\\text{base}}$**.
            """
        )
        pf_df = pd.DataFrame(
            {
                "Line": ex_line_lbl,
                "From → To": [f"B{ln.from_bus} → B{ln.to_bus}" for ln in ex_grid.lines],
                "b_e = 1/X": np.round([ln.susceptance for ln in ex_grid.lines], 2),
                "θ_u − θ_v (rad)": np.round(
                    [ex_flow.theta_rad[ln.from_bus] - ex_flow.theta_rad[ln.to_bus] for ln in ex_grid.lines], 4
                ),
                "Flow f_e (MW)": np.round(ex_flow.line_flows_mw, 2),
                "Limit (MW)": [ln.capacity_mw for ln in ex_grid.lines],
                "Loading (%)": np.round(ex_flow.line_loading_pct, 1),
            }
        )
        st.dataframe(pf_df, width="stretch", hide_index=True)

st.divider()
st.markdown("#### 📥 Export Linear Algebra Matrices (CSV)")
mx1, mx2, mx3 = st.columns(3)
with mx1:
    st.download_button(
        "Download Incidence Matrix A",
        data=pd.DataFrame(diag.incidence_matrix, index=bus_labels, columns=line_labels).to_csv().encode("utf-8"),
        file_name=f"matrix_A_{grid.num_buses}bus.csv",
        mime="text/csv",
        width="stretch",
    )
with mx2:
    st.download_button(
        "Download Laplacian Matrix B",
        data=pd.DataFrame(diag.laplacian_matrix, index=bus_labels, columns=bus_labels).to_csv().encode("utf-8"),
        file_name=f"matrix_B_{grid.num_buses}bus.csv",
        mime="text/csv",
        width="stretch",
    )
with mx3:
    st.download_button(
        "Download PTDF Matrix H",
        data=pd.DataFrame(diag.ptdf_matrix, index=line_labels, columns=bus_labels).to_csv().encode("utf-8"),
        file_name=f"matrix_PTDF_{grid.num_buses}bus.csv",
        mime="text/csv",
        width="stretch",
    )

with st.expander("🎓 Faculty Viva Quick Reference (Common Questions & Short Answers)"):
    st.markdown(
        """
        | Viva Question | Crisp Answer |
        | :--- | :--- |
        | **Why use DC Power Flow instead of AC?** | DC power flow linearizes the nonlinear AC equations (assuming flat 1.0 pu voltages, small angle differences $\\sin\\theta \\approx \\theta$, and $X \\gg R$). This turns power flow into an exact linear system **$B\\theta = p$** suitable for real-time screening, N-1 contingency analysis, and linear programming (DC-OPF). |
        | **Why delete one row/column to form $B_{\\text{red}}$?** | Because every row of Laplacian $B$ sums to zero ($B\\mathbf{1} = 0$), so $B$ is singular ($\\det(B)=0$). Fixing one reference (slack) bus $\\theta_{\\text{ref}}=0$ removes the redundant equation and makes $B_{\\text{red}}$ strictly Symmetric Positive Definite (SPD). |
        | **How do you detect islands mathematically?** | Using the Rank-Nullity Theorem: **Number of Islands = $n - \\operatorname{rank}(B) = \\dim(\\ker(B))$**. When lines disconnect a hospital or zone, $\\operatorname{rank}(B)$ drops by 1 and the Fiedler eigenvalue $\\lambda_2$ drops to `0`. |
        | **What does Condition Number $\\kappa(B_{\\text{red}})$ tell us?** | $\\kappa = \\sigma_{\\max}/\\sigma_{\\min}$ measures numerical sensitivity. A small $\\kappa$ means a stiff, well-meshed grid; a huge $\\kappa$ signals weak corridors where tiny load changes cause large voltage angle swings. |
        | **How does Sherman-Morrison speed up N-1 analysis?** | Removing one line changes $B$ by a rank-1 update ($-b_e a_e a_e^T$). Instead of inverting $B_{\\text{red}}$ $m$ times ($O(m \\cdot n^3)$), the **LODF** formula computes post-outage flows directly from the PTDF matrix $H$ in $O(m)$ per line. |
        | **How does Smart OPF protect hospitals first?** | In the objective function $\\sum c_k g_k + \\sum (\\text{Penalty} \\cdot w_i) s_i$, hospitals/airports have priority weight $w_i = 9.5\\text{–}10.0$ vs. industrial $w_i = 3.0$, so the HiGHS LP solver only curtails non-critical industrial loads if strictly unavoidable. |
        """
    )
