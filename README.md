# ⚡ Smart Electricity Power Distribution and Blackout Prevention System

An interactive **Mathematics & Linear Algebra Engineering Project** built with **Python, Streamlit, NumPy, SciPy, and Plotly**.

It models multi-bus regional power grids using exact DC power flow equations, graph Laplacians, spectral connectivity, LU/Cholesky/SVD factorizations, Sherman-Morrison N-1 contingencies, Monte Carlo risk simulation, DC Optimal Power Flow (Linear Programming), and step-by-step cascading blackout simulation.

---

## 📁 Project Structure

```text
smart-grid-la/
├── app.py                        # Streamlit entry point & shared navigation/sidebar
├── requirements.txt              # Dependencies
├── README.md                     # Documentation & mathematical guide
├── .streamlit/
│   └── config.toml               # Dark SCADA control-room theme
├── src/
│   ├── __init__.py
│   ├── models.py                 # Dataclasses for buses, generators, lines, results
│   ├── grid_data.py              # 6-Bus, 10-Bus Regional & 14-Bus Metro Ring presets + 24h profiles
│   ├── linear_algebra.py         # Incidence A, Laplacian B, DC Power Flow, LU, Cholesky, SVD, Eigen, Null Space, PTDF
│   ├── analytics.py              # Overload detection, Sherman-Morrison LODF, Risk Index, 24h forecast, Monte Carlo
│   ├── optimizer.py              # Smart Electricity Distribution via DC-OPF (SciPy HiGHS LP)
│   ├── simulator.py              # Power station & line failure cascading blackout engine
│   ├── visualizations.py         # Interactive Plotly topology maps, heatmaps, gauges, spectra
│   └── ui.py                     # Shared styling, session state & live SCADA sidebar
├── pages/
│   ├── 1_Grid_Monitor.py         # Live electricity monitoring, topology map & 24h curve
│   ├── 2_Overload_and_Risk.py    # Overload alerts, N-1 LODF matrix, risk gauge & Monte Carlo
│   ├── 3_Smart_Distribution.py   # DC-OPF optimizer, Before vs. After redispatch & priority protection
│   ├── 4_Failure_Simulation.py   # Power station / line fault injection & cascading blackout replay
│   └── 5_Linear_Algebra_Lab.py   # Matrices, factorizations, eigenvalues, Fiedler cut, null space & PTDF verifier
└── tests/
    └── test_engine.py            # Automated pytest verification suite
```

---

## 🧮 Mathematical & Linear Algebra Foundation

1. **Incidence Matrix** $A \in \mathbb{R}^{n \times m}$ and **Susceptance Matrix** $D_b = \operatorname{diag}(1/X_e)$.
2. **Weighted Graph Laplacian** $B = A D_b A^T \in \mathbb{R}^{n \times n}$:
   - Symmetric positive semi-definite ($B = B^T$, $B\mathbf{1} = 0$).
   - **Island count** $= n - \operatorname{rank}(B) = \dim(\ker(B))$.
3. **DC Power Flow Linear System**:
   $$B_{\text{red}} \theta_{\text{red}} = p_{\text{red}}, \qquad f = D_b A^T \theta \cdot S_{\text{base}}$$
   Solved via **Cholesky** ($L_c L_c^T$), **LU** ($P B_{\text{red}} = LU$), or **Pseudoinverse** fallback.
4. **PTDF Sensitivity & Sherman-Morrison N-1 LODF**:
   - $H = D_b A^T B_{\text{red}}^+$ predicts flow changes $\Delta f = H \Delta p$.
   - Rank-1 update gives $\text{LODF}_{k,e} = \frac{H_{k,u}-H_{k,v}}{1-(H_{e,u}-H_{e,v})}$.
5. **Spectral Analysis**:
   - Eigenvalues $0 = \lambda_1 \le \lambda_2 \le \dots \le \lambda_n$; **Fiedler value** $\lambda_2$ quantifies algebraic connectivity, and **Fiedler vector** $v_2$ partitions the grid along its weakest cut.
   - **SVD** ($B_{\text{red}} = U \Sigma V^T$) yields condition number $\kappa(B_{\text{red}}) = \sigma_{\max}/\sigma_{\min}$.
6. **Smart Electricity Distribution (DC-OPF via SciPy HiGHS)**:
   $$\min_{g, \theta, s} \sum c_k g_k + \sum (\text{Penalty} \cdot w_i) s_i$$
   subject to nodal balance, line thermal limits, and generator bounds — protecting critical buses (Hospital, Airport) with higher priority weights $w_i$.

---

## 🚀 How to Run (Windows PowerShell)

Using `uv` (recommended):

```powershell
cd C:\Users\avula\OneDrive\Documents\Desktop\smart-grid-la
.\.venv\Scripts\python.exe -m streamlit run app.py
```

To run the automated math & engineering tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
