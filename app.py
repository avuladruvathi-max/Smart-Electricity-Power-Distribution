
"""Entry point for the Smart Electricity Power Distribution & Blackout Prevention System."""

import streamlit as st

from src.ui import (
    evaluate_live_grid,
    init_session_state,
    inject_css,
    render_global_sidebar,
)

# Page configuration
st.set_page_config(
    page_title="Smart Grid | Power Distribution & Blackout Prevention",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize application
inject_css()
init_session_state()

# Initialize active grid before accessing session state
if "_active_grid" not in st.session_state:
    st.session_state["_active_grid"] = None

# Render global sidebar
active_grid = render_global_sidebar()

# Evaluate live grid
flow, diag, risk, contingencies = evaluate_live_grid(active_grid)

# Store computed values in session state
st.session_state["_active_grid"] = active_grid
st.session_state["_active_flow"] = flow
st.session_state["_active_diag"] = diag
st.session_state["_active_risk"] = risk
st.session_state["_active_contingencies"] = contingencies

# Register multipage navigation
pages = [
    st.Page(
        "pages/1_Grid_Monitor.py",
        title="Grid Monitor",
        icon="📡",
        default=True,
    ),
    st.Page(
        "pages/2_Overload_and_Risk.py",
        title="Overload & Blackout Risk",
        icon="⚠️",
    ),
    st.Page(
        "pages/3_Smart_Distribution.py",
        title="Smart Distribution (OPF)",
        icon="🧠",
    ),
    st.Page(
        "pages/4_Failure_Simulation.py",
        title="Failure & Cascade Sim",
        icon="💥",
    ),
    st.Page(
        "pages/5_Linear_Algebra_Lab.py",
        title="Linear Algebra Lab",
        icon="🧮",
    ),
]

# Run selected page
pg = st.navigation(pages)
pg.run()
