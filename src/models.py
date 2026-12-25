"""Data models for the Smart Electricity Power Distribution & Blackout Prevention System."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class Bus:
    """Represents a node (power station, substation, or load zone) in the grid."""

    id: int
    name: str
    bus_type: str  # "slack", "generator", "load", "interconnect"
    base_demand_mw: float
    priority: float  # Higher = more critical (e.g. Hospital = 10.0, Industrial = 2.0)
    zone: str
    x: float  # 2D schematic coordinate for topology plot
    y: float
    is_critical: bool = False


@dataclass(frozen=True)
class Generator:
    """Represents a dispatchable power generation unit connected to a bus."""

    id: str
    name: str
    bus_id: int
    fuel_type: str  # "Thermal", "Hydro", "Solar/Wind", "Nuclear", "Gas Peaker"
    min_mw: float
    max_mw: float
    base_dispatch_mw: float
    cost_per_mwh: float  # $/MWh for DC-OPF optimization
    online: bool = True


@dataclass(frozen=True)
class TransmissionLine:
    """Represents a directed transmission line connecting two buses."""

    id: str
    name: str
    from_bus: int
    to_bus: int
    reactance_pu: float  # Inductive reactance X (pu); susceptance b = 1 / X
    capacity_mw: float   # Thermal limit F_max (MW)
    resistance_pu: float = 0.01  # Used for resistive loss approximation I^2 * R
    online: bool = True

    @property
    def susceptance(self) -> float:
        """Line susceptance b = 1 / X (used in DC power flow B = A diag(b) A^T)."""
        return 1.0 / self.reactance_pu


@dataclass
class GridNetwork:
    """Complete power grid topology and operating parameters."""

    name: str
    description: str
    buses: List[Bus]
    generators: List[Generator]
    lines: List[TransmissionLine]
    slack_bus_id: int = 0
    base_mva: float = 100.0

    @property
    def num_buses(self) -> int:
        return len(self.buses)

    @property
    def num_lines(self) -> int:
        return len(self.lines)

    def bus_by_id(self, bus_id: int) -> Bus:
        for b in self.buses:
            if b.id == bus_id:
                return b
        raise KeyError(f"Bus id {bus_id} not found")

    def bus_index_map(self) -> Dict[int, int]:
        return {b.id: idx for idx, b in enumerate(self.buses)}

    def copy_with_state(
        self,
        demand_multiplier: float = 1.0,
        tripped_generators: Optional[set] = None,
        tripped_lines: Optional[set] = None,
        generator_dispatch_override: Optional[Dict[str, float]] = None,
        bus_demand_override: Optional[Dict[int, float]] = None,
    ) -> "GridNetwork":
        """Return a modified copy of the grid with applied demand, outages, or dispatch."""
        tripped_generators = tripped_generators or set()
        tripped_lines = tripped_lines or set()
        generator_dispatch_override = generator_dispatch_override or {}
        bus_demand_override = bus_demand_override or {}

        new_buses = [
            Bus(
                id=b.id,
                name=b.name,
                bus_type=b.bus_type,
                base_demand_mw=float(
                    bus_demand_override.get(b.id, b.base_demand_mw * demand_multiplier)
                ),
                priority=b.priority,
                zone=b.zone,
                x=b.x,
                y=b.y,
                is_critical=b.is_critical,
            )
            for b in self.buses
        ]

        new_gens = []
        for g in self.generators:
            is_online = g.online and (g.id not in tripped_generators)
            dispatch = (
                generator_dispatch_override.get(g.id, g.base_dispatch_mw)
                if is_online
                else 0.0
            )
            dispatch = float(np.clip(dispatch, 0.0, g.max_mw)) if is_online else 0.0
            new_gens.append(
                Generator(
                    id=g.id,
                    name=g.name,
                    bus_id=g.bus_id,
                    fuel_type=g.fuel_type,
                    min_mw=g.min_mw,
                    max_mw=g.max_mw,
                    base_dispatch_mw=dispatch,
                    cost_per_mwh=g.cost_per_mwh,
                    online=is_online,
                )
            )

        new_lines = [
            TransmissionLine(
                id=ln.id,
                name=ln.name,
                from_bus=ln.from_bus,
                to_bus=ln.to_bus,
                reactance_pu=ln.reactance_pu,
                capacity_mw=ln.capacity_mw,
                resistance_pu=ln.resistance_pu,
                online=ln.online and (ln.id not in tripped_lines),
            )
            for ln in self.lines
        ]

        return GridNetwork(
            name=self.name,
            description=self.description,
            buses=new_buses,
            generators=new_gens,
            lines=new_lines,
            slack_bus_id=self.slack_bus_id,
            base_mva=self.base_mva,
        )


@dataclass
class PowerFlowResult:
    """Result of solving DC power flow B * theta = p and computing matrix diagnostics."""

    theta_rad: np.ndarray            # Bus voltage phase angles (radians)
    theta_deg: np.ndarray            # Bus voltage phase angles (degrees)
    net_injection_mw: np.ndarray     # p = g - d (MW)
    generation_mw: np.ndarray        # g per bus (MW)
    demand_mw: np.ndarray            # d per bus (MW)
    served_demand_mw: np.ndarray     # actual served demand per bus (after island balancing)
    shed_demand_mw: np.ndarray       # unserved demand / load shed per bus (MW)
    line_flows_mw: np.ndarray        # f = diag(b) A^T theta * base_mva (MW)
    line_loading_pct: np.ndarray     # |f_e| / F_max * 100 (%)
    line_losses_mw: np.ndarray       # Approximate resistive losses (MW)
    line_statuses: List[str]         # "Normal" | "Warning" | "Critical" | "Overloaded" | "Offline"
    islands: List[List[int]]         # Connected bus-id components
    residual_norm: float             # ||B * theta - p_pu||_2
    solver_method: str               # "Cholesky", "LU", or "Pseudoinverse"
    slack_bus_used: int
    total_generation_mw: float
    total_demand_mw: float
    total_served_mw: float
    total_shed_mw: float
    total_losses_mw: float
    total_online_capacity_mw: float
    reserve_margin_pct: float
    max_loading_pct: float
    overloaded_line_ids: List[str] = field(default_factory=list)
    warning_line_ids: List[str] = field(default_factory=list)
    critical_line_ids: List[str] = field(default_factory=list)
    generator_dispatch_mw: Dict[str, float] = field(default_factory=dict)  # Actual post-balance MW per unit


@dataclass
class LinearAlgebraDiagnostics:
    """Comprehensive Linear Algebra properties of the grid matrices."""

    incidence_matrix: np.ndarray          # A (n x m)
    susceptance_diag: np.ndarray          # diag(b) (m x m)
    laplacian_matrix: np.ndarray          # B = A diag(b) A^T (n x n)
    reduced_laplacian: np.ndarray         # B_red ((n-1) x (n-1))
    ptdf_matrix: np.ndarray               # H (m x n) Power Transfer Distribution Factor
    lu_p: np.ndarray
    lu_l: np.ndarray
    lu_u: np.ndarray
    lu_reconstruction_error: float
    cholesky_l: Optional[np.ndarray]
    cholesky_is_spd: bool
    svd_u: np.ndarray
    svd_singular_values: np.ndarray
    svd_vt: np.ndarray
    eigenvalues: np.ndarray               # Ascending eigenvalues of B
    eigenvectors: np.ndarray              # Columns are orthonormal eigenvectors of B
    fiedler_value: float                  # lambda_2 (algebraic connectivity)
    fiedler_vector: np.ndarray            # v_2 (weakest graph cut indicator)
    null_space: np.ndarray                # Basis vectors for ker(B)
    rank: int
    num_islands: int
    determinant_red: float
    trace_b: float
    condition_number: float
    frobenius_norm: float
    spectral_norm: float
    min_singular_value: float
    injection_l1_norm: float
    injection_l2_norm: float
    flow_linf_norm: float
    active_line_indices: List[int]
    reduced_bus_indices: List[int]


@dataclass
class ContingencyRecord:
    """Result of an N-1 single-line outage screening check."""

    tripped_line_id: str
    tripped_line_name: str
    causes_island: bool
    max_loading_after_pct: float
    worst_affected_line: str
    num_new_overloads: int
    overloaded_lines: List[str]
    risk_level: str  # "Safe" | "Moderate" | "Severe" | "Critical"
    lodf_max: float


@dataclass
class RiskAssessment:
    """Composite Blackout Risk Score and sub-factor breakdown."""

    overall_score: float             # 0 to 100
    risk_tier: str                   # "LOW" | "MODERATE" | "HIGH" | "CRITICAL"
    loading_component: float
    reserve_component: float
    spectral_component: float
    contingency_component: float
    islanding_component: float
    shedding_component: float
    weights: Dict[str, float]
    recommendations: List[str]


@dataclass
class OptimizationResult:
    """Result of DC Optimal Power Flow (SciPy HiGHS linear program)."""

    success: bool
    message: str
    optimal_dispatch: Dict[str, float]
    optimal_shed_by_bus: Dict[int, float]
    before_flow: PowerFlowResult
    after_flow: PowerFlowResult
    before_cost_per_hr: float
    after_cost_per_hr: float
    cost_delta_per_hr: float
    before_overloads: int
    after_overloads: int
    before_max_loading_pct: float
    after_max_loading_pct: float
    before_shed_mw: float
    after_shed_mw: float
    critical_buses_protected: int
    total_critical_buses: int


@dataclass
class CascadeStep:
    """Single iteration snapshot in a cascading blackout simulation."""

    step: int
    description: str
    tripped_lines_this_step: List[str]
    tripped_generators_this_step: List[str]
    cumulative_offline_lines: List[str]
    cumulative_offline_generators: List[str]
    flow_result: PowerFlowResult
    diagnostics: LinearAlgebraDiagnostics
    risk_score: float
    status: str  # "Initial Fault" | "Propagating" | "Stabilized" | "Blackout"
