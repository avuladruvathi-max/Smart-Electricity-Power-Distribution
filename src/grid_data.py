"""Preset realistic power grid topologies and 24-hour load profiles."""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from src.models import Bus, Generator, GridNetwork, TransmissionLine


def build_10bus_regional_grid() -> GridNetwork:
    """10-Bus Regional Power Transmission Grid (default engineering demo)."""
    buses = [
        Bus(0, "Alpha Thermal Plant", "slack", 40.0, 6.0, "Generation", 0.0, 4.5, False),
        Bus(1, "Hydro Ridge Station", "generator", 25.0, 5.0, "Generation", 0.5, 0.5, False),
        Bus(2, "SunWind Solar Farm", "generator", 15.0, 4.0, "Generation", 4.5, 6.5, False),
        Bus(3, "North Relay Hub", "interconnect", 30.0, 5.0, "Corridor", 3.0, 4.0, False),
        Bus(4, "Central Substation", "interconnect", 35.0, 6.5, "Corridor", 3.5, 1.5, False),
        Bus(5, "City General Hospital", "load", 85.0, 10.0, "Critical", 6.2, 4.2, True),
        Bus(6, "Downtown Commercial", "load", 130.0, 7.0, "Metro", 6.8, 1.8, False),
        Bus(7, "Heavy Industrial Park", "load", 145.0, 3.0, "Industrial", 9.0, 3.2, False),
        Bus(8, "Residential North", "load", 95.0, 5.5, "Residential", 8.5, 6.0, False),
        Bus(9, "Residential South", "load", 90.0, 5.0, "Residential", 9.2, 0.5, False),
    ]

    generators = [
        Generator("G1", "Alpha Thermal Unit A", 0, "Thermal", 40.0, 320.0, 270.0, 48.0),
        Generator("G2", "Hydro Ridge Turbine", 1, "Hydro", 20.0, 260.0, 220.0, 24.0),
        Generator("G3", "SunWind Renewable Array", 2, "Solar/Wind", 0.0, 200.0, 150.0, 12.0),
        Generator("G4", "Downtown Gas Peaker", 6, "Gas Peaker", 0.0, 120.0, 50.0, 82.0),
    ]

    lines = [
        TransmissionLine("L01", "Alpha -> North Hub", 0, 3, 0.08, 220.0, 0.012),
        TransmissionLine("L02", "Alpha -> Hydro Ridge", 0, 1, 0.10, 160.0, 0.015),
        TransmissionLine("L03", "Alpha -> SunWind", 0, 2, 0.12, 140.0, 0.018),
        TransmissionLine("L04", "Hydro -> Central Sub", 1, 4, 0.07, 240.0, 0.010),
        TransmissionLine("L05", "SunWind -> North Hub", 2, 3, 0.09, 175.0, 0.014),
        TransmissionLine("L06", "SunWind -> Res. North", 2, 8, 0.11, 155.0, 0.016),
        TransmissionLine("L07", "North Hub -> Central Sub", 3, 4, 0.06, 190.0, 0.009),
        TransmissionLine("L08", "North Hub -> Hospital", 3, 5, 0.07, 210.0, 0.010),
        TransmissionLine("L09", "Central Sub -> Hospital", 4, 5, 0.09, 160.0, 0.013),
        TransmissionLine("L10", "Central Sub -> Downtown", 4, 6, 0.06, 220.0, 0.009),
        TransmissionLine("L11", "Central Sub -> Res. South", 4, 9, 0.10, 150.0, 0.015),
        TransmissionLine("L12", "Hospital -> Res. North", 5, 8, 0.09, 130.0, 0.014),
        TransmissionLine("L13", "Hospital -> Industrial", 5, 7, 0.08, 165.0, 0.012),
        TransmissionLine("L14", "Downtown -> Industrial", 6, 7, 0.07, 175.0, 0.011),
        TransmissionLine("L15", "Downtown -> Res. South", 6, 9, 0.08, 145.0, 0.012),
        TransmissionLine("L16", "Res. North -> Industrial", 8, 7, 0.10, 135.0, 0.015),
    ]

    return GridNetwork(
        name="10-Bus Regional Grid",
        description=(
            "Balanced regional transmission network with 3 primary power stations, "
            "1 gas peaker, 2 relay corridors, a critical hospital bus, and metro/industrial loads."
        ),
        buses=buses,
        generators=generators,
        lines=lines,
        slack_bus_id=0,
        base_mva=100.0,
    )


def build_6bus_teaching_grid() -> GridNetwork:
    """Compact 6-Bus grid ideal for verifying Linear Algebra matrices by hand."""
    buses = [
        Bus(0, "Gen Alpha", "slack", 15.0, 5.0, "Generation", 0.0, 2.0, False),
        Bus(1, "Gen Beta", "generator", 15.0, 5.0, "Generation", 2.0, 4.0, False),
        Bus(2, "Relay East", "interconnect", 20.0, 5.0, "Corridor", 2.5, 1.0, False),
        Bus(3, "Hospital Zone", "load", 75.0, 10.0, "Critical", 5.0, 3.8, True),
        Bus(4, "City Center", "load", 95.0, 6.5, "Metro", 5.5, 1.2, False),
        Bus(5, "Factory District", "load", 80.0, 3.0, "Industrial", 7.8, 2.5, False),
    ]

    generators = [
        Generator("G1", "Alpha Base Unit", 0, "Thermal", 20.0, 220.0, 175.0, 44.0),
        Generator("G2", "Beta Hydro Unit", 1, "Hydro", 10.0, 180.0, 125.0, 26.0),
    ]

    lines = [
        TransmissionLine("L01", "Alpha -> Beta", 0, 1, 0.10, 130.0, 0.015),
        TransmissionLine("L02", "Alpha -> Relay", 0, 2, 0.08, 160.0, 0.012),
        TransmissionLine("L03", "Beta -> Relay", 1, 2, 0.12, 110.0, 0.018),
        TransmissionLine("L04", "Beta -> Hospital", 1, 3, 0.09, 145.0, 0.013),
        TransmissionLine("L05", "Relay -> City", 2, 4, 0.08, 150.0, 0.012),
        TransmissionLine("L06", "Hospital -> City", 3, 4, 0.10, 115.0, 0.015),
        TransmissionLine("L07", "Hospital -> Factory", 3, 5, 0.11, 105.0, 0.016),
        TransmissionLine("L08", "City -> Factory", 4, 5, 0.09, 120.0, 0.014),
    ]

    return GridNetwork(
        name="6-Bus Compact Grid",
        description=(
            "Compact 6-bus, 8-line classroom network designed for clear inspection of "
            "incidence matrices, Laplacian eigenvalues, LU/Cholesky factors, and SVD."
        ),
        buses=buses,
        generators=generators,
        lines=lines,
        slack_bus_id=0,
        base_mva=100.0,
    )


def build_14bus_metro_ring() -> GridNetwork:
    """14-Bus Metro Ring inspired by classic transmission benchmark topology."""
    buses = [
        Bus(0, "Nuclear Core West", "slack", 30.0, 6.0, "Generation", 0.0, 4.0, False),
        Bus(1, "West CCGT Plant", "generator", 35.0, 5.0, "Generation", 2.0, 7.2, False),
        Bus(2, "River Hydro Dam", "generator", 25.0, 5.0, "Generation", 2.0, 0.8, False),
        Bus(3, "West Ring Sub", "interconnect", 40.0, 5.5, "Corridor", 4.6, 4.0, False),
        Bus(4, "North Park Solar", "generator", 20.0, 4.5, "Generation", 6.2, 8.0, False),
        Bus(5, "South Gate Sub", "interconnect", 45.0, 5.0, "Corridor", 6.2, 0.3, False),
        Bus(6, "Metro Hospital", "load", 95.0, 10.0, "Critical", 8.6, 5.6, True),
        Bus(7, "Financial Core", "load", 130.0, 8.0, "Metro", 8.6, 2.4, False),
        Bus(8, "Tech Campus", "load", 90.0, 6.5, "Commercial", 11.2, 7.4, False),
        Bus(9, "Airport Hub", "load", 105.0, 9.5, "Critical", 12.2, 4.2, True),
        Bus(10, "Port Logistics", "load", 110.0, 4.5, "Industrial", 11.8, 0.7, False),
        Bus(11, "East Peaker Plant", "generator", 25.0, 5.0, "Generation", 15.0, 6.2, False),
        Bus(12, "East Suburbs", "load", 85.0, 5.0, "Residential", 15.2, 3.1, False),
        Bus(13, "Outer Industrial", "load", 120.0, 3.0, "Industrial", 14.8, 0.4, False),
    ]

    generators = [
        Generator("G1", "Nuclear Core Unit", 0, "Nuclear", 60.0, 360.0, 300.0, 22.0),
        Generator("G2", "West CCGT Gas", 1, "Gas Peaker", 20.0, 240.0, 200.0, 52.0),
        Generator("G3", "River Hydro Turbines", 2, "Hydro", 25.0, 220.0, 185.0, 18.0),
        Generator("G4", "North Park Solar", 4, "Solar/Wind", 0.0, 180.0, 140.0, 10.0),
        Generator("G5", "East Peaker Unit", 11, "Gas Peaker", 0.0, 180.0, 130.0, 78.0),
    ]

    lines = [
        TransmissionLine("L01", "Nuclear -> West CCGT", 0, 1, 0.08, 220.0, 0.011),
        TransmissionLine("L02", "Nuclear -> River Hydro", 0, 2, 0.09, 200.0, 0.012),
        TransmissionLine("L03", "Nuclear -> West Ring", 0, 3, 0.07, 250.0, 0.010),
        TransmissionLine("L04", "West CCGT -> North Solar", 1, 4, 0.09, 175.0, 0.013),
        TransmissionLine("L05", "West CCGT -> West Ring", 1, 3, 0.08, 190.0, 0.012),
        TransmissionLine("L06", "River Hydro -> South Gate", 2, 5, 0.08, 200.0, 0.011),
        TransmissionLine("L07", "River Hydro -> West Ring", 2, 3, 0.09, 185.0, 0.013),
        TransmissionLine("L08", "West Ring -> Hospital", 3, 6, 0.07, 215.0, 0.010),
        TransmissionLine("L09", "West Ring -> Financial", 3, 7, 0.06, 230.0, 0.009),
        TransmissionLine("L10", "North Solar -> Hospital", 4, 6, 0.09, 165.0, 0.013),
        TransmissionLine("L11", "North Solar -> Tech", 4, 8, 0.10, 155.0, 0.014),
        TransmissionLine("L12", "South Gate -> Financial", 5, 7, 0.08, 195.0, 0.012),
        TransmissionLine("L13", "South Gate -> Port", 5, 10, 0.09, 175.0, 0.013),
        TransmissionLine("L14", "Hospital -> Tech", 6, 8, 0.09, 150.0, 0.013),
        TransmissionLine("L15", "Hospital -> Airport", 6, 9, 0.08, 175.0, 0.011),
        TransmissionLine("L16", "Financial -> Airport", 7, 9, 0.08, 180.0, 0.012),
        TransmissionLine("L17", "Financial -> Port", 7, 10, 0.09, 155.0, 0.013),
        TransmissionLine("L18", "Tech -> East Peaker", 8, 11, 0.10, 160.0, 0.014),
        TransmissionLine("L19", "Airport -> East Peaker", 9, 11, 0.09, 170.0, 0.012),
        TransmissionLine("L20", "Airport -> East Suburbs", 9, 12, 0.09, 155.0, 0.013),
        TransmissionLine("L21", "Port -> Outer Ind.", 10, 13, 0.08, 175.0, 0.012),
        TransmissionLine("L22", "East Peaker -> East Suburbs", 11, 12, 0.07, 190.0, 0.010),
        TransmissionLine("L23", "East Suburbs -> Outer Ind.", 12, 13, 0.10, 150.0, 0.014),
    ]

    return GridNetwork(
        name="14-Bus Metro Ring",
        description=(
            "High-capacity metropolitan ring grid with 5 diverse power stations, "
            "2 critical facilities (Hospital & Airport), and dense loop redundancy."
        ),
        buses=buses,
        generators=generators,
        lines=lines,
        slack_bus_id=0,
        base_mva=100.0,
    )


def get_grid_presets() -> Dict[str, GridNetwork]:
    """Return dictionary of available preset grid topologies."""
    return {
        "10-Bus Regional Grid": build_10bus_regional_grid(),
        "6-Bus Compact Grid": build_6bus_teaching_grid(),
        "14-Bus Metro Ring": build_14bus_metro_ring(),
    }


def get_hourly_load_multipliers() -> np.ndarray:
    """Realistic 24-hour regional demand multiplier curve (00:00 to 23:00)."""
    return np.array(
        [
            0.66, 0.62, 0.59, 0.58, 0.60, 0.67,
            0.78, 0.90, 0.98, 1.03, 1.07, 1.11,
            1.13, 1.15, 1.16, 1.14, 1.11, 1.17,
            1.24, 1.26, 1.19, 1.06, 0.89, 0.75,
        ],
        dtype=float,
    )


def get_zone_hourly_multiplier(zone: str, hour: int) -> float:
    """Zone-differentiated multiplier so buses behave realistically across 24 hours."""
    hour = int(hour) % 24
    base_curve = get_hourly_load_multipliers()
    base = float(base_curve[hour])

    # Small domain-specific shaping
    if zone == "Critical":
        # Hospitals stay steady around the clock
        return float(0.88 + 0.22 * (base - 0.58) / (1.26 - 0.58))
    if zone == "Industrial":
        # Peaks strongly during business daytime shifts
        shift = 0.14 if 8 <= hour <= 18 else -0.10
        return float(np.clip(base + shift, 0.50, 1.40))
    if zone == "Residential":
        # Peaks sharply in evening
        evening = 0.16 if 18 <= hour <= 22 else (-0.06 if 10 <= hour <= 15 else 0.0)
        return float(np.clip(base + evening, 0.50, 1.45))
    if zone == "Metro" or zone == "Commercial":
        day = 0.10 if 9 <= hour <= 19 else -0.05
        return float(np.clip(base + day, 0.52, 1.40))
    return base


def build_hourly_bus_demands(grid: GridNetwork, hour: int, extra_multiplier: float = 1.0) -> Dict[int, float]:
    """Compute realistic bus demands (MW) for a specific hour of day and global multiplier."""
    return {
        b.id: float(b.base_demand_mw * get_zone_hourly_multiplier(b.zone, hour) * extra_multiplier)
        for b in grid.buses
    }
