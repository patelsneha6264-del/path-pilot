"""Physics-inspired fuel consumption, CO2 emissions, and delivery cost models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from config.settings import (
    DEFAULT_CO2_PER_L,
    DEFAULT_DRIVER_WAGE_PER_HR,
    DEFAULT_FIXED_COST_PER_VEHICLE,
    DEFAULT_FUEL_PRICE_PER_L,
    DEFAULT_LOAD_PENALTY,
    DEFAULT_VEHICLE_EFFICIENCY,
)


@dataclass
class CostConfig:
    """Fleet fuel and monetary cost parameters."""

    efficiency_km_per_l: float = DEFAULT_VEHICLE_EFFICIENCY
    load_penalty_factor: float = DEFAULT_LOAD_PENALTY
    co2_kg_per_l: float = DEFAULT_CO2_PER_L
    fuel_price_per_l: float = DEFAULT_FUEL_PRICE_PER_L
    driver_wage_per_hr: float = DEFAULT_DRIVER_WAGE_PER_HR
    fixed_cost_per_vehicle: float = DEFAULT_FIXED_COST_PER_VEHICLE
    vehicle_capacity: float = 120.0
    shift_limit_min: float = 480.0
    currency_symbol: str = "₹"


def speed_efficiency_multiplier(speed_kmph: float | np.ndarray) -> float | np.ndarray:
    """Return fuel-consumption multiplier based on average travel speed.

    - Optimal efficiency (~1.00x) occurs between 42 and 58 km/h.
    - Stop-and-go congestion (< 25 km/h) increases fuel burn substantially.
    - High speeds (> 65 km/h) incur mild aerodynamic drag penalty.
    """
    v = np.clip(np.asarray(speed_kmph, dtype=np.float64), 5.0, 110.0)
    low_penalty = np.where(v < 42.0, ((42.0 - v) / 42.0) ** 1.35 * 0.62, 0.0)
    high_penalty = np.where(v > 58.0, ((v - 58.0) / 52.0) ** 1.5 * 0.35, 0.0)
    mult = 1.0 + low_penalty + high_penalty
    return float(mult) if np.ndim(speed_kmph) == 0 else mult


def estimate_leg_fuel(
    distance_km: float,
    travel_time_min: float,
    current_load: float,
    config: CostConfig,
) -> float:
    """Estimate litres of fuel consumed on a single road leg."""
    if distance_km <= 0.0:
        return 0.0
    avg_speed = (distance_km / max(travel_time_min, 1e-3)) * 60.0
    base_litres = distance_km / max(config.efficiency_km_per_l, 1.0)
    load_ratio = np.clip(current_load / max(config.vehicle_capacity, 1.0), 0.0, 1.5)
    load_mult = 1.0 + config.load_penalty_factor * load_ratio
    spd_mult = float(speed_efficiency_multiplier(avg_speed))
    return float(base_litres * load_mult * spd_mult)


def evaluate_route_detailed(
    route_stops: Sequence[int],
    dist_km: np.ndarray,
    time_min: np.ndarray,
    demands: np.ndarray,
    tw_start: np.ndarray,
    tw_end: np.ndarray,
    service_time: np.ndarray,
    config: CostConfig,
    vehicle_id: int = 1,
) -> dict:
    """Evaluate a single vehicle route starting and ending at depot (index 0)."""
    if not route_stops:
        return {
            "vehicle_id": vehicle_id,
            "stops": [],
            "distance_km": 0.0,
            "travel_time_min": 0.0,
            "total_time_min": 0.0,
            "service_time_min": 0.0,
            "wait_time_min": 0.0,
            "fuel_l": 0.0,
            "co2_kg": 0.0,
            "fuel_cost": 0.0,
            "driver_cost": 0.0,
            "fixed_cost": 0.0,
            "total_cost": 0.0,
            "load": 0.0,
            "utilization_pct": 0.0,
            "late_stops": 0,
            "late_minutes": 0.0,
            "overtime_minutes": 0.0,
            "capacity_violation": 0.0,
            "timeline": [],
        }

    initial_load = float(sum(demands[s] for s in route_stops))
    remaining_load = initial_load
    current_node = 0
    current_time = 0.0

    total_dist = 0.0
    total_travel = 0.0
    total_service = 0.0
    total_wait = 0.0
    total_fuel = 0.0
    late_stops = 0
    late_minutes = 0.0
    timeline: list[dict] = []

    for node in route_stops:
        d = float(dist_km[current_node, node])
        t = float(time_min[current_node, node])
        f = estimate_leg_fuel(d, t, remaining_load, config)

        total_dist += d
        total_travel += t
        total_fuel += f
        arrival = current_time + t

        wait = max(0.0, float(tw_start[node]) - arrival)
        start_service = arrival + wait
        late = max(0.0, start_service - float(tw_end[node]))
        if late > 0.5:
            late_stops += 1
            late_minutes += late

        svc = float(service_time[node])
        total_wait += wait
        total_service += svc
        remaining_load = max(0.0, remaining_load - float(demands[node]))

        timeline.append(
            {
                "node_idx": int(node),
                "arrival_min": round(arrival, 1),
                "service_start_min": round(start_service, 1),
                "wait_min": round(wait, 1),
                "late_min": round(late, 1),
                "on_time": late <= 0.5,
                "load_after": round(remaining_load, 1),
                "leg_dist_km": round(d, 2),
                "leg_time_min": round(t, 1),
                "leg_fuel_l": round(f, 3),
            }
        )

        current_time = start_service + svc
        current_node = node

    # Return leg to depot (empty vehicle load)
    d_back = float(dist_km[current_node, 0])
    t_back = float(time_min[current_node, 0])
    f_back = estimate_leg_fuel(d_back, t_back, 0.0, config)
    total_dist += d_back
    total_travel += t_back
    total_fuel += f_back
    total_time = current_time + t_back

    overtime = max(0.0, total_time - config.shift_limit_min)
    cap_violation = max(0.0, initial_load - config.vehicle_capacity)

    fuel_cost = total_fuel * config.fuel_price_per_l
    driver_cost = (total_time / 60.0) * config.driver_wage_per_hr
    fixed_cost = config.fixed_cost_per_vehicle
    total_cost = fuel_cost + driver_cost + fixed_cost

    return {
        "vehicle_id": vehicle_id,
        "stops": [int(s) for s in route_stops],
        "distance_km": round(total_dist, 3),
        "travel_time_min": round(total_travel, 2),
        "total_time_min": round(total_time, 2),
        "service_time_min": round(total_service, 2),
        "wait_time_min": round(total_wait, 2),
        "fuel_l": round(total_fuel, 3),
        "co2_kg": round(total_fuel * config.co2_kg_per_l, 3),
        "fuel_cost": round(fuel_cost, 2),
        "driver_cost": round(driver_cost, 2),
        "fixed_cost": round(fixed_cost, 2),
        "total_cost": round(total_cost, 2),
        "load": round(initial_load, 1),
        "utilization_pct": round((initial_load / max(config.vehicle_capacity, 1.0)) * 100.0, 1),
        "late_stops": int(late_stops),
        "late_minutes": round(late_minutes, 1),
        "overtime_minutes": round(overtime, 1),
        "capacity_violation": round(cap_violation, 1),
        "timeline": timeline,
    }


def evaluate_solution(
    routes: Sequence[Sequence[int]],
    orders_df: pd.DataFrame,
    dist_km: np.ndarray,
    time_min: np.ndarray,
    config: CostConfig,
    weights: dict[str, float] | None = None,
    ref_metrics: dict[str, float] | None = None,
) -> dict:
    """Evaluate a complete multi-vehicle VRP solution on all KPIs and objective score."""
    demands = orders_df["demand"].to_numpy(dtype=np.float64)
    tw_start = orders_df["tw_start_min"].to_numpy(dtype=np.float64)
    tw_end = orders_df["tw_end_min"].to_numpy(dtype=np.float64)
    service_time = orders_df["service_time_min"].to_numpy(dtype=np.float64)

    active_routes = [r for r in routes if len(r) > 0]
    route_details = [
        evaluate_route_detailed(
            r, dist_km, time_min, demands, tw_start, tw_end, service_time, config, vehicle_id=idx + 1
        )
        for idx, r in enumerate(active_routes)
    ]

    total_dist = sum(r["distance_km"] for r in route_details)
    total_travel_time = sum(r["travel_time_min"] for r in route_details)
    total_time = sum(r["total_time_min"] for r in route_details)
    total_fuel = sum(r["fuel_l"] for r in route_details)
    total_co2 = sum(r["co2_kg"] for r in route_details)
    fuel_cost = sum(r["fuel_cost"] for r in route_details)
    driver_cost = sum(r["driver_cost"] for r in route_details)
    fixed_cost = sum(r["fixed_cost"] for r in route_details)
    total_cost = fuel_cost + driver_cost + fixed_cost
    late_stops = sum(r["late_stops"] for r in route_details)
    late_minutes = sum(r["late_minutes"] for r in route_details)
    overtime_min = sum(r["overtime_minutes"] for r in route_details)
    cap_violation = sum(r["capacity_violation"] for r in route_details)

    stops_served = sum(len(r["stops"]) for r in route_details)
    total_stops = max(len(orders_df) - 1, 1)
    on_time_pct = ((stops_served - late_stops) / total_stops) * 100.0
    avg_util = (
        float(np.mean([r["utilization_pct"] for r in route_details])) if route_details else 0.0
    )

    # Normalized multi-objective weighted score (lower is better)
    w = weights or {"time": 0.30, "distance": 0.20, "fuel": 0.25, "cost": 0.25}
    w_sum = sum(w.values()) or 1.0
    wn = {k: v / w_sum for k, v in w.items()}

    ref = ref_metrics or {
        "total_travel_time_min": max(total_travel_time, 1.0),
        "total_distance_km": max(total_dist, 1.0),
        "total_fuel_l": max(total_fuel, 0.1),
        "total_cost": max(total_cost, 1.0),
    }

    objective_score = (
        wn.get("time", 0.25) * (total_travel_time / max(ref["total_travel_time_min"], 1e-3))
        + wn.get("distance", 0.25) * (total_dist / max(ref["total_distance_km"], 1e-3))
        + wn.get("fuel", 0.25) * (total_fuel / max(ref["total_fuel_l"], 1e-3))
        + wn.get("cost", 0.25) * (total_cost / max(ref["total_cost"], 1e-3))
    )

    return {
        "vehicles_used": len(route_details),
        "stops_served": stops_served,
        "total_distance_km": round(total_dist, 2),
        "total_travel_time_min": round(total_travel_time, 1),
        "total_time_min": round(total_time, 1),
        "total_fuel_l": round(total_fuel, 2),
        "total_co2_kg": round(total_co2, 2),
        "fuel_cost": round(fuel_cost, 2),
        "driver_cost": round(driver_cost, 2),
        "fixed_cost": round(fixed_cost, 2),
        "total_cost": round(total_cost, 2),
        "late_stops": int(late_stops),
        "late_minutes": round(late_minutes, 1),
        "on_time_pct": round(on_time_pct, 1),
        "overtime_minutes": round(overtime_min, 1),
        "capacity_violation": round(cap_violation, 1),
        "avg_utilization_pct": round(avg_util, 1),
        "objective_score": round(float(objective_score), 4),
        "routes": route_details,
    }
