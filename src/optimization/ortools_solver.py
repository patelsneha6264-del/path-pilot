"""Baseline 2: Google OR-Tools CVRPTW solver using predicted travel times."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.models.fuel_cost import CostConfig, evaluate_solution
from src.optimization.common import OptimizationOutput

try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    HAS_ORTOOLS = True
except Exception:
    HAS_ORTOOLS = False


def solve_ortools_vrp(
    orders_df: pd.DataFrame,
    dist_km: np.ndarray,
    time_min: np.ndarray,
    num_vehicles: int,
    config: CostConfig,
    weights: dict[str, float] | None = None,
    ref_metrics: dict[str, float] | None = None,
    time_limit_sec: int = 5,
    method_label: str = "OR-Tools VRP (ML Times)",
) -> OptimizationOutput:
    """Solve Capacitated VRP with Time Windows & Shift Limits via Google OR-Tools.

    Arc cost blends travel time, distance, and approximate fuel/driver costs according
    to the user's multi-objective weights.
    """
    t0 = time.perf_counter()

    if not HAS_ORTOOLS:
        # Graceful fallback if OR-Tools is unavailable in the environment
        from src.optimization.naive_baseline import solve_naive_nearest_neighbor

        fb = solve_naive_nearest_neighbor(orders_df, dist_km, time_min, num_vehicles, config, weights)
        fb.method_name = f"{method_label} (fallback: OR-Tools missing)"
        return fb

    n = len(orders_df)
    demands = orders_df["demand"].to_numpy(dtype=int)
    tw_start = orders_df["tw_start_min"].to_numpy(dtype=int)
    tw_end = orders_df["tw_end_min"].to_numpy(dtype=int)
    svc = orders_df["service_time_min"].to_numpy(dtype=int)

    # Normalize multi-objective weights for blended integer arc cost
    w = weights or {"time": 0.30, "distance": 0.20, "fuel": 0.25, "cost": 0.25}
    w_sum = sum(w.values()) or 1.0
    wn = {k: v / w_sum for k, v in w.items()}

    # Approximate per-arc fuel & driver monetary cost for OR-Tools objective
    avg_dist = float(np.mean(dist_km[dist_km > 0])) if np.any(dist_km > 0) else 1.0
    avg_time = float(np.mean(time_min[time_min > 0])) if np.any(time_min > 0) else 1.0
    approx_fuel_l = dist_km / max(config.efficiency_km_per_l, 1.0)
    approx_cost = approx_fuel_l * config.fuel_price_per_l + (time_min / 60.0) * config.driver_wage_per_hr
    avg_cost = float(np.mean(approx_cost[approx_cost > 0])) if np.any(approx_cost > 0) else 1.0

    # Scaled integer cost matrix (scale 1000 for high resolution)
    blended_cost = (
        wn["time"] * (time_min / avg_time)
        + wn["distance"] * (dist_km / avg_dist)
        + wn["fuel"] * (approx_fuel_l / max(float(np.mean(approx_fuel_l[approx_fuel_l > 0])), 1e-4))
        + wn["cost"] * (approx_cost / avg_cost)
    )
    cost_int = np.rint(blended_cost * 1000.0).astype(int)
    time_int = np.rint(time_min * 10.0).astype(int)  # tenths of a minute

    manager = pywrapcp.RoutingIndexManager(n, num_vehicles, 0)
    routing = pywrapcp.RoutingModel(manager)

    def cost_cb(from_idx: int, to_idx: int) -> int:
        i = manager.IndexToNode(from_idx)
        j = manager.IndexToNode(to_idx)
        return int(cost_int[i, j])

    transit_cb_idx = routing.RegisterTransitCallback(cost_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

    # Fixed vehicle activation cost scaled to blended objective
    fixed_scaled = int(round(wn["cost"] * (config.fixed_cost_per_vehicle / max(avg_cost, 1.0)) * 450.0))
    routing.SetFixedCostOfAllVehicles(max(fixed_scaled, 50))

    # Capacity constraint
    def demand_cb(from_idx: int) -> int:
        node = manager.IndexToNode(from_idx)
        return int(demands[node])

    demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(
        demand_cb_idx,
        0,
        [int(config.vehicle_capacity)] * num_vehicles,
        True,
        "Capacity",
    )

    # Time windows + driver shift limit constraint
    def time_cb(from_idx: int, to_idx: int) -> int:
        i = manager.IndexToNode(from_idx)
        j = manager.IndexToNode(to_idx)
        return int(time_int[i, j] + svc[i] * 10)

    time_cb_idx = routing.RegisterTransitCallback(time_cb)
    shift_horizon = int(config.shift_limit_min * 10)
    routing.AddDimension(
        time_cb_idx,
        shift_horizon,  # max waiting slack
        shift_horizon,  # max shift duration
        True,
        "Time",
    )
    time_dim = routing.GetDimensionOrDie("Time")

    # Apply soft upper time-window penalties so hard-infeasible instances still yield clean solutions
    for node in range(1, n):
        idx = manager.NodeToIndex(node)
        time_dim.CumulVar(idx).SetRange(int(tw_start[node] * 10), shift_horizon)
        time_dim.SetCumulVarSoftUpperBound(idx, int(tw_end[node] * 10), 25)

    for v in range(num_vehicles):
        start_idx = routing.Start(v)
        time_dim.CumulVar(start_idx).SetRange(0, shift_horizon)
        end_idx = routing.End(v)
        time_dim.SetCumulVarSoftUpperBound(end_idx, shift_horizon, 40)

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.seconds = int(time_limit_sec)

    solution = routing.SolveWithParameters(search_params)

    routes: list[list[int]] = []
    if solution:
        for v in range(num_vehicles):
            idx = routing.Start(v)
            route: list[int] = []
            while not routing.IsEnd(idx):
                node = manager.IndexToNode(idx)
                if node != 0:
                    route.append(int(node))
                idx = solution.Value(routing.NextVar(idx))
            if route:
                routes.append(route)
        notes = "OR-Tools Guided Local Search with capacity, soft time windows & shift limits."
    else:
        # Relax time windows completely as fallback if instance is over-constrained
        from src.optimization.naive_baseline import solve_naive_nearest_neighbor

        fb = solve_naive_nearest_neighbor(orders_df, dist_km, time_min, num_vehicles, config, weights)
        routes = fb.routes
        notes = "Fallback to Naive NN (OR-Tools found instance infeasible under current constraints)."

    runtime = time.perf_counter() - t0
    metrics = evaluate_solution(
        routes=routes,
        orders_df=orders_df,
        dist_km=dist_km,
        time_min=time_min,
        config=config,
        weights=weights,
        ref_metrics=ref_metrics,
    )
    return OptimizationOutput(
        method_name=method_label,
        routes=routes,
        runtime_sec=round(runtime, 4),
        metrics=metrics,
        notes=notes,
    )
