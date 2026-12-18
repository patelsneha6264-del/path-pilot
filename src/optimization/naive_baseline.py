"""Baseline 1: Naive Nearest-Neighbor VRP heuristic (distance-only, greedy)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.models.fuel_cost import CostConfig, evaluate_solution
from src.optimization.common import OptimizationOutput


def solve_naive_nearest_neighbor(
    orders_df: pd.DataFrame,
    dist_km: np.ndarray,
    time_min: np.ndarray,
    num_vehicles: int,
    config: CostConfig,
    weights: dict[str, float] | None = None,
) -> OptimizationOutput:
    """Construct routes greedily by picking the closest unvisited feasible stop.

    No lookahead, no time-window optimization, no load-aware fuel optimization.
    Serves as Baseline 1 for % improvement reporting.
    """
    t0 = time.perf_counter()
    n = len(orders_df)
    demands = orders_df["demand"].to_numpy(dtype=np.float64)
    svc = orders_df["service_time_min"].to_numpy(dtype=np.float64)

    unvisited = set(range(1, n))
    routes: list[list[int]] = []

    for v in range(num_vehicles):
        if not unvisited:
            break
        route: list[int] = []
        current = 0
        load = 0.0
        elapsed = 0.0

        while unvisited:
            # Find nearest stop fitting capacity and shift limit
            candidates = [
                s
                for s in unvisited
                if (load + demands[s] <= config.vehicle_capacity)
                and (elapsed + time_min[current, s] + svc[s] + time_min[s, 0] <= config.shift_limit_min)
            ]
            if not candidates:
                # If last vehicle still has unvisited nodes, force assignment (tracks violation honestly)
                if v == num_vehicles - 1:
                    candidates = list(unvisited)
                else:
                    break

            next_stop = min(candidates, key=lambda s: dist_km[current, s])
            route.append(next_stop)
            unvisited.remove(next_stop)
            elapsed += float(time_min[current, next_stop] + svc[next_stop])
            load += float(demands[next_stop])
            current = next_stop

        if route:
            routes.append(route)

    # Safety: assign any stragglers to the route with smallest load
    if unvisited:
        if not routes:
            routes = [list(unvisited)]
        else:
            for s in list(unvisited):
                idx = min(range(len(routes)), key=lambda i: sum(demands[x] for x in routes[i]))
                routes[idx].append(s)

    runtime = time.perf_counter() - t0
    metrics = evaluate_solution(
        routes=routes,
        orders_df=orders_df,
        dist_km=dist_km,
        time_min=time_min,
        config=config,
        weights=weights,
    )
    return OptimizationOutput(
        method_name="Naive Nearest-Neighbor",
        routes=routes,
        runtime_sec=round(runtime, 4),
        metrics=metrics,
        notes="Greedy nearest-neighbor baseline ignoring time windows & fuel load penalty.",
    )
