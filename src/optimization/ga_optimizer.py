"""Proposed AI Optimizer: Hybrid Genetic Algorithm + 2-opt Local Search.

Directly optimizes the user-weighted multi-objective cost function:
    J = w1 * (time/ref) + w2 * (distance/ref) + w3 * (fuel/ref) + w4 * (cost/ref)
including load- and speed-dependent fuel consumption, capacity, delivery time windows,
driver shift limits, and vehicle activation fixed costs.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.models.fuel_cost import CostConfig, evaluate_solution, speed_efficiency_multiplier
from src.optimization.common import OptimizationOutput


def _precompute_base_fuel_matrix(
    dist_km: np.ndarray,
    time_min: np.ndarray,
    config: CostConfig,
) -> np.ndarray:
    """Precompute empty-vehicle fuel consumption (litres) per leg for fast fitness evaluation."""
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(time_min > 1e-3, (dist_km / np.maximum(time_min, 1e-3)) * 60.0, 35.0)
    spd_mult = speed_efficiency_multiplier(speed)
    base_fuel = (dist_km / max(config.efficiency_km_per_l, 1.0)) * spd_mult
    np.fill_diagonal(base_fuel, 0.0)
    return base_fuel


def _split_giant_tour(
    perm: list[int],
    demands: np.ndarray,
    tw_start: np.ndarray,
    tw_end: np.ndarray,
    svc: np.ndarray,
    time_min: np.ndarray,
    num_vehicles: int,
    capacity: float,
    shift_limit: float,
) -> list[list[int]]:
    """Decode a giant-tour permutation into feasible vehicle routes."""
    routes: list[list[int]] = []
    current_route: list[int] = []
    load = 0.0
    elapsed = 0.0
    prev = 0

    for node in perm:
        d = demands[node]
        t_to = time_min[prev, node]
        t_back = time_min[node, 0]
        arr = elapsed + t_to
        wait = max(0.0, tw_start[node] - arr)
        finish_and_back = arr + wait + svc[node] + t_back

        exceeds_cap = (load + d > capacity) and len(current_route) > 0
        exceeds_shift = (finish_and_back > shift_limit) and len(current_route) > 0
        # Soft split if arriving way too late on this route while vehicles remain
        very_late = (arr > tw_end[node] + 35.0) and (len(current_route) >= 2)

        if (exceeds_cap or exceeds_shift or very_late) and (len(routes) + 1 < num_vehicles):
            routes.append(current_route)
            current_route = [node]
            load = d
            t0 = time_min[0, node]
            w0 = max(0.0, tw_start[node] - t0)
            elapsed = t0 + w0 + svc[node]
            prev = node
        else:
            current_route.append(node)
            load += d
            elapsed = arr + wait + svc[node]
            prev = node

    if current_route:
        routes.append(current_route)
    return routes


def _fast_fitness(
    routes: list[list[int]],
    dist_km: np.ndarray,
    time_min: np.ndarray,
    base_fuel: np.ndarray,
    demands: np.ndarray,
    tw_start: np.ndarray,
    tw_end: np.ndarray,
    svc: np.ndarray,
    config: CostConfig,
    wn: dict[str, float],
    ref: dict[str, float],
) -> float:
    """Fast vectorized-style multi-objective fitness with constraint penalties."""
    total_dist = 0.0
    total_travel = 0.0
    total_fuel = 0.0
    total_time = 0.0
    late_min = 0.0
    overtime_min = 0.0
    cap_viol = 0.0

    cap = config.vehicle_capacity
    load_pen = config.load_penalty_factor
    shift = config.shift_limit_min

    for route in routes:
        if not route:
            continue
        rem_load = sum(demands[s] for s in route)
        if rem_load > cap:
            cap_viol += rem_load - cap
        prev = 0
        t_cur = 0.0

        for node in route:
            d = dist_km[prev, node]
            t = time_min[prev, node]
            load_ratio = rem_load / cap
            if load_ratio > 1.5:
                load_ratio = 1.5
            total_dist += d
            total_travel += t
            total_fuel += base_fuel[prev, node] * (1.0 + load_pen * load_ratio)

            arr = t_cur + t
            if arr < tw_start[node]:
                arr = tw_start[node]
            elif arr > tw_end[node]:
                late_min += arr - tw_end[node]
            t_cur = arr + svc[node]
            rem_load -= demands[node]
            prev = node

        total_dist += dist_km[prev, 0]
        total_travel += time_min[prev, 0]
        total_fuel += base_fuel[prev, 0]
        t_end = t_cur + time_min[prev, 0]
        total_time += t_end
        if t_end > shift:
            overtime_min += t_end - shift

    fuel_cost = total_fuel * config.fuel_price_per_l
    driver_cost = (total_time / 60.0) * config.driver_wage_per_hr
    fixed_cost = len(routes) * config.fixed_cost_per_vehicle
    total_cost = fuel_cost + driver_cost + fixed_cost

    obj = (
        wn["time"] * (total_travel / ref["total_travel_time_min"])
        + wn["distance"] * (total_dist / ref["total_distance_km"])
        + wn["fuel"] * (total_fuel / ref["total_fuel_l"])
        + wn["cost"] * (total_cost / ref["total_cost"])
    )

    # Smooth constraint penalties (keep feasibility dominant without killing exploration)
    penalty = 0.0022 * late_min + 0.012 * overtime_min + 0.045 * cap_viol
    return obj + penalty


def _order_crossover(p1: list[int], p2: list[int], rng: np.random.Generator) -> list[int]:
    """Order Crossover (OX) preserving relative stop ordering."""
    size = len(p1)
    if size < 3:
        return list(p1)
    a, b = sorted(rng.choice(size, size=2, replace=False))
    child = [-1] * size
    child[a:b] = p1[a:b]
    taken = set(child[a:b])
    fill = [g for g in p2 if g not in taken]
    pos = 0
    for i in range(size):
        if child[i] == -1:
            child[i] = fill[pos]
            pos += 1
    return child


def _mutate(perm: list[int], rng: np.random.Generator, rate: float = 0.25) -> list[int]:
    """Apply swap, inversion, or relocate mutation."""
    ind = list(perm)
    size = len(ind)
    if size < 3 or rng.random() > rate:
        return ind
    op = rng.integers(0, 3)
    i, j = sorted(rng.choice(size, size=2, replace=False))
    if op == 0:
        ind[i], ind[j] = ind[j], ind[i]
    elif op == 1:
        ind[i : j + 1] = reversed(ind[i : j + 1])
    else:
        gene = ind.pop(j)
        ind.insert(i, gene)
    return ind


def _two_opt_route(
    route: list[int],
    dist_km: np.ndarray,
    time_min: np.ndarray,
    base_fuel: np.ndarray,
    demands: np.ndarray,
    tw_start: np.ndarray,
    tw_end: np.ndarray,
    svc: np.ndarray,
    config: CostConfig,
    wn: dict[str, float],
    ref: dict[str, float],
    max_iters: int = 2,
) -> list[int]:
    """Intra-route 2-opt local search directly minimizing multi-objective fitness."""
    best = list(route)
    if len(best) < 3:
        return best
    best_score = _fast_fitness([best], dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref)

    for _ in range(max_iters):
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                sc = _fast_fitness([cand], dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref)
                if sc + 1e-6 < best_score:
                    best = cand
                    best_score = sc
                    improved = True
        if not improved:
            break
    return best


def _local_search_routes(
    routes: list[list[int]],
    dist_km: np.ndarray,
    time_min: np.ndarray,
    base_fuel: np.ndarray,
    demands: np.ndarray,
    tw_start: np.ndarray,
    tw_end: np.ndarray,
    svc: np.ndarray,
    config: CostConfig,
    wn: dict[str, float],
    ref: dict[str, float],
) -> list[list[int]]:
    """Apply intra-route 2-opt plus inter-route single-stop relocate polishing."""
    best_routes = [
        _two_opt_route(r, dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref, max_iters=3)
        for r in routes
        if r
    ]
    best_score = _fast_fitness(best_routes, dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref)

    # Inter-route relocate pass (limited iterations for snappy dashboard UX)
    for _ in range(2):
        improved = False
        for r_idx in range(len(best_routes)):
            for s_idx in range(len(best_routes[r_idx])):
                if r_idx >= len(best_routes) or s_idx >= len(best_routes[r_idx]):
                    continue
                stop = best_routes[r_idx][s_idx]
                for t_idx in range(len(best_routes)):
                    if t_idx == r_idx:
                        continue
                    # Quick capacity check
                    if sum(demands[x] for x in best_routes[t_idx]) + demands[stop] > config.vehicle_capacity:
                        continue
                    # Try best insertion slot in target route
                    for ins in range(len(best_routes[t_idx]) + 1):
                        cand_routes = [list(r) for r in best_routes]
                        cand_routes[r_idx].pop(s_idx)
                        cand_routes[t_idx].insert(ins, stop)
                        cand_routes = [r for r in cand_routes if r]
                        sc = _fast_fitness(cand_routes, dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref)
                        if sc + 1e-5 < best_score:
                            best_routes = cand_routes
                            best_score = sc
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break

    return best_routes


def _build_seed_permutations(
    orders_df: pd.DataFrame,
    dist_km: np.ndarray,
    time_min: np.ndarray,
    seed_routes: list[list[int]] | None = None,
) -> list[list[int]]:
    """Create smart initial chromosomes (polar sweep, due-time, nearest-neighbor, optional warm seed)."""
    n = len(orders_df)
    nodes = list(range(1, n))
    seeds: list[list[int]] = []

    if seed_routes:
        flat = [s for r in seed_routes for s in r]
        if len(flat) == n - 1:
            seeds.append(flat)

    # 1. Nearest-neighbor giant tour
    unvis = set(nodes)
    cur = 0
    nn_tour = []
    while unvis:
        nxt = min(unvis, key=lambda s: dist_km[cur, s])
        nn_tour.append(nxt)
        unvis.remove(nxt)
        cur = nxt
    seeds.append(nn_tour)

    # 2. Polar angle sweep around depot
    dlat = orders_df["lat"].to_numpy() - orders_df.loc[0, "lat"]
    dlon = orders_df["lon"].to_numpy() - orders_df.loc[0, "lon"]
    angles = np.arctan2(dlat, dlon)
    seeds.append(sorted(nodes, key=lambda s: angles[s]))

    # 3. Earliest due time (tw_end) ordering
    tw_end = orders_df["tw_end_min"].to_numpy()
    seeds.append(sorted(nodes, key=lambda s: (tw_end[s], time_min[0, s])))

    return seeds


def solve_hybrid_ga(
    orders_df: pd.DataFrame,
    dist_km: np.ndarray,
    time_min: np.ndarray,
    num_vehicles: int,
    config: CostConfig,
    weights: dict[str, float] | None = None,
    ref_metrics: dict[str, float] | None = None,
    pop_size: int = 48,
    generations: int = 75,
    mutation_rate: float = 0.28,
    seed: int = 42,
    warm_seed_routes: list[list[int]] | None = None,
) -> OptimizationOutput:
    """Solve multi-objective CVRPTW using Hybrid Genetic Algorithm + 2-opt/relocate."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    n = len(orders_df)
    demands = orders_df["demand"].to_numpy(dtype=np.float64)
    tw_start = orders_df["tw_start_min"].to_numpy(dtype=np.float64)
    tw_end = orders_df["tw_end_min"].to_numpy(dtype=np.float64)
    svc = orders_df["service_time_min"].to_numpy(dtype=np.float64)
    base_fuel = _precompute_base_fuel_matrix(dist_km, time_min, config)

    w = weights or {"time": 0.30, "distance": 0.20, "fuel": 0.25, "cost": 0.25}
    w_sum = sum(w.values()) or 1.0
    wn = {k: v / w_sum for k, v in w.items()}

    if ref_metrics is None:
        # Use NN seed for stable normalization scale
        nn_tour = _build_seed_permutations(orders_df, dist_km, time_min)[0]
        nn_routes = _split_giant_tour(
            nn_tour, demands, tw_start, tw_end, svc, time_min, num_vehicles, config.vehicle_capacity, config.shift_limit_min
        )
        ref_eval = evaluate_solution(nn_routes, orders_df, dist_km, time_min, config, weights)
        ref = {
            "total_travel_time_min": max(ref_eval["total_travel_time_min"], 1.0),
            "total_distance_km": max(ref_eval["total_distance_km"], 1.0),
            "total_fuel_l": max(ref_eval["total_fuel_l"], 0.1),
            "total_cost": max(ref_eval["total_cost"], 1.0),
        }
    else:
        ref = {
            "total_travel_time_min": max(ref_metrics["total_travel_time_min"], 1.0),
            "total_distance_km": max(ref_metrics["total_distance_km"], 1.0),
            "total_fuel_l": max(ref_metrics["total_fuel_l"], 0.1),
            "total_cost": max(ref_metrics["total_cost"], 1.0),
        }

    # Initialize population with heuristic seeds + random permutations
    base_nodes = np.arange(1, n)
    population = _build_seed_permutations(orders_df, dist_km, time_min, warm_seed_routes)
    while len(population) < pop_size:
        population.append(rng.permutation(base_nodes).tolist())

    def eval_perm(perm: list[int]) -> tuple[float, list[list[int]]]:
        r = _split_giant_tour(
            perm, demands, tw_start, tw_end, svc, time_min, num_vehicles, config.vehicle_capacity, config.shift_limit_min
        )
        fit = _fast_fitness(r, dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref)
        return fit, r

    scored = [eval_perm(p) for p in population]
    fitnesses = [s[0] for s in scored]
    best_idx = int(np.argmin(fitnesses))
    best_fit = fitnesses[best_idx]
    best_perm = list(population[best_idx])
    best_routes = scored[best_idx][1]
    convergence: list[float] = [round(best_fit, 4)]

    elite_count = max(2, pop_size // 10)
    tournament_k = 3

    for gen in range(generations):
        order = np.argsort(fitnesses)
        new_pop: list[list[int]] = [list(population[i]) for i in order[:elite_count]]

        # Periodically apply 2-opt polishing to top elite chromosome
        if gen % 12 == 0 and gen > 0:
            elite_routes = _split_giant_tour(
                new_pop[0], demands, tw_start, tw_end, svc, time_min, num_vehicles, config.vehicle_capacity, config.shift_limit_min
            )
            polished = [
                _two_opt_route(r, dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref, max_iters=1)
                for r in elite_routes
            ]
            flat = [s for r in polished for s in r]
            if len(flat) == n - 1:
                new_pop[0] = flat

        while len(new_pop) < pop_size:
            t1 = rng.choice(pop_size, size=tournament_k, replace=False)
            t2 = rng.choice(pop_size, size=tournament_k, replace=False)
            p1 = population[int(t1[np.argmin([fitnesses[i] for i in t1])])]
            p2 = population[int(t2[np.argmin([fitnesses[i] for i in t2])])]
            child = _order_crossover(p1, p2, rng)
            child = _mutate(child, rng, rate=mutation_rate)
            new_pop.append(child)

        population = new_pop
        scored = [eval_perm(p) for p in population]
        fitnesses = [s[0] for s in scored]
        gen_best = int(np.argmin(fitnesses))
        if fitnesses[gen_best] < best_fit:
            best_fit = fitnesses[gen_best]
            best_perm = list(population[gen_best])
            best_routes = scored[gen_best][1]
        convergence.append(round(best_fit, 4))

    # Final polishing pass with 2-opt + inter-route relocate
    polished_routes = _local_search_routes(
        best_routes, dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref
    )
    final_fit = _fast_fitness(
        polished_routes, dist_km, time_min, base_fuel, demands, tw_start, tw_end, svc, config, wn, ref
    )
    if final_fit <= best_fit:
        best_routes = polished_routes
        convergence.append(round(final_fit, 4))

    runtime = time.perf_counter() - t0
    metrics = evaluate_solution(
        routes=best_routes,
        orders_df=orders_df,
        dist_km=dist_km,
        time_min=time_min,
        config=config,
        weights=weights,
        ref_metrics=ref,
    )
    return OptimizationOutput(
        method_name="Hybrid GA + 2-opt (Proposed AI)",
        routes=best_routes,
        runtime_sec=round(runtime, 4),
        metrics=metrics,
        convergence_history=convergence,
        notes=(
            f"Multi-objective GA ({pop_size} pop x {generations} gens) with Order Crossover, "
            "2-opt intra-route & inter-route relocate local search."
        ),
    )
