"""Ablation study: With vs. Without ML travel-time prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.fuel_cost import CostConfig, evaluate_solution
from src.optimization.ortools_solver import solve_ortools_vrp


def run_ml_ablation(
    orders_df: pd.DataFrame,
    dist_km: np.ndarray,
    freeflow_time_min: np.ndarray,
    predicted_time_min: np.ndarray,
    realized_time_min: np.ndarray,
    num_vehicles: int,
    config: CostConfig,
    weights: dict[str, float] | None = None,
    ref_metrics: dict[str, float] | None = None,
    time_limit_sec: int = 3,
) -> pd.DataFrame:
    """Compare planning with static free-flow times vs ML-predicted times.

    Both resulting route plans are evaluated against the *realized* rush-hour/weather
    travel times to measure real-world ETA error, late deliveries, fuel, and cost.
    """
    # Plan A: Without ML (uses naive static free-flow travel times)
    plan_no_ml = solve_ortools_vrp(
        orders_df=orders_df,
        dist_km=dist_km,
        time_min=freeflow_time_min,
        num_vehicles=num_vehicles,
        config=config,
        weights=weights,
        ref_metrics=ref_metrics,
        time_limit_sec=time_limit_sec,
        method_label="OR-Tools (Without ML)",
    )
    eval_no_ml_real = evaluate_solution(
        plan_no_ml.routes, orders_df, dist_km, realized_time_min, config, weights, ref_metrics
    )
    eta_error_no_ml = abs(
        eval_no_ml_real["total_travel_time_min"] - plan_no_ml.metrics["total_travel_time_min"]
    )
    eta_err_pct_no_ml = (eta_error_no_ml / max(eval_no_ml_real["total_travel_time_min"], 1.0)) * 100.0

    # Plan B: With ML travel-time prediction
    plan_with_ml = solve_ortools_vrp(
        orders_df=orders_df,
        dist_km=dist_km,
        time_min=predicted_time_min,
        num_vehicles=num_vehicles,
        config=config,
        weights=weights,
        ref_metrics=ref_metrics,
        time_limit_sec=time_limit_sec,
        method_label="OR-Tools (With ML)",
    )
    eval_with_ml_real = evaluate_solution(
        plan_with_ml.routes, orders_df, dist_km, realized_time_min, config, weights, ref_metrics
    )
    eta_error_with_ml = abs(
        eval_with_ml_real["total_travel_time_min"] - plan_with_ml.metrics["total_travel_time_min"]
    )
    eta_err_pct_with_ml = (eta_error_with_ml / max(eval_with_ml_real["total_travel_time_min"], 1.0)) * 100.0

    rows = [
        {
            "Configuration": "Without ML (Static Free-Flow)",
            "Planned Time (min)": plan_no_ml.metrics["total_travel_time_min"],
            "Actual Traffic Time (min)": eval_no_ml_real["total_travel_time_min"],
            "ETA Error (min)": round(eta_error_no_ml, 1),
            "ETA Error (%)": round(eta_err_pct_no_ml, 1),
            "Distance (km)": eval_no_ml_real["total_distance_km"],
            "Fuel (L)": eval_no_ml_real["total_fuel_l"],
            "Total Cost": eval_no_ml_real["total_cost"],
            "Late Stops": eval_no_ml_real["late_stops"],
            "On-Time (%)": eval_no_ml_real["on_time_pct"],
            "Late Minutes": eval_no_ml_real["late_minutes"],
        },
        {
            "Configuration": "With ML (XGBoost Traffic Prediction)",
            "Planned Time (min)": plan_with_ml.metrics["total_travel_time_min"],
            "Actual Traffic Time (min)": eval_with_ml_real["total_travel_time_min"],
            "ETA Error (min)": round(eta_error_with_ml, 1),
            "ETA Error (%)": round(eta_err_pct_with_ml, 1),
            "Distance (km)": eval_with_ml_real["total_distance_km"],
            "Fuel (L)": eval_with_ml_real["total_fuel_l"],
            "Total Cost": eval_with_ml_real["total_cost"],
            "Late Stops": eval_with_ml_real["late_stops"],
            "On-Time (%)": eval_with_ml_real["on_time_pct"],
            "Late Minutes": eval_with_ml_real["late_minutes"],
        },
    ]
    return pd.DataFrame(rows)
