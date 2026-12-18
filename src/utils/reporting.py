"""Helpers for building comparison tables and downloadable route exports."""

from __future__ import annotations

import pandas as pd

from src.optimization.common import OptimizationOutput
from src.utils.geo import format_minutes_to_hhmm


def build_comparison_table(results: list[OptimizationOutput]) -> pd.DataFrame:
    """Build evaluation table with % improvement over the Naive Nearest-Neighbor baseline."""
    base = results[0].metrics
    base_dist = max(base["total_distance_km"], 1e-3)
    base_time = max(base["total_travel_time_min"], 1e-3)
    base_fuel = max(base["total_fuel_l"], 1e-3)
    base_cost = max(base["total_cost"], 1e-3)

    rows = []
    for res in results:
        m = res.metrics
        rows.append(
            {
                "Method": res.method_name,
                "Vehicles Used": m["vehicles_used"],
                "Distance (km)": m["total_distance_km"],
                "Travel Time (min)": m["total_travel_time_min"],
                "Fuel (L)": m["total_fuel_l"],
                "CO2 (kg)": m["total_co2_kg"],
                "Fuel Cost": m["fuel_cost"],
                "Driver Cost": m["driver_cost"],
                "Fixed Cost": m["fixed_cost"],
                "Total Cost": m["total_cost"],
                "On-Time (%)": m["on_time_pct"],
                "Late Stops": m["late_stops"],
                "Avg Load (%)": m["avg_utilization_pct"],
                "Obj. Score": m["objective_score"],
                "Runtime (s)": res.runtime_sec,
                "Dist Impr. (%)": round((base_dist - m["total_distance_km"]) / base_dist * 100.0, 1),
                "Time Impr. (%)": round((base_time - m["total_travel_time_min"]) / base_time * 100.0, 1),
                "Fuel Impr. (%)": round((base_fuel - m["total_fuel_l"]) / base_fuel * 100.0, 1),
                "Cost Impr. (%)": round((base_cost - m["total_cost"]) / base_cost * 100.0, 1),
            }
        )
    return pd.DataFrame(rows)


def routes_to_dataframe(
    orders_df: pd.DataFrame,
    metrics: dict,
    shift_start_hour: int = 8,
) -> pd.DataFrame:
    """Flatten optimized vehicle routes into a clean CSV-exportable stop itinerary."""
    rows = []
    for r in metrics.get("routes", []):
        vid = r["vehicle_id"]
        for seq, t_info in enumerate(r.get("timeline", []), start=1):
            idx = t_info["node_idx"]
            stop = orders_df.loc[idx]
            rows.append(
                {
                    "vehicle_id": f"V{vid}",
                    "stop_sequence": seq,
                    "stop_id": stop["stop_id"],
                    "name": stop["name"],
                    "zone": stop["zone"],
                    "lat": stop["lat"],
                    "lon": stop["lon"],
                    "demand": stop["demand"],
                    "tw_window": f"{stop['tw_start_str']} - {stop['tw_end_str']}",
                    "eta": format_minutes_to_hhmm(t_info["arrival_min"], shift_start_hour),
                    "on_time": "Yes" if t_info["on_time"] else "No",
                    "late_min": t_info["late_min"],
                    "leg_distance_km": t_info["leg_dist_km"],
                    "leg_time_min": t_info["leg_time_min"],
                    "leg_fuel_l": t_info["leg_fuel_l"],
                    "load_after_stop": t_info["load_after"],
                }
            )
    return pd.DataFrame(rows)
