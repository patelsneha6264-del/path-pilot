"""CLI pipeline: generate scenarios, train ML predictor, run benchmarks & save outputs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from config.settings import (
    DEFAULT_DRIVER_WAGE_PER_HR,
    DEFAULT_FIXED_COST_PER_VEHICLE,
    DEFAULT_FUEL_PRICE_PER_L,
    DEFAULT_VEHICLE_CAPACITY,
    DEFAULT_VEHICLE_EFFICIENCY,
    DEFAULT_WEIGHTS,
    OUTPUTS_CHARTS_DIR,
    OUTPUTS_TABLES_DIR,
)
from src.data.network_loader import get_road_matrices
from src.data.order_generator import generate_default_scenarios, load_and_validate_orders
from src.models.fuel_cost import CostConfig
from src.models.travel_time_model import predict_time_matrix, train_and_save_model
from src.optimization.ablation import run_ml_ablation
from src.optimization.ga_optimizer import solve_hybrid_ga
from src.optimization.naive_baseline import solve_naive_nearest_neighbor
from src.optimization.ortools_solver import solve_ortools_vrp
from src.utils.reporting import build_comparison_table
from src.visualization.charts import (
    plot_ablation,
    plot_cost_breakdown,
    plot_diurnal_curve,
    plot_ga_convergence,
    plot_improvement_pct,
    plot_method_comparison,
    plot_ml_diagnostics,
)


def main() -> None:
    print("1) Generating synthetic Bhopal delivery scenarios (20, 50, 100 stops)...")
    scenarios = generate_default_scenarios(force=False)
    for size, path in scenarios.items():
        print(f"   - {size} stops: {path}")

    print("\n2) Training ML travel-time prediction model...")
    bundle = train_and_save_model(n_samples=12000, seed=42)
    meta = bundle["metadata"]
    print(f"   Model: {meta['model_name']}")
    for m_name, m_vals in meta["metrics"].items():
        print(
            f"   - {m_name:30s} | MAE={m_vals['mae_min']:.3f}m | RMSE={m_vals['rmse_min']:.3f}m | "
            f"R2={m_vals['r2']:.4f} | MAPE={m_vals['mape_pct']:.2f}%"
        )

    fig_ml = plot_ml_diagnostics(meta)
    fig_ml.savefig(OUTPUTS_CHARTS_DIR / "ml_diagnostics.png", bbox_inches="tight")
    fig_diu = plot_diurnal_curve(meta)
    fig_diu.savefig(OUTPUTS_CHARTS_DIR / "diurnal_congestion.png", bbox_inches="tight")

    print("\n3) Running route optimization benchmarks (Morning Rush 09:00, Tuesday, Rain)...")
    scenario_configs = [(20, 3), (50, 6), (100, 10)]
    all_rows = []

    for n_stops, n_vehicles in scenario_configs:
        orders_df = load_and_validate_orders(scenarios[n_stops])
        total_demand = int(orders_df["demand"].sum())
        cap = max(DEFAULT_VEHICLE_CAPACITY, int((total_demand / n_vehicles) * 1.25))

        cost_cfg = CostConfig(
            efficiency_km_per_l=DEFAULT_VEHICLE_EFFICIENCY,
            fuel_price_per_l=DEFAULT_FUEL_PRICE_PER_L,
            driver_wage_per_hr=DEFAULT_DRIVER_WAGE_PER_HR,
            fixed_cost_per_vehicle=DEFAULT_FIXED_COST_PER_VEHICLE,
            vehicle_capacity=cap,
            shift_limit_min=480,
        )

        net = get_road_matrices(orders_df, use_osmnx=False, seed=42 + n_stops)
        pred_time, realized_time = predict_time_matrix(
            net.dist_km,
            net.freeflow_time_min,
            net.freeflow_speed_kmph,
            net.road_class_matrix,
            hour=9,
            day_of_week=1,
            weather="Rain",
            model_bundle=bundle,
        )

        res_naive = solve_naive_nearest_neighbor(
            orders_df, net.dist_km, pred_time, n_vehicles, cost_cfg, DEFAULT_WEIGHTS
        )
        ref = {
            "total_travel_time_min": res_naive.metrics["total_travel_time_min"],
            "total_distance_km": res_naive.metrics["total_distance_km"],
            "total_fuel_l": res_naive.metrics["total_fuel_l"],
            "total_cost": res_naive.metrics["total_cost"],
        }
        res_ortools = solve_ortools_vrp(
            orders_df, net.dist_km, pred_time, n_vehicles, cost_cfg, DEFAULT_WEIGHTS, ref, time_limit_sec=4
        )
        res_ga = solve_hybrid_ga(
            orders_df,
            net.dist_km,
            pred_time,
            n_vehicles,
            cost_cfg,
            DEFAULT_WEIGHTS,
            ref,
            pop_size=40,
            generations=60,
            warm_seed_routes=res_ortools.routes,
        )

        comp = build_comparison_table([res_naive, res_ortools, res_ga])
        comp.insert(0, "Stops", n_stops)
        comp.insert(1, "Vehicles", n_vehicles)
        all_rows.append(comp)
        print(f"\n   === Scenario: {n_stops} stops | {n_vehicles} vehicles (cap={cap}) ===")
        print(comp[["Method", "Distance (km)", "Travel Time (min)", "Fuel (L)", "Total Cost", "Cost Impr. (%)", "Runtime (s)"]].to_string(index=False))

        if n_stops == 20:
            plot_method_comparison(comp).savefig(OUTPUTS_CHARTS_DIR / "comparison_20_stops.png", bbox_inches="tight")
            plot_cost_breakdown(comp).savefig(OUTPUTS_CHARTS_DIR / "cost_breakdown_20_stops.png", bbox_inches="tight")
            plot_improvement_pct(comp).savefig(OUTPUTS_CHARTS_DIR / "improvement_20_stops.png", bbox_inches="tight")
            plot_ga_convergence(res_ga.convergence_history).savefig(OUTPUTS_CHARTS_DIR / "ga_convergence_20_stops.png", bbox_inches="tight")

            ablation_df = run_ml_ablation(
                orders_df,
                net.dist_km,
                net.freeflow_time_min,
                pred_time,
                realized_time,
                n_vehicles,
                cost_cfg,
                DEFAULT_WEIGHTS,
                ref,
                time_limit_sec=3,
            )
            ablation_df.to_csv(OUTPUTS_TABLES_DIR / "ablation_20_stops.csv", index=False)
            plot_ablation(ablation_df).savefig(OUTPUTS_CHARTS_DIR / "ablation_20_stops.png", bbox_inches="tight")
            print("\n   === Ablation (20 stops, Morning Rush + Rain) ===")
            print(ablation_df[["Configuration", "ETA Error (%)", "Late Stops", "On-Time (%)", "Total Cost"]].to_string(index=False))

    summary_df = pd.concat(all_rows, ignore_index=True)
    summary_df.to_csv(OUTPUTS_TABLES_DIR / "benchmark_summary.csv", index=False)
    print(f"\nDone! Saved tables to {OUTPUTS_TABLES_DIR} and charts to {OUTPUTS_CHARTS_DIR}")


if __name__ == "__main__":
    main()
