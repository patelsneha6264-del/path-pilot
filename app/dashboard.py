"""Streamlit interactive dashboard for AI-Based Route Optimization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from config.settings import (
    CURRENCY_SYMBOL,
    DATA_SAMPLE_DIR,
    DAY_NAMES,
    DEFAULT_DRIVER_WAGE_PER_HR,
    DEFAULT_FIXED_COST_PER_VEHICLE,
    DEFAULT_FUEL_PRICE_PER_L,
    DEFAULT_NUM_VEHICLES,
    DEFAULT_SHIFT_LIMIT_MIN,
    DEFAULT_VEHICLE_CAPACITY,
    DEFAULT_WEIGHTS,
    VEHICLE_PRESETS,
    WEATHER_OPTIONS,
)
from src.data.network_loader import get_road_matrices
from src.data.order_generator import (
    generate_default_scenarios,
    generate_synthetic_orders,
    load_and_validate_orders,
)
from src.models.fuel_cost import CostConfig
from src.models.travel_time_model import load_or_train_model, predict_time_matrix
from src.optimization.ablation import run_ml_ablation
from src.optimization.ga_optimizer import solve_hybrid_ga
from src.optimization.naive_baseline import solve_naive_nearest_neighbor
from src.optimization.ortools_solver import solve_ortools_vrp
from src.utils.geo import format_duration
from src.utils.reporting import build_comparison_table, routes_to_dataframe
from src.visualization.charts import (
    plot_ablation,
    plot_cost_breakdown,
    plot_diurnal_curve,
    plot_ga_convergence,
    plot_improvement_pct,
    plot_method_comparison,
    plot_ml_diagnostics,
)
from src.visualization.map_builder import build_routes_map

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Route Optimization Dashboard",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1420px; }
        .hero-card {
            background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 55%, #065F46 100%);
            padding: 1.25rem 1.6rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.16);
        }
        .hero-title { font-size: 1.62rem; font-weight: 800; margin: 0 0 0.25rem 0; letter-spacing: -0.02em; }
        .hero-sub { font-size: 0.94rem; color: #E2E8F0; margin: 0; }
        .badge {
            display: inline-block;
            background: rgba(255,255,255,0.16);
            color: #F8FAFC;
            border: 1px solid rgba(255,255,255,0.28);
            border-radius: 999px;
            padding: 0.16rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 600;
            margin-right: 0.45rem;
            margin-top: 0.6rem;
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.75rem 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .vehicle-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #2563EB;
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.55rem;
            font-size: 0.87rem;
        }
        .section-note {
            color: #475569;
            font-size: 0.88rem;
            margin-bottom: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading ML travel-time predictor...")
def get_ml_bundle():
    return load_or_train_model()


@st.cache_data(show_spinner=False)
def get_scenario_paths():
    return generate_default_scenarios(force=False)


def _execute_pipeline(
    orders_df: pd.DataFrame,
    num_vehicles: int,
    cost_cfg: CostConfig,
    weights: dict[str, float],
    hour: int,
    day_of_week: int,
    weather: str,
    use_osmnx: bool,
    ga_pop: int,
    ga_gens: int,
    or_time_limit: int,
):
    ml_bundle = get_ml_bundle()
    net = get_road_matrices(orders_df, use_osmnx=use_osmnx, seed=42 + len(orders_df))
    pred_time, realized_time = predict_time_matrix(
        net.dist_km,
        net.freeflow_time_min,
        net.freeflow_speed_kmph,
        net.road_class_matrix,
        hour=hour,
        day_of_week=day_of_week,
        weather=weather,
        model_bundle=ml_bundle,
    )

    res_naive = solve_naive_nearest_neighbor(
        orders_df, net.dist_km, pred_time, num_vehicles, cost_cfg, weights
    )
    ref = {
        "total_travel_time_min": res_naive.metrics["total_travel_time_min"],
        "total_distance_km": res_naive.metrics["total_distance_km"],
        "total_fuel_l": res_naive.metrics["total_fuel_l"],
        "total_cost": res_naive.metrics["total_cost"],
    }

    res_ortools = solve_ortools_vrp(
        orders_df,
        net.dist_km,
        pred_time,
        num_vehicles,
        cost_cfg,
        weights,
        ref_metrics=ref,
        time_limit_sec=or_time_limit,
    )
    res_ga = solve_hybrid_ga(
        orders_df,
        net.dist_km,
        pred_time,
        num_vehicles,
        cost_cfg,
        weights,
        ref_metrics=ref,
        pop_size=ga_pop,
        generations=ga_gens,
        warm_seed_routes=res_ortools.routes,
    )

    ablation_df = run_ml_ablation(
        orders_df,
        net.dist_km,
        net.freeflow_time_min,
        pred_time,
        realized_time,
        num_vehicles,
        cost_cfg,
        weights,
        ref_metrics=ref,
        time_limit_sec=min(or_time_limit, 3),
    )

    results = [res_naive, res_ortools, res_ga]
    comp_df = build_comparison_table(results)

    return {
        "orders_df": orders_df,
        "network": net,
        "results": results,
        "comp_df": comp_df,
        "ablation_df": ablation_df,
        "ml_metadata": ml_bundle["metadata"],
        "context": {
            "hour": hour,
            "day": DAY_NAMES[day_of_week],
            "weather": weather,
            "num_vehicles": num_vehicles,
            "capacity": cost_cfg.vehicle_capacity,
            "currency": cost_cfg.currency_symbol,
            "network_source": net.source,
        },
    }


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
scenario_paths = get_scenario_paths()

with st.sidebar:
    st.markdown("### 🚚 Route Optimizer Controls")

    st.markdown("#### 1. Delivery Scenario")
    input_mode = st.radio(
        "Order Source",
        ["Sample Scenario (Bhopal)", "Upload CSV", "Generate Custom"],
        index=0,
    )

    uploaded_file = None
    if input_mode == "Sample Scenario (Bhopal)":
        n_stops_choice = st.selectbox("Number of Delivery Stops", [20, 50, 100], index=0)
        orders_df = load_and_validate_orders(scenario_paths[n_stops_choice])
    elif input_mode == "Upload CSV":
        uploaded_file = st.file_uploader("Upload Delivery Orders CSV", type=["csv"])
        template_df = load_and_validate_orders(scenario_paths[20]).head(6)
        st.download_button(
            "Download CSV Template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="delivery_orders_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if uploaded_file is not None:
            orders_df = load_and_validate_orders(uploaded_file)
        else:
            st.info("Using 20-stop Bhopal sample until a CSV is uploaded.")
            orders_df = load_and_validate_orders(scenario_paths[20])
    else:
        custom_stops = st.slider("Custom Stops", 10, 100, 30, 5)
        custom_seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=101)
        orders_df = generate_synthetic_orders(n_stops=custom_stops, seed=int(custom_seed))

    total_demand = int(orders_df["demand"].sum())
    n_delivery_stops = len(orders_df) - 1

    st.markdown("#### 2. Fleet & Constraints")
    default_veh = 3 if n_delivery_stops <= 20 else (6 if n_delivery_stops <= 50 else 10)
    num_vehicles = st.slider("Number of Vehicles", 3, 10, max(3, min(10, default_veh)))
    suggested_cap = max(DEFAULT_VEHICLE_CAPACITY, int((total_demand / num_vehicles) * 1.25))

    vehicle_type = st.selectbox("Vehicle Type", list(VEHICLE_PRESETS.keys()), index=0)
    preset = VEHICLE_PRESETS[vehicle_type]

    vehicle_cap = st.number_input(
        "Vehicle Capacity (units)", min_value=40, max_value=600, value=int(max(preset["default_capacity"], suggested_cap))
    )
    shift_hours = st.slider("Driver Shift Limit (hours)", 4, 12, int(DEFAULT_SHIFT_LIMIT_MIN // 60))

    st.markdown("#### 3. Fuel & Cost Model (INR)")
    eff_kmpl = st.number_input("Baseline Efficiency (km/L)", 4.0, 35.0, float(preset["efficiency_km_per_l"]), 0.5)
    fuel_price = st.number_input(f"Fuel Price ({CURRENCY_SYMBOL}/L)", 40.0, 200.0, float(DEFAULT_FUEL_PRICE_PER_L), 1.0)
    driver_wage = st.number_input(f"Driver Wage ({CURRENCY_SYMBOL}/hr)", 50.0, 1000.0, float(DEFAULT_DRIVER_WAGE_PER_HR), 10.0)
    fixed_cost = st.number_input(
        f"Fixed Cost / Vehicle ({CURRENCY_SYMBOL})", 0.0, 5000.0, float(preset["default_fixed_cost"]), 50.0
    )

    st.markdown("#### 4. Traffic & Weather Context")
    hour = st.slider("Departure Hour (0–23)", 0, 23, 9)
    day_idx = st.selectbox("Day of Week", list(range(7)), index=1, format_func=lambda i: DAY_NAMES[i])
    weather = st.selectbox("Weather Condition", WEATHER_OPTIONS, index=0)

    st.markdown("#### 5. Multi-Objective Weights")
    w_time = st.slider("w1 • Travel Time", 0.0, 1.0, float(DEFAULT_WEIGHTS["time"]), 0.05)
    w_dist = st.slider("w2 • Distance", 0.0, 1.0, float(DEFAULT_WEIGHTS["distance"]), 0.05)
    w_fuel = st.slider("w3 • Fuel Consumption", 0.0, 1.0, float(DEFAULT_WEIGHTS["fuel"]), 0.05)
    w_cost = st.slider("w4 • Delivery Cost", 0.0, 1.0, float(DEFAULT_WEIGHTS["cost"]), 0.05)
    weights = {"time": w_time, "distance": w_dist, "fuel": w_fuel, "cost": w_cost}

    with st.expander("Advanced Solver & Network Settings"):
        use_osmnx = st.checkbox("Use Live/Cached OpenStreetMap (OSMnx)", value=False)
        ga_pop = st.slider("GA Population Size", 20, 80, 40, 4)
        ga_gens = st.slider("GA Generations", 20, 120, 60, 10)
        or_time_limit = st.slider("OR-Tools Time Limit (s)", 1, 10, 3)

    run_clicked = st.button("🚀 Run Route Optimization", type="primary", use_container_width=True)

cost_cfg = CostConfig(
    efficiency_km_per_l=float(eff_kmpl),
    load_penalty_factor=float(preset["load_penalty_factor"]),
    co2_kg_per_l=float(preset["co2_kg_per_l"]),
    fuel_price_per_l=float(fuel_price),
    driver_wage_per_hr=float(driver_wage),
    fixed_cost_per_vehicle=float(fixed_cost),
    vehicle_capacity=float(vehicle_cap),
    shift_limit_min=float(shift_hours * 60),
    currency_symbol=CURRENCY_SYMBOL,
)

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">🚚 AI-Based Route Optimization Dashboard</div>
        <div class="hero-sub">
            Multi-Objective Vehicle Routing minimizing Travel Time, Distance, Fuel Consumption, and Delivery Cost — Bhopal, India
        </div>
        <div>
            <span class="badge">📍 {n_delivery_stops} Delivery Stops</span>
            <span class="badge">🚐 {num_vehicles} Vehicles • Cap {int(vehicle_cap)}</span>
            <span class="badge">🌤 {DAY_NAMES[day_idx]} {hour:02d}:00 • {weather}</span>
            <span class="badge">🤖 XGBoost ETA + Hybrid GA + OR-Tools</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Run automatically on first load or when user clicks button
if run_clicked or "opt_state" not in st.session_state:
    with st.spinner("Running ML travel-time prediction, Naive baseline, OR-Tools VRP, Hybrid GA, and ablation study..."):
        st.session_state["opt_state"] = _execute_pipeline(
            orders_df=orders_df,
            num_vehicles=num_vehicles,
            cost_cfg=cost_cfg,
            weights=weights,
            hour=hour,
            day_of_week=day_idx,
            weather=weather,
            use_osmnx=use_osmnx,
            ga_pop=ga_pop,
            ga_gens=ga_gens,
            or_time_limit=or_time_limit,
        )

state = st.session_state["opt_state"]
results = state["results"]
comp_df = state["comp_df"]
ablation_df = state["ablation_df"]
ml_meta = state["ml_metadata"]
ctx = state["context"]
cur_orders = state["orders_df"]
net = state["network"]

naive_res, ortools_res, ga_res = results[0], results[1], results[2]
nm, gm = naive_res.metrics, ga_res.metrics


def _pct_delta(new_val: float, old_val: float) -> str:
    if old_val <= 1e-6:
        return "0.0%"
    return f"{((new_val - old_val) / old_val) * 100.0:+.1f}%"


# ---------------------------------------------------------------------------
# Top Before-vs-After KPI Row (Proposed AI vs Naive Baseline)
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Total Distance (AI)",
    f"{gm['total_distance_km']:.1f} km",
    _pct_delta(gm["total_distance_km"], nm["total_distance_km"]),
    delta_color="inverse",
)
k2.metric(
    "Total Travel Time (AI)",
    format_duration(gm["total_travel_time_min"]),
    _pct_delta(gm["total_travel_time_min"], nm["total_travel_time_min"]),
    delta_color="inverse",
)
k3.metric(
    "Estimated Fuel (AI)",
    f"{gm['total_fuel_l']:.2f} L",
    _pct_delta(gm["total_fuel_l"], nm["total_fuel_l"]),
    delta_color="inverse",
)
k4.metric(
    "Total Delivery Cost (AI)",
    f"{ctx['currency']}{gm['total_cost']:,.0f}",
    _pct_delta(gm["total_cost"], nm["total_cost"]),
    delta_color="inverse",
)
k5.metric(
    "CO₂ Emissions (AI)",
    f"{gm['total_co2_kg']:.1f} kg",
    _pct_delta(gm["total_co2_kg"], nm["total_co2_kg"]),
    delta_color="inverse",
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_map, tab_cmp, tab_ml, tab_abl, tab_data = st.tabs(
    [
        "🗺️ Interactive Map & Routes",
        "📊 Comparison & Charts",
        "🤖 ML Travel-Time Predictor",
        "🔬 ML Ablation Study",
        "📥 Orders & Export",
    ]
)

with tab_map:
    col_left, col_right = st.columns([2.25, 1.0])
    with col_left:
        method_labels = [r.method_name for r in results]
        selected_label = st.radio(
            "Select Optimized Solution to Display on Map",
            method_labels,
            index=2,
            horizontal=True,
        )
        selected_res = results[method_labels.index(selected_label)]
        fmap = build_routes_map(
            cur_orders,
            selected_res.metrics,
            currency_symbol=ctx["currency"],
            network_graph=net.graph,
            node_ids=net.node_ids,
        )
        st_folium(fmap, width=None, height=540, returned_objects=[])
        st.caption(f"Road Network Source: {ctx['network_source']} • Solver Runtime: {selected_res.runtime_sec:.3f}s")

    with col_right:
        st.markdown(f"#### Route Summary ({selected_res.method_name})")
        m_sel = selected_res.metrics
        st.markdown(
            f"**Vehicles Used:** {m_sel['vehicles_used']} / {ctx['num_vehicles']} &nbsp;|&nbsp; "
            f"**On-Time:** {m_sel['on_time_pct']:.1f}% &nbsp;|&nbsp; "
            f"**Late Stops:** {m_sel['late_stops']}"
        )
        from config.settings import ROUTE_COLORS

        for r in m_sel["routes"]:
            vid = r["vehicle_id"]
            color = ROUTE_COLORS[(vid - 1) % len(ROUTE_COLORS)]
            st.markdown(
                f"""
                <div class="vehicle-card" style="border-left-color: {color};">
                    <div style="font-weight:700; color:{color}; margin-bottom:2px;">
                        Vehicle {vid} • {len(r['stops'])} Stops
                    </div>
                    <div>Distance: <b>{r['distance_km']:.1f} km</b> &nbsp;|&nbsp; Time: <b>{format_duration(r['total_time_min'])}</b></div>
                    <div>Fuel: <b>{r['fuel_l']:.2f} L</b> &nbsp;|&nbsp; Cost: <b>{ctx['currency']}{r['total_cost']:,.0f}</b></div>
                    <div>Load: <b>{r['load']:.0f} / {ctx['capacity']:.0f}</b> ({r['utilization_pct']:.0f}%) &nbsp;|&nbsp; Late: <b>{r['late_stops']}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_cmp:
    st.markdown("#### All Methods Evaluation & % Improvement Over Naive Baseline")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_method_comparison(comp_df, currency_symbol=ctx["currency"]))
    with c2:
        st.pyplot(plot_improvement_pct(comp_df))

    c3, c4 = st.columns(2)
    with c3:
        st.pyplot(plot_cost_breakdown(comp_df, currency_symbol=ctx["currency"]))
    with c4:
        st.pyplot(plot_ga_convergence(ga_res.convergence_history))

with tab_ml:
    st.markdown(f"#### Travel-Time Prediction Model: `{ml_meta['model_name']}`")
    st.markdown(
        f"<div class='section-note'>Trained on <b>{ml_meta['n_samples']:,}</b> historical road-segment observations "
        "using distance, road class, cyclical hour of day, day of week, and weather conditions.</div>",
        unsafe_allow_html=True,
    )
    ml_rows = []
    for name, vals in ml_meta["metrics"].items():
        ml_rows.append(
            {
                "Model": name,
                "MAE (min)": vals["mae_min"],
                "RMSE (min)": vals["rmse_min"],
                "R² Score": vals["r2"],
                "MAPE (%)": vals["mape_pct"],
            }
        )
    st.dataframe(pd.DataFrame(ml_rows), use_container_width=True, hide_index=True)
    st.pyplot(plot_ml_diagnostics(ml_meta))
    st.pyplot(plot_diurnal_curve(ml_meta))

with tab_abl:
    st.markdown("#### Ablation Study: With vs. Without ML Travel-Time Prediction")
    st.markdown(
        f"<div class='section-note'>Both route plans are generated for <b>{ctx['day']} {ctx['hour']:02d}:00 ({ctx['weather']})</b>, "
        "then evaluated against actual realized traffic to quantify real-world ETA error and late-window impact.</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(ablation_df, use_container_width=True, hide_index=True)
    st.pyplot(plot_ablation(ablation_df))

with tab_data:
    st.markdown("#### Delivery Stops & Exportable Results")
    export_method = st.selectbox("Select Solution to Export", [r.method_name for r in results], index=2)
    exp_res = results[[r.method_name for r in results].index(export_method)]
    itinerary_df = routes_to_dataframe(cur_orders, exp_res.metrics)

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "⬇️ Download Optimized Itinerary (CSV)",
        data=itinerary_df.to_csv(index=False).encode("utf-8"),
        file_name="optimized_routes_itinerary.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "⬇️ Download Method Comparison (CSV)",
        data=comp_df.to_csv(index=False).encode("utf-8"),
        file_name="method_comparison.csv",
        mime="text/csv",
        use_container_width=True,
    )
    json_payload = json.dumps(
        {"context": ctx, "method": exp_res.method_name, "metrics": exp_res.metrics}, indent=2
    )
    d3.download_button(
        "⬇️ Download Full Route JSON",
        data=json_payload.encode("utf-8"),
        file_name="optimized_routes.json",
        mime="application/json",
        use_container_width=True,
    )

    st.markdown("##### Stop-by-Stop Optimized Itinerary")
    st.dataframe(itinerary_df, use_container_width=True, hide_index=True)
    st.markdown("##### Raw Input Orders")
    st.dataframe(cur_orders, use_container_width=True, hide_index=True)
