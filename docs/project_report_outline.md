# Project Report Outline

## Title
**AI-Based Route Optimization for Reducing Travel Time, Distance, Fuel Consumption and Delivery Cost**

## 1. Abstract
- Problem statement: rising last-mile delivery costs, urban congestion, fuel waste, and missed delivery time windows.
- Proposed approach: two-stage AI framework combining XGBoost traffic travel-time prediction with multi-objective Vehicle Routing Problem (VRP) optimization (OR-Tools baseline vs. Hybrid Genetic Algorithm + 2-opt).
- Key metrics evaluated on 20-, 50-, and 100-stop Bhopal scenarios: total distance, travel time, fuel consumption (litres), CO₂ emissions, delivery cost (INR), on-time rate, and solver runtime.

## 2. Introduction
- Background & motivation (urban e-commerce/last-mile logistics in Indian cities such as Bhopal).
- Limitations of static distance-only / manual route planning.
- Research objectives & scope (single-depot CVRPTW with adjustable weights `w1·time + w2·distance + w3·fuel + w4·cost`).

## 3. Literature Review
- Classical Vehicle Routing Problem (Dantzig & Ramser, 1959) and CVRPTW extensions.
- Exact & constraint-based solvers (Google OR-Tools, Guided Local Search).
- Metaheuristics & AI optimizers (Genetic Algorithms, 2-opt local search, Ant Colony Optimization, Attention-based RL).
- Load- and speed-dependent fuel consumption / Green VRP (GVRP) modeling.
- ML-based travel-time prediction (XGBoost, Random Forest, LSTM) using temporal and weather features.

## 4. Methodology
### 4.1 System Architecture
1. **Input Layer**: CSV upload or synthetic Bhopal order generator (lat/lon, demand, time windows, service times, fleet settings).
2. **Data & Network Layer**: OpenStreetMap drive network via OSMnx/NetworkX (with offline urban tortuosity & Upper Lake detour matrix fallback).
3. **Travel-Time Prediction Module**: XGBoost Regressor predicting congestion multiplier from distance, free-flow speed, cyclical hour (`sin/cos`), day of week, weekend flag, weather, and road class.
4. **Fuel, CO₂ & Cost Model**: Distance, vehicle baseline efficiency (`12 km/l` diesel van), load penalty (`+35%` at full load), speed-efficiency curve, driver wage (`₹250/hr`), fixed cost (`₹500/vehicle`), and CO₂ factor (`2.68 kg/L`).
5. **Optimization Module**:
   - Baseline 1: Naive Nearest-Neighbor VRP.
   - Baseline 2: Google OR-Tools CVRPTW (with predicted travel times).
   - Proposed AI Method: Hybrid Genetic Algorithm (Order Crossover, swap/inversion/relocate mutation, elitism) + 2-opt intra-route & inter-route relocate local search.
6. **Output Layer**: Interactive Folium route map + Streamlit dashboard with adjustable weights and downloadable CSV/JSON exports.

### 4.2 Mathematical Formulation
- Multi-objective normalized score:
  $$J = w_1 \frac{T}{T_{ref}} + w_2 \frac{D}{D_{ref}} + w_3 \frac{F}{F_{ref}} + w_4 \frac{C}{C_{ref}}$$
- Subject to vehicle capacity, single-depot start/end, delivery time windows, driver shift limit, and fleet size constraints.

## 5. Experimental Setup & Results
- Study area: Bhopal, India (central hub at Rani Kamlapati / MP Nagar).
- Scenarios: `(20 stops, 3 vehicles)`, `(50 stops, 6 vehicles)`, `(100 stops, 10 vehicles)`.
- Populate tables and figures from `outputs/tables/benchmark_summary.csv`, `outputs/tables/ablation_20_stops.csv`, and `outputs/charts/*.png`.
- **Ablation study**: Compare static free-flow times vs. XGBoost-predicted times evaluated against realized rush-hour/rain traffic (ETA error %, late stops, on-time %).

## 6. Conclusion
- Summary of distance, travel time, fuel, CO₂, and cost savings vs. the naive baseline.
- Practical value of combining ML ETA forecasting with multi-objective load-aware routing.
- Trade-offs between solver runtime (OR-Tools vs. Hybrid GA) and solution quality.

## 7. Future Work / Optional Extensions
- Live traffic API integration & dynamic real-time re-routing on incident detection.
- Multi-depot fleet optimization and heterogeneous vehicle fleets.
- Electric Vehicle (EV) routing with battery state-of-charge & charging-station stops.
- Deep learning sequence models (LSTM / Graph Neural Networks) trained on real GPS probe trajectories.
