# AI-Based Route Optimization for Reducing Travel Time, Distance, Fuel Consumption and Delivery Cost

A complete, modular, free/open-source Vehicle Routing Problem (VRP) system combining **XGBoost travel-time prediction**, a **load- & speed-dependent fuel/cost model**, **Naive Nearest-Neighbor**, **Google OR-Tools CVRPTW**, and a **Hybrid Genetic Algorithm + 2-opt Local Search** optimizer — wrapped in an interactive **Streamlit + Folium** dashboard.

## Features
- **Study Area**: Bhopal, India (with real locality coordinates, Upper Lake barrier modeling, and optional live/cached **OpenStreetMap** routing via OSMnx).
- **Multi-Objective Optimization**: Adjustable weights for **Travel Time**, **Distance**, **Fuel Consumption**, and **Delivery Cost (INR)** plus CO₂ emissions reporting.
- **Constraints**: Vehicle capacity, delivery time windows, driver shift limits, fleet size (`3–10` vehicles), single depot.
- **ML Travel-Time Prediction**: XGBoost Regressor predicting road-segment congestion from hour of day, day of week, road class, and weather — compared against Random Forest and static free-flow baselines.
- **Ablation Study**: Compares planning **without ML** vs. **with ML** under realized rush-hour/rain traffic.
- **Interactive Dashboard**: Folium vehicle route maps with numbered stops and ETA popups, KPI deltas vs. naive baseline, comparison & convergence charts, CSV upload, and downloadable CSV/JSON outputs.

## Project Structure
```text
ROUTE/
├── app/dashboard.py                 # Streamlit interactive dashboard
├── config/settings.py               # Central parameters (Bhopal, fuel, cost, weights)
├── data/sample/                     # Synthetic 20, 50, and 100 stop scenarios
├── docs/project_report_outline.md   # Academic/project report outline
├── models_saved/                    # Cached trained ML model & evaluation JSON
├── outputs/                         # Generated benchmark tables (.csv) & charts (.png)
├── scripts/train_and_benchmark.py   # End-to-end training & benchmark script
├── src/
│   ├── data/                        # Order generator, CSV loader, OSMnx/matrix loader
│   ├── models/                      # Fuel/cost model & XGBoost travel-time predictor
│   ├── optimization/                # Naive NN, OR-Tools VRP, Hybrid GA, ablation
│   ├── utils/                       # Geo helpers & reporting tables
│   └── visualization/               # Folium map builder & matplotlib charts
└── requirements.txt
```

## Setup & Run Instructions

1. **Create a virtual environment & install dependencies** (Python 3.10–3.12 recommended):
   ```powershell
   uv venv .venv --python 3.12
   .venv\Scripts\pip install -r requirements.txt
   ```
   *(Or standard Python: `python -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`)*

2. **Train the ML model & run benchmarks (20, 50, 100 stops)**:
   ```powershell
   .venv\Scripts\python scripts\train_and_benchmark.py
   ```
   Generates `models_saved/travel_time_xgb.joblib`, `outputs/tables/*.csv`, and `outputs/charts/*.png`.

3. **Launch the interactive Streamlit dashboard**:
   ```powershell
   .venv\Scripts\streamlit run app\dashboard.py
   ```
   Open the local URL shown in your terminal (typically `http://localhost:8501`).

## Notes & Assumptions
- **Default Parameters**: Bhopal depot (Rani Kamlapati Hub), Diesel van (`12 km/l`), `₹94/L` fuel, `₹250/hr` driver wage, `₹500/vehicle` fixed cost, `2.68 kg CO₂/L`. All values are editable live in the dashboard sidebar.
- **Traffic Data**: Synthetic historical diurnal + day-of-week + weather congestion data (fully offline-reproducible and free).
- **Road Network**: Fast urban matrix fallback is enabled by default for instant dashboard interactivity; toggle **"Use Live/Cached OpenStreetMap (OSMnx)"** inside the sidebar's *Advanced Solver & Network Settings* to fetch real street paths via OSMnx.
