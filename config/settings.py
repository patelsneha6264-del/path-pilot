"""Central configuration and default parameters for the route optimization system."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_SAMPLE_DIR = DATA_DIR / "sample"
MODELS_DIR = ROOT_DIR / "models_saved"
OUTPUTS_DIR = ROOT_DIR / "outputs"
OUTPUTS_ROUTES_DIR = OUTPUTS_DIR / "routes"
OUTPUTS_CHARTS_DIR = OUTPUTS_DIR / "charts"
OUTPUTS_TABLES_DIR = OUTPUTS_DIR / "tables"

for _d in (
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    DATA_SAMPLE_DIR,
    MODELS_DIR,
    OUTPUTS_ROUTES_DIR,
    OUTPUTS_CHARTS_DIR,
    OUTPUTS_TABLES_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Study Area: Bhopal, India
# ---------------------------------------------------------------------------
CITY_NAME = "Bhopal, Madhya Pradesh, India"
DEPOT_DEFAULT = {
    "stop_id": "DEPOT",
    "name": "Central Depot (Rani Kamlapati Hub)",
    "zone": "Habibganj / MP Nagar",
    "lat": 23.2215,
    "lon": 77.4388,
    "demand": 0,
    "tw_start_min": 0,
    "tw_end_min": 600,
    "service_time_min": 0,
}

# Realistic Bhopal locality anchors (name, lat, lon, typical road class)
BHOPAL_ZONES = [
    ("MP Nagar Zone I", 23.2332, 77.4343, "arterial"),
    ("MP Nagar Zone II", 23.2286, 77.4375, "arterial"),
    ("Arera Colony E-4", 23.2130, 77.4360, "residential"),
    ("Arera Colony E-7", 23.2045, 77.4408, "residential"),
    ("Shahpura", 23.1955, 77.4240, "residential"),
    ("Kolar Road", 23.1735, 77.4190, "arterial"),
    ("TT Nagar / New Market", 23.2360, 77.4005, "arterial"),
    ("Malviya Nagar", 23.2358, 77.4148, "residential"),
    ("Bittan Market", 23.2145, 77.4278, "arterial"),
    ("Govindpura / BHEL", 23.2490, 77.4680, "highway"),
    ("Indrapuri", 23.2482, 77.4562, "arterial"),
    ("Ayodhya Nagar", 23.2685, 77.4720, "highway"),
    ("Awadhpuri", 23.2248, 77.4845, "residential"),
    ("Katara Hills", 23.1862, 77.4810, "highway"),
    ("Hoshangabad Road / Misrod", 23.1645, 77.4555, "highway"),
    ("Baghmugalia", 23.1960, 77.4618, "residential"),
    ("Old Bhopal / Chowk Bazar", 23.2610, 77.4000, "residential"),
    ("Peer Gate", 23.2572, 77.3962, "arterial"),
    ("Karond", 23.2915, 77.4105, "arterial"),
    ("Bairagarh / Sant Hirdaram", 23.2715, 77.3435, "highway"),
    ("Kohefiza", 23.2640, 77.3755, "arterial"),
    ("Shyamla Hills", 23.2385, 77.3865, "residential"),
    ("Jahangirabad", 23.2465, 77.4170, "residential"),
    ("Ashoka Garden", 23.2555, 77.4342, "residential"),
    ("Piplani", 23.2400, 77.4688, "arterial"),
]

# ---------------------------------------------------------------------------
# Vehicle, Fuel & Cost Defaults
# ---------------------------------------------------------------------------
VEHICLE_PRESETS = {
    "Diesel Van (12 km/l)": {
        "efficiency_km_per_l": 12.0,
        "load_penalty_factor": 0.35,
        "co2_kg_per_l": 2.68,
        "default_capacity": 120,
        "default_fixed_cost": 500.0,
    },
    "Light Truck (8 km/l)": {
        "efficiency_km_per_l": 8.0,
        "load_penalty_factor": 0.42,
        "co2_kg_per_l": 2.68,
        "default_capacity": 250,
        "default_fixed_cost": 850.0,
    },
    "Mini Cargo / CNG Van (18 km/l eq.)": {
        "efficiency_km_per_l": 18.0,
        "load_penalty_factor": 0.25,
        "co2_kg_per_l": 1.96,
        "default_capacity": 80,
        "default_fixed_cost": 350.0,
    },
}

CURRENCY = "INR"
CURRENCY_SYMBOL = "₹"
DEFAULT_FUEL_PRICE_PER_L = 94.0      # INR / litre (diesel baseline)
DEFAULT_DRIVER_WAGE_PER_HR = 250.0   # INR / hour
DEFAULT_FIXED_COST_PER_VEHICLE = 500.0
DEFAULT_VEHICLE_EFFICIENCY = 12.0    # km / litre
DEFAULT_LOAD_PENALTY = 0.35          # +35% fuel burn at 100% load vs empty
DEFAULT_CO2_PER_L = 2.68             # kg CO2 per litre of diesel

DEFAULT_NUM_VEHICLES = 5
DEFAULT_VEHICLE_CAPACITY = 120       # kg / demand units
DEFAULT_SHIFT_LIMIT_MIN = 480        # 8 hours
DEFAULT_SERVICE_TIME_MIN = 5         # minutes per stop

# Multi-objective weights (sum normalized automatically inside evaluator)
DEFAULT_WEIGHTS = {
    "time": 0.30,
    "distance": 0.20,
    "fuel": 0.25,
    "cost": 0.25,
}

# Weather and day-of-week metadata for ML traffic prediction
WEATHER_OPTIONS = ["Clear", "Cloudy", "Rain", "Heavy Rain", "Fog"]
DAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

# Free-flow speeds by road class (km/h)
ROAD_CLASS_SPEED_KMPH = {
    "highway": 55.0,
    "arterial": 38.0,
    "residential": 26.0,
}

# Distinct high-contrast color palette for vehicle routes on Folium map
ROUTE_COLORS = [
    "#2563EB",  # Blue
    "#DC2626",  # Red
    "#059669",  # Emerald
    "#D97706",  # Amber
    "#7C3AED",  # Violet
    "#0891B2",  # Cyan
    "#DB2777",  # Pink
    "#4F46E5",  # Indigo
    "#65A30D",  # Lime
    "#EA580C",  # Orange
]

# Benchmark scenario sizes
SCENARIO_SIZES = [20, 50, 100]
