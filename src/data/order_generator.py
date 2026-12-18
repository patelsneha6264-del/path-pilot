"""Synthetic delivery order generator and CSV loader/validator."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Union

import numpy as np
import pandas as pd

from config.settings import (
    BHOPAL_ZONES,
    DATA_SAMPLE_DIR,
    DEFAULT_SERVICE_TIME_MIN,
    DEPOT_DEFAULT,
    SCENARIO_SIZES,
)
from src.utils.geo import format_minutes_to_hhmm


REQUIRED_COLUMNS = ["stop_id", "lat", "lon", "demand"]


def generate_synthetic_orders(
    n_stops: int = 20,
    seed: int = 42,
    depot: dict | None = None,
    shift_limit_min: int = 480,
) -> pd.DataFrame:
    """Generate realistic Bhopal delivery stops with time windows and demand.

    Row 0 is always the depot (`stop_id == 'DEPOT'`).
    """
    rng = np.random.default_rng(seed)
    depot_row = dict(depot or DEPOT_DEFAULT)
    depot_row.setdefault("road_class", "arterial")
    depot_row.setdefault("priority", "Depot")
    depot_row["tw_start_str"] = format_minutes_to_hhmm(depot_row["tw_start_min"])
    depot_row["tw_end_str"] = format_minutes_to_hhmm(depot_row["tw_end_min"])

    rows = [depot_row]
    zone_indices = rng.choice(len(BHOPAL_ZONES), size=n_stops, replace=True)

    # Create realistic delivery time windows (morning, midday, afternoon, full-day)
    tw_templates = [
        (0, 180),    # 08:00 - 11:00
        (60, 240),   # 09:00 - 12:00
        (120, 300),  # 10:00 - 13:00
        (180, 360),  # 11:00 - 14:00
        (240, 420),  # 12:00 - 15:00
        (0, 480),    # Flexible 08:00 - 16:00
    ]
    tw_probs = [0.16, 0.20, 0.18, 0.16, 0.12, 0.18]

    for i in range(1, n_stops + 1):
        z_name, z_lat, z_lon, road_class = BHOPAL_ZONES[zone_indices[i - 1]]
        # Small gaussian jitter within ~600m-1.1km of locality anchor
        lat = float(z_lat + rng.normal(0.0, 0.0055))
        lon = float(z_lon + rng.normal(0.0, 0.0065))
        # Clamp strictly within Bhopal urban bounds
        lat = float(np.clip(lat, 23.150, 23.305))
        lon = float(np.clip(lon, 77.330, 77.500))

        demand = int(rng.integers(6, 26))
        tw_idx = int(rng.choice(len(tw_templates), p=tw_probs))
        tw_start, tw_end = tw_templates[tw_idx]
        tw_end = min(tw_end, shift_limit_min)

        service_time = int(rng.choice([4, 5, 6, 8], p=[0.25, 0.45, 0.20, 0.10]))
        priority = "High" if (tw_end - tw_start <= 180 and rng.random() < 0.4) else "Normal"

        rows.append(
            {
                "stop_id": f"ORD-{i:03d}",
                "name": f"Stop {i} - {z_name}",
                "zone": z_name,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "demand": demand,
                "tw_start_min": int(tw_start),
                "tw_end_min": int(tw_end),
                "tw_start_str": format_minutes_to_hhmm(tw_start),
                "tw_end_str": format_minutes_to_hhmm(tw_end),
                "service_time_min": service_time,
                "road_class": road_class,
                "priority": priority,
            }
        )

    return pd.DataFrame(rows)


def generate_default_scenarios(force: bool = False) -> dict[int, Path]:
    """Generate and persist 20, 50, and 100 stop Bhopal sample scenarios."""
    paths: dict[int, Path] = {}
    for size in SCENARIO_SIZES:
        path = DATA_SAMPLE_DIR / f"bhopal_{size}_stops.csv"
        if force or not path.exists():
            df = generate_synthetic_orders(n_stops=size, seed=42 + size)
            df.to_csv(path, index=False)
        paths[size] = path
    return paths


def load_and_validate_orders(
    source: Union[str, Path, IO[bytes], pd.DataFrame],
) -> pd.DataFrame:
    """Load orders from CSV path, file-like upload, or DataFrame and validate schema."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    df = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    df["demand"] = df["demand"].fillna(10).astype(int)

    if "name" not in df.columns:
        df["name"] = df["stop_id"].astype(str)
    if "zone" not in df.columns:
        df["zone"] = "Bhopal"
    if "tw_start_min" not in df.columns:
        df["tw_start_min"] = 0
    if "tw_end_min" not in df.columns:
        df["tw_end_min"] = 480
    if "service_time_min" not in df.columns:
        df["service_time_min"] = DEFAULT_SERVICE_TIME_MIN
    if "road_class" not in df.columns:
        df["road_class"] = "arterial"
    if "priority" not in df.columns:
        df["priority"] = "Normal"

    # Ensure row 0 is depot
    if str(df.loc[0, "stop_id"]).upper() != "DEPOT":
        depot_mask = df["stop_id"].astype(str).str.upper() == "DEPOT"
        if depot_mask.any():
            depot_df = df[depot_mask]
            rest_df = df[~depot_mask]
            df = pd.concat([depot_df, rest_df], ignore_index=True)
        else:
            depot_df = pd.DataFrame([DEPOT_DEFAULT])
            depot_df["road_class"] = "arterial"
            depot_df["priority"] = "Depot"
            df = pd.concat([depot_df, df], ignore_index=True)

    df.loc[0, "demand"] = 0
    df.loc[0, "service_time_min"] = 0
    df["tw_start_min"] = df["tw_start_min"].astype(int)
    df["tw_end_min"] = df["tw_end_min"].astype(int)
    df["service_time_min"] = df["service_time_min"].astype(int)
    df["tw_start_str"] = df["tw_start_min"].apply(format_minutes_to_hhmm)
    df["tw_end_str"] = df["tw_end_min"].apply(format_minutes_to_hhmm)
    return df
