"""Geospatial and formatting utilities shared across modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in km between two lat/lon points."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def haversine_matrix(coords: Sequence[tuple[float, float]]) -> np.ndarray:
    """Vectorized N x N haversine distance matrix (km)."""
    arr = np.asarray(coords, dtype=np.float64)
    lat = np.radians(arr[:, 0])[:, None]
    lon = np.radians(arr[:, 1])[:, None]
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def format_minutes_to_hhmm(minutes_from_start: float, shift_start_hour: int = 8) -> str:
    """Convert elapsed minutes since shift start (default 08:00) into HH:MM string."""
    total_min = int(round(shift_start_hour * 60 + minutes_from_start))
    hh = (total_min // 60) % 24
    mm = total_min % 60
    return f"{hh:02d}:{mm:02d}"


def format_duration(minutes: float) -> str:
    """Format duration in minutes as human-readable 'Xh Ym'."""
    total = int(round(max(0.0, minutes)))
    h, m = divmod(total, 60)
    if h == 0:
        return f"{m}m"
    return f"{h}h {m:02d}m"


def save_json(data: dict[str, Any], path: Path) -> None:
    """Write dictionary to JSON file with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)


def load_json(path: Path) -> dict[str, Any]:
    """Read JSON file into dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)
