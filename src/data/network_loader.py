"""Road network and OD matrix builder (OpenStreetMap via OSMnx + fast offline fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import CITY_NAME, DATA_RAW_DIR, ROAD_CLASS_SPEED_KMPH
from src.utils.geo import haversine_matrix

ROAD_CLASS_ID = {"highway": 0, "arterial": 1, "residential": 2}


@dataclass
class NetworkMatrices:
    """Container for origin-destination road network matrices."""

    dist_km: np.ndarray
    freeflow_time_min: np.ndarray
    road_class_matrix: np.ndarray
    freeflow_speed_kmph: np.ndarray
    source: str
    graph: Optional[object] = None
    node_ids: Optional[list[int]] = None


def _lake_crossing_penalty(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Approximate Upper Lake (Bhojtal) detour penalty for Bhopal east-west crossings."""
    # Upper Lake sits roughly around lat [23.235, 23.275], lon [77.335, 77.392]
    west = (lons < 77.382) & (lats > 23.230) & (lats < 23.285)
    east = lons >= 77.392
    crossing = west[:, None] & east[None, :]
    crossing = crossing | crossing.T
    return np.where(crossing, 1.18, 1.0)


def build_offline_matrices(orders_df: pd.DataFrame, seed: int = 42) -> NetworkMatrices:
    """Build realistic urban road distance and free-flow time matrices without network I/O.

    Uses haversine distance adjusted by urban tortuosity (~1.24-1.36x), Bhopal Upper Lake
    barrier detour factor, and road-class speed tiers.
    """
    coords = list(zip(orders_df["lat"].to_numpy(), orders_df["lon"].to_numpy()))
    raw_dist = haversine_matrix(coords)
    n = len(orders_df)

    rng = np.random.default_rng(seed)
    # Symmetric urban road tortuosity between 1.22 and 1.36
    noise = rng.uniform(1.22, 1.36, size=(n, n))
    tortuosity = 0.5 * (noise + noise.T)
    lake_factor = _lake_crossing_penalty(
        orders_df["lat"].to_numpy(), orders_df["lon"].to_numpy()
    )

    dist_km = raw_dist * tortuosity * lake_factor
    np.fill_diagonal(dist_km, 0.0)

    # Determine dominant road class per OD pair
    rc_series = orders_df.get("road_class", pd.Series(["arterial"] * n))
    rc_ids = np.array([ROAD_CLASS_ID.get(str(x).lower(), 1) for x in rc_series], dtype=int)
    # Highway pairs stay fast if distance > 4.5 km; short hops use arterial/residential
    rc_mat = np.maximum(rc_ids[:, None], rc_ids[None, :])
    rc_mat = np.where((dist_km > 5.5) & (rc_mat == 1), 0, rc_mat)
    rc_mat = np.where((dist_km < 1.8) & (rc_mat == 0), 1, rc_mat)

    id_to_speed = {
        0: ROAD_CLASS_SPEED_KMPH["highway"],
        1: ROAD_CLASS_SPEED_KMPH["arterial"],
        2: ROAD_CLASS_SPEED_KMPH["residential"],
    }
    speed_mat = np.vectorize(id_to_speed.get)(rc_mat).astype(np.float64)
    # Slight realistic per-edge speed variance (+/- 8%)
    sp_noise = rng.uniform(0.92, 1.08, size=(n, n))
    sp_noise = 0.5 * (sp_noise + sp_noise.T)
    speed_mat = speed_mat * sp_noise

    freeflow_time_min = np.where(dist_km > 0, (dist_km / speed_mat) * 60.0, 0.0)
    np.fill_diagonal(freeflow_time_min, 0.0)

    return NetworkMatrices(
        dist_km=dist_km,
        freeflow_time_min=freeflow_time_min,
        road_class_matrix=rc_mat,
        freeflow_speed_kmph=speed_mat,
        source="Urban Matrix (Bhopal Road Heuristic)",
    )


def build_osmnx_matrices(
    orders_df: pd.DataFrame,
    place_name: str = CITY_NAME,
    cache_filename: str = "bhopal_drive.graphml",
) -> NetworkMatrices:
    """Download/load cached OpenStreetMap drive network via OSMnx and compute shortest paths.

    Falls back gracefully to `build_offline_matrices` if OSMnx fails or is offline.
    """
    try:
        import networkx as nx
        import osmnx as ox

        cache_path = DATA_RAW_DIR / cache_filename
        if cache_path.exists():
            G = ox.load_graphml(cache_path)
        else:
            G = ox.graph_from_place(place_name, network_type="drive", simplify=True)
            G = ox.add_edge_speeds(G)
            G = ox.add_edge_travel_times(G)
            ox.save_graphml(G, cache_path)

        lats = orders_df["lat"].to_numpy()
        lons = orders_df["lon"].to_numpy()
        node_ids = ox.distance.nearest_nodes(G, X=lons, Y=lats)
        n = len(node_ids)

        dist_km = np.zeros((n, n), dtype=np.float64)
        time_min = np.zeros((n, n), dtype=np.float64)

        for i in range(n):
            lengths = nx.single_source_dijkstra_path_length(G, node_ids[i], weight="length")
            times = nx.single_source_dijkstra_path_length(G, node_ids[i], weight="travel_time")
            for j in range(n):
                if i == j:
                    continue
                if node_ids[j] in lengths:
                    dist_km[i, j] = lengths[node_ids[j]] / 1000.0
                    time_min[i, j] = times.get(node_ids[j], (dist_km[i, j] / 35.0) * 3600.0) / 60.0
                else:
                    # Disconnected component fallback
                    fallback = haversine_matrix([(lats[i], lons[i]), (lats[j], lons[j])])[0, 1] * 1.3
                    dist_km[i, j] = fallback
                    time_min[i, j] = (fallback / 32.0) * 60.0

        speed_mat = np.where(time_min > 0, (dist_km / (time_min / 60.0)), 35.0)
        rc_mat = np.where(speed_mat >= 46, 0, np.where(speed_mat >= 30, 1, 2))

        return NetworkMatrices(
            dist_km=dist_km,
            freeflow_time_min=time_min,
            road_class_matrix=rc_mat,
            freeflow_speed_kmph=speed_mat,
            source=f"OpenStreetMap (OSMnx - {place_name})",
            graph=G,
            node_ids=list(node_ids),
        )
    except Exception:
        return build_offline_matrices(orders_df)


def get_road_matrices(
    orders_df: pd.DataFrame,
    use_osmnx: bool = False,
    seed: int = 42,
) -> NetworkMatrices:
    """Entry point returning either live/cached OSMnx matrices or fast offline matrices."""
    if use_osmnx:
        return build_osmnx_matrices(orders_df)
    return build_offline_matrices(orders_df, seed=seed)
