"""Interactive Folium map builder for optimized delivery routes."""

from __future__ import annotations

import folium
import pandas as pd

from config.settings import ROUTE_COLORS
from src.utils.geo import format_minutes_to_hhmm


def build_routes_map(
    orders_df: pd.DataFrame,
    metrics: dict,
    currency_symbol: str = "₹",
    shift_start_hour: int = 8,
    network_graph=None,
    node_ids: list[int] | None = None,
    tiles: str = "CartoDB positron",
) -> folium.Map:
    """Create an interactive Folium map displaying depot, stops, and vehicle routes."""
    depot = orders_df.iloc[0]
    center_lat = float(orders_df["lat"].mean())
    center_lon = float(orders_df["lon"].mean())

    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles=tiles)

    # Fit bounds cleanly to all delivery stops
    bounds = [
        [float(orders_df["lat"].min()), float(orders_df["lon"].min())],
        [float(orders_df["lat"].max()), float(orders_df["lon"].max())],
    ]
    fmap.fit_bounds(bounds, padding=(30, 30))

    # Optional street-path helper when real OSMnx graph is loaded
    use_osm_paths = network_graph is not None and node_ids is not None
    nx_mod = None
    if use_osm_paths:
        try:
            import networkx as nx_mod  # type: ignore
        except Exception:
            use_osm_paths = False

    def leg_polyline(i: int, j: int) -> list[tuple[float, float]]:
        if use_osm_paths and nx_mod is not None and node_ids is not None:
            try:
                path_nodes = nx_mod.shortest_path(network_graph, node_ids[i], node_ids[j], weight="length")
                return [(network_graph.nodes[n]["y"], network_graph.nodes[n]["x"]) for n in path_nodes]
            except Exception:
                pass
        return [
            (float(orders_df.loc[i, "lat"]), float(orders_df.loc[i, "lon"])),
            (float(orders_df.loc[j, "lat"]), float(orders_df.loc[j, "lon"])),
        ]

    # Add Depot marker
    depot_popup = (
        f"<b>{depot['name']}</b><br>"
        f"ID: {depot['stop_id']}<br>"
        f"Zone: {depot['zone']}<br>"
        f"Vehicles Dispatched: {metrics.get('vehicles_used', 0)}"
    )
    folium.Marker(
        location=[float(depot["lat"]), float(depot["lon"])],
        popup=folium.Popup(depot_popup, max_width=260),
        tooltip="Central Depot",
        icon=folium.Icon(color="black", icon="home", prefix="fa"),
    ).add_to(fmap)

    # Plot each vehicle route inside its own toggleable FeatureGroup
    for r in metrics.get("routes", []):
        vid = r["vehicle_id"]
        color = ROUTE_COLORS[(vid - 1) % len(ROUTE_COLORS)]
        layer_name = (
            f"Vehicle {vid} ({len(r['stops'])} stops | {r['distance_km']:.1f} km | "
            f"{currency_symbol}{r['total_cost']:.0f})"
        )
        fg = folium.FeatureGroup(name=layer_name, show=True)

        # Build full route coordinates Depot -> Stops -> Depot
        full_coords: list[tuple[float, float]] = []
        seq = [0] + r["stops"] + [0]
        for k in range(len(seq) - 1):
            seg = leg_polyline(seq[k], seq[k + 1])
            if full_coords and seg:
                full_coords.extend(seg[1:])
            else:
                full_coords.extend(seg)

        route_tooltip = (
            f"Vehicle {vid} • {len(r['stops'])} stops • "
            f"{r['distance_km']:.1f} km • {r['fuel_l']:.2f} L • "
            f"Load {r['utilization_pct']:.0f}%"
        )
        folium.PolyLine(
            locations=full_coords,
            color=color,
            weight=4.5,
            opacity=0.88,
            tooltip=route_tooltip,
        ).add_to(fg)

        # Plot numbered stop markers with rich popup details
        for order_pos, t_info in enumerate(r.get("timeline", []), start=1):
            idx = t_info["node_idx"]
            row = orders_df.loc[idx]
            eta_str = format_minutes_to_hhmm(t_info["arrival_min"], shift_start_hour)
            status_color = "#059669" if t_info["on_time"] else "#DC2626"
            status_text = "On Time" if t_info["on_time"] else f"Late ({t_info['late_min']:.0f} min)"

            popup_html = f"""
            <div style="font-family: Inter, Arial, sans-serif; font-size: 12.5px; line-height: 1.45; min-width: 210px;">
                <div style="font-weight: 700; color: {color}; margin-bottom: 4px;">
                    V{vid} • Stop #{order_pos} — {row['stop_id']}
                </div>
                <div><b>Location:</b> {row['name']}</div>
                <div><b>Demand:</b> {row['demand']} units</div>
                <div><b>Time Window:</b> {row['tw_start_str']} – {row['tw_end_str']}</div>
                <div><b>ETA:</b> {eta_str}
                    <span style="color: {status_color}; font-weight: 600;">({status_text})</span>
                </div>
                <div><b>Leg:</b> {t_info['leg_dist_km']:.2f} km | {t_info['leg_time_min']:.1f} min | {t_info['leg_fuel_l']:.3f} L</div>
            </div>
            """

            # Numbered circular DivIcon badge
            badge_html = (
                f'<div style="'
                f'background:{color}; color:#ffffff; border:2px solid #ffffff; '
                f'border-radius:50%; width:24px; height:24px; line-height:20px; '
                f'text-align:center; font-size:11px; font-weight:700; '
                f'box-shadow: 0 1px 4px rgba(0,0,0,0.45);">{order_pos}</div>'
            )
            folium.Marker(
                location=[float(row["lat"]), float(row["lon"])],
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"V{vid} #{order_pos}: {row['stop_id']} ({row['zone']}) • ETA {eta_str}",
                icon=folium.DivIcon(html=badge_html, icon_size=(24, 24), icon_anchor=(12, 12)),
            ).add_to(fg)

        fg.add_to(fmap)

    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap
