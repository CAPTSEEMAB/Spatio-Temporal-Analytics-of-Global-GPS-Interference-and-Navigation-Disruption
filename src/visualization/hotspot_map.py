"""Premium Folium hotspot map — dark base · gradient heat · stylized clusters."""
from __future__ import annotations

from pathlib import Path

import folium
import pandas as pd
from folium.plugins import HeatMap, MarkerCluster, Fullscreen, MiniMap


# Sky-cyan → violet → coral → gold gradient (matches dashboard palette)
HEAT_GRADIENT = {
    0.0:  "#0a0f1f",
    0.2:  "#38bdf8",
    0.45: "#a78bfa",
    0.7:  "#f97373",
    1.0:  "#fbbf24",
}


def build_hotspot_map(
    events: pd.DataFrame,
    cluster_summary: pd.DataFrame | None = None,
    *,
    sample: int = 25000,
) -> folium.Map:
    pts = events.dropna(subset=["latitude", "longitude"])
    if len(pts) > sample:
        pts = pts.sample(sample, random_state=0)

    centre = [float(pts["latitude"].mean()), float(pts["longitude"].mean())]

    fmap = folium.Map(
        location=centre,
        zoom_start=3,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )
    folium.TileLayer(
        tiles="CartoDB dark_matter",
        name="Dark base",
        attr="© CARTO · © OpenStreetMap contributors",
        control=True,
    ).add_to(fmap)
    folium.TileLayer(
        tiles="CartoDB positron",
        name="Light base",
        attr="© CARTO · © OpenStreetMap contributors",
        control=True,
        show=False,
    ).add_to(fmap)

    HeatMap(
        pts[["latitude", "longitude", "severity"]].to_numpy().tolist(),
        radius=10,
        blur=14,
        min_opacity=0.25,
        max_zoom=6,
        gradient=HEAT_GRADIENT,
        name="Severity heatmap",
    ).add_to(fmap)

    if cluster_summary is not None and not cluster_summary.empty:
        mc = MarkerCluster(
            name="Cluster centroids",
            options={
                "showCoverageOnHover": False,
                "spiderfyOnMaxZoom": True,
                "disableClusteringAtZoom": 6,
            },
        ).add_to(fmap)
        max_events = max(int(cluster_summary["events"].max()), 1)
        for _, row in cluster_summary.iterrows():
            ev = int(row["events"])
            sev = float(row["avg_severity"])
            ratio = ev / max_events
            if sev >= 4:
                fill = "#fbbf24"; ring = "#f97373"
            elif sev >= 3:
                fill = "#f97373"; ring = "#a78bfa"
            elif sev >= 2:
                fill = "#a78bfa"; ring = "#38bdf8"
            else:
                fill = "#38bdf8"; ring = "#a78bfa"
            radius = 6 + ratio ** 0.5 * 22
            popup_html = f"""
            <div style="font-family:Inter,Segoe UI,sans-serif;color:#0a0f1f;
                        min-width:220px;padding:4px 2px;">
              <div style="font-size:11px;letter-spacing:.18em;text-transform:uppercase;
                          color:#5b6478;margin-bottom:4px;">Cluster {int(row['cluster'])}</div>
              <div style="font-size:16px;font-weight:600;margin-bottom:8px;">
                  {row['top_region']}</div>
              <div style="display:grid;grid-template-columns:auto auto;gap:4px 14px;font-size:13px;">
                <span style="color:#5b6478;">Events</span><b>{ev:,}</b>
                <span style="color:#5b6478;">Avg severity</span><b>{sev:.2f}</b>
                <span style="color:#5b6478;">First seen</span><span>{row['first_seen']}</span>
                <span style="color:#5b6478;">Last seen</span><span>{row['last_seen']}</span>
              </div>
            </div>
            """
            folium.CircleMarker(
                location=[row["centroid_lat"], row["centroid_lon"]],
                radius=radius,
                color=ring,
                weight=2,
                fill=True,
                fill_color=fill,
                fill_opacity=0.55,
                opacity=0.9,
                popup=folium.Popup(popup_html, max_width=320),
                tooltip=f"{row['top_region']} · {ev:,} events",
            ).add_to(mc)

    Fullscreen(position="topright").add_to(fmap)
    MiniMap(tile_layer="CartoDB dark_matter",
            position="bottomright", toggle_display=True,
            width=140, height=100).add_to(fmap)

    folium.LayerControl(collapsed=True, position="topright").add_to(fmap)

    title_html = """
    <div style="position: fixed; top: 16px; left: 16px; z-index: 9999;
                font-family: Inter, Segoe UI, sans-serif; color: #f0f4fb;
                background: linear-gradient(135deg, rgba(15,22,40,0.85), rgba(10,15,31,0.85));
                border: 1px solid rgba(124,156,220,0.18);
                border-radius: 14px; padding: 14px 18px;
                backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
                box-shadow: 0 12px 40px rgba(0,0,0,0.45); max-width: 360px;">
      <div style="font-size: 10.5px; letter-spacing: 0.22em; text-transform: uppercase;
                  color: #38bdf8; margin-bottom: 4px;">RADAR · GPS INTERFERENCE</div>
      <div style="font-size: 16px; font-weight: 600; letter-spacing: -0.01em;">
        Global Hotspot Map</div>
      <div style="font-size: 11.5px; color: #8896b0; margin-top: 4px;">
        Severity-weighted heatmap · cluster centroids</div>
    </div>
    """
    legend_html = """
    <div style="position: fixed; bottom: 24px; left: 16px; z-index: 9999;
                font-family: Inter, Segoe UI, sans-serif; color: #f0f4fb;
                background: linear-gradient(135deg, rgba(15,22,40,0.85), rgba(10,15,31,0.85));
                border: 1px solid rgba(124,156,220,0.18);
                border-radius: 12px; padding: 10px 14px;
                backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
                box-shadow: 0 12px 40px rgba(0,0,0,0.45);">
      <div style="font-size: 10px; letter-spacing: 0.2em; text-transform: uppercase;
                  color: #5b6478; margin-bottom: 6px;">Severity</div>
      <div style="height: 8px; width: 200px; border-radius: 4px;
                  background: linear-gradient(90deg, #38bdf8, #a78bfa, #f97373, #fbbf24);"></div>
      <div style="display:flex;justify-content:space-between;font-size:10px;
                  color:#8896b0;margin-top:4px;letter-spacing:0.05em;">
        <span>low</span><span>high</span>
      </div>
    </div>
    """
    fmap.get_root().html.add_child(folium.Element(title_html))
    fmap.get_root().html.add_child(folium.Element(legend_html))

    return fmap


def save_map(fmap: folium.Map, out_dir: str | Path, name: str = "hotspot_map.html") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fmap.save(str(path))
    return path
"""Folium-based hotspot map (heatmap + cluster centroids)."""
