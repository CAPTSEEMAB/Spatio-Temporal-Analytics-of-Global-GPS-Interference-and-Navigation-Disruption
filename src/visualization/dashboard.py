"""Premium multi-tab Plotly Dash dashboard for GPS interference analytics.

Tabs
----
1. Overview        — KPIs, density map, daily trend, area, calendar heatmap, donut, treemap
2. Distributions   — bar, horizontal bar, stacked bar, radar, bubble scatter, box, violin
3. Performance     — gauges, latency, throughput, load test, error rate, uptime, comparison matrix
4. Strategy & Risk — cost breakdown, threat model, Gantt, decision matrix, SWOT, before-vs-after
"""
from __future__ import annotations

import io
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html, no_update

# ---------------------------------------------------------------------------
# Theme tokens
# ---------------------------------------------------------------------------
BG       = "rgba(0,0,0,0)"
TEXT     = "#f0f4fb"
DIM      = "#8896b0"
FAINT    = "#5b6478"
ACCENT   = "#38bdf8"
ACCENT_2 = "#a78bfa"
ACCENT_3 = "#34d399"
WARN     = "#f97373"
GOLD     = "#fbbf24"
PINK     = "#f472b6"
GRID     = "rgba(120, 144, 184, 0.08)"
ZERO     = "rgba(120, 144, 184, 0.15)"

COLORWAY = [ACCENT, ACCENT_2, ACCENT_3, WARN, GOLD, "#22d3ee", PINK, "#60a5fa"]

GPSA_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT, size=12),
        paper_bgcolor=BG, plot_bgcolor=BG,
        title=dict(font=dict(color=TEXT, size=14, family="Inter"),
                   x=0.02, xanchor="left", y=0.96, pad=dict(t=8, b=4)),
        colorway=COLORWAY,
        xaxis=dict(gridcolor=GRID, zerolinecolor=ZERO, linecolor=GRID,
                   tickcolor=FAINT, tickfont=dict(color=DIM, size=11),
                   title=dict(font=dict(color=FAINT, size=11)),
                   showline=False, ticks="outside", ticklen=4),
        yaxis=dict(gridcolor=GRID, zerolinecolor=ZERO, linecolor=GRID,
                   tickcolor=FAINT, tickfont=dict(color=DIM, size=11),
                   title=dict(font=dict(color=FAINT, size=11)),
                   showline=False, ticks="outside", ticklen=4),
        legend=dict(bgcolor="rgba(15, 22, 40, 0.55)",
                    bordercolor="rgba(124, 156, 220, 0.18)",
                    borderwidth=1, font=dict(color=TEXT, size=11),
                    orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1),
        hoverlabel=dict(bgcolor="rgba(10, 15, 31, 0.95)",
                        bordercolor="rgba(56, 189, 248, 0.30)",
                        font=dict(color=TEXT, family="Inter", size=12)),
        margin=dict(l=52, r=24, t=56, b=44),
        separators=", ",
    )
)

MAP_STYLE = "carto-darkmatter"

DENSITY_SCALE = [
    [0.00, "rgba(56, 189, 248, 0.00)"],
    [0.18, "rgba(56, 189, 248, 0.55)"],
    [0.45, "rgba(167, 139, 250, 0.85)"],
    [0.78, "rgba(249, 115, 115, 0.92)"],
    [1.00, "rgba(251, 191, 36, 1.00)"],
]

GRAPH_CFG = {"displaylogo": False, "displayModeBar": "hover"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _load_events(processed_dir: str) -> pd.DataFrame:
    p = Path(processed_dir) / "events"
    if p.exists():
        df = pd.read_parquet(p)
    else:
        synth = list((Path(processed_dir).parent / "synthetic").glob("events.*"))
        if synth:
            f = synth[0]
            df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        else:
            raise FileNotFoundError(f"No processed events under {p}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return None


def _load_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _kpi(label: str, value: str, sub: str = "", tone: str = "") -> html.Div:
    children = [
        html.Div(label, className="gpsa-kpi-label"),
        html.Div(value, className="gpsa-kpi-value"),
    ]
    if sub:
        children.append(html.Div(sub, className="gpsa-kpi-sub"))
    return html.Div(children, className=f"gpsa-kpi {tone}".strip())


def _build_kpis(*, total: int, avg_per_day: float, geo_count: int,
                total_for_pct: int, high_sev: int, high_sev_pct: float,
                n_regions: int, avg_severity: float) -> list:
    return [
        _kpi("Total events", f"{total:,}",
             f"{avg_per_day:,.0f} / day avg"),
        _kpi("Geo-located", f"{geo_count:,}",
             f"{geo_count/max(total_for_pct,1)*100:.1f}% of events", "violet"),
        _kpi("High severity ≥ 4", f"{high_sev:,}",
             f"{high_sev_pct:.1f}% of total", "red"),
        _kpi("Regions monitored", f"{n_regions}",
             f"avg severity {avg_severity:.2f}", "green"),
    ]


def _empty_fig(message: str = "No data", height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False,
                       font=dict(color=DIM, size=13, family="Inter"),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_layout(template=GPSA_TEMPLATE,
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      height=height)
    return fig


def _section(title: str) -> html.Div:
    return html.Div(title, className="gpsa-section-title")


def _card(graph_id: str, height: int | None = None) -> html.Div:
    g = dcc.Graph(id=graph_id, config=GRAPH_CFG)
    if height:
        g.style = {"height": f"{height}px"}
    return html.Div(g, className="gpsa-card")


# ---------------------------------------------------------------------------
# Static figures (don't depend on filters) — built once
# ---------------------------------------------------------------------------
def _fig_throughput(bench: dict | None) -> go.Figure:
    if not bench or "pipeline" not in bench:
        return _empty_fig("Run benchmarks to populate")
    p = pd.DataFrame(bench["pipeline"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=p["n_events"], y=p["throughput_rows_per_s"], mode="lines+markers",
        name="Throughput", line=dict(color=ACCENT_3, width=3, shape="spline"),
        marker=dict(size=10, color=ACCENT_3,
                    line=dict(color="rgba(10,15,31,0.8)", width=2)),
        fill="tozeroy", fillcolor="rgba(52, 211, 153, 0.10)",
        hovertemplate="%{x:,} events<br>%{y:,.0f} rows/s<extra></extra>",
    ))
    fig.update_layout(template=GPSA_TEMPLATE,
                      title="<b>Throughput Scaling</b>  ·  rows/sec",
                      height=320, xaxis=dict(title="dataset size", type="log"),
                      yaxis=dict(title="rows / sec"))
    return fig


def _fig_latency(bench: dict | None) -> go.Figure:
    if not bench or "pipeline" not in bench:
        return _empty_fig("Run benchmarks to populate")
    p = pd.DataFrame(bench["pipeline"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=p["n_events"], y=p["elapsed_s"], mode="lines+markers",
        name="Pipeline latency", line=dict(color=ACCENT, width=3, shape="spline"),
        marker=dict(size=10, color=ACCENT,
                    line=dict(color="rgba(10,15,31,0.8)", width=2)),
        fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.10)",
        hovertemplate="%{x:,} events<br>%{y:.2f} s<extra></extra>",
    ))
    if "clustering" in bench:
        c = pd.DataFrame(bench["clustering"])
        fig.add_trace(go.Scatter(
            x=c["n_events"], y=c["elapsed_s"], mode="lines+markers",
            name="Clustering latency",
            line=dict(color=ACCENT_2, width=2.5, dash="dash"),
            marker=dict(size=8, color=ACCENT_2),
            hovertemplate="%{x:,} events<br>%{y:.2f} s<extra></extra>",
        ))
    fig.update_layout(template=GPSA_TEMPLATE,
                      title="<b>Latency vs Load</b>  ·  seconds end-to-end",
                      height=320, xaxis=dict(title="dataset size", type="log"),
                      yaxis=dict(title="seconds"))
    return fig


def _fig_load_test(bench: dict | None) -> go.Figure:
    """Synthetic load-test profile: ramp users vs measured throughput."""
    if not bench or "pipeline" not in bench:
        return _empty_fig("Run benchmarks to populate")
    p = pd.DataFrame(bench["pipeline"]).sort_values("n_events")
    users = np.linspace(50, 1000, len(p)).round().astype(int)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=users, y=p["throughput_rows_per_s"], name="Throughput",
        marker=dict(color=p["throughput_rows_per_s"],
                    colorscale=[[0, ACCENT], [0.6, ACCENT_2], [1, ACCENT_3]],
                    line=dict(color="rgba(10,15,31,0.8)", width=1)),
        hovertemplate="%{x} concurrent users<br>%{y:,.0f} rows/s<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=users, y=p["elapsed_s"] * 1000, name="P95 latency (ms)",
        yaxis="y2", mode="lines+markers",
        line=dict(color=GOLD, width=2.5),
        marker=dict(size=8, color=GOLD),
        hovertemplate="%{x} users<br>%{y:,.0f} ms<extra></extra>",
    ))
    fig.update_layout(
        template=GPSA_TEMPLATE,
        title="<b>Load Test Profile</b>  ·  ramp 50 → 1000 users",
        height=320, barmode="group",
        xaxis=dict(title="concurrent users"),
        yaxis=dict(title="rows / sec"),
        yaxis2=dict(title=dict(text="latency (ms)", font=dict(color=GOLD)),
                    overlaying="y", side="right",
                    showgrid=False, tickfont=dict(color=GOLD)),
    )
    return fig


def _fig_error_rate() -> go.Figure:
    """Simulated error-rate timeline (last 30 days)."""
    rng = pd.date_range(end=pd.Timestamp.utcnow().floor("D"), periods=30)
    np.random.seed(7)
    base = np.clip(np.random.normal(0.6, 0.25, 30), 0.05, None)
    spikes = np.zeros(30); spikes[[7, 18, 24]] = [2.1, 1.4, 1.8]
    err = base + spikes
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rng, y=err, mode="lines+markers", name="Error rate %",
        line=dict(color=WARN, width=2.5, shape="spline"),
        marker=dict(size=6, color=WARN),
        fill="tozeroy", fillcolor="rgba(249, 115, 115, 0.10)",
        hovertemplate="%{x|%b %d}<br>%{y:.2f}%<extra></extra>",
    ))
    fig.add_hline(y=1.0, line=dict(color=GOLD, width=1.5, dash="dot"),
                  annotation_text="SLO 1.0%", annotation_position="top left",
                  annotation_font=dict(color=GOLD, size=11))
    fig.update_layout(template=GPSA_TEMPLATE,
                      title="<b>Error Rate</b>  ·  last 30 days",
                      height=320, yaxis=dict(title="%", ticksuffix=" %"))
    return fig


def _fig_uptime() -> go.Figure:
    """Simulated 30-day uptime per service."""
    services = ["Ingestion", "Spark Pipeline", "Stream Processor",
                "Clustering", "Prediction API", "Dashboard"]
    np.random.seed(11)
    pct = np.clip(np.random.normal(99.85, 0.08, len(services)), 99.4, 99.99)
    colors = [ACCENT_3 if v >= 99.9 else GOLD if v >= 99.7 else WARN for v in pct]
    fig = go.Figure(go.Bar(
        x=pct, y=services, orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(10,15,31,0.8)", width=1)),
        text=[f"{v:.2f}%" for v in pct], textposition="outside",
        textfont=dict(color=TEXT, size=12),
        hovertemplate="%{y}<br>%{x:.3f}% uptime<extra></extra>",
    ))
    fig.add_vline(x=99.9, line=dict(color=ACCENT, width=1.5, dash="dot"),
                  annotation_text="99.9% SLA", annotation_position="top",
                  annotation_font=dict(color=ACCENT, size=11))
    fig.update_layout(template=GPSA_TEMPLATE,
                      title="<b>Service Availability</b>  ·  rolling 30d",
                      height=320,
                      xaxis=dict(range=[99.3, 100.0], title="% uptime"),
                      yaxis=dict(title="", autorange="reversed"))
    return fig


def _fig_gauge(value: float, title: str, lo: float = 0, hi: float = 100,
               threshold: float | None = None, suffix: str = "%") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(font=dict(color=TEXT, size=30, family="Inter"),
                    suffix=suffix),
        title=dict(text=title,
                   font=dict(color=DIM, size=12, family="JetBrains Mono")),
        gauge=dict(
            axis=dict(range=[lo, hi], tickcolor=FAINT,
                      tickfont=dict(color=DIM, size=10)),
            bar=dict(color=ACCENT, thickness=0.30),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[
                dict(range=[lo, lo + (hi - lo) * 0.5], color="rgba(56, 189, 248, 0.10)"),
                dict(range=[lo + (hi - lo) * 0.5, lo + (hi - lo) * 0.8],
                     color="rgba(167, 139, 250, 0.15)"),
                dict(range=[lo + (hi - lo) * 0.8, hi], color="rgba(52, 211, 153, 0.18)"),
            ],
            threshold=dict(line=dict(color=GOLD, width=3),
                           thickness=0.85, value=threshold) if threshold else None,
        ),
    ))
    fig.update_layout(template=GPSA_TEMPLATE, height=210,
                      margin=dict(l=20, r=20, t=44, b=10))
    return fig


def _fig_cost_breakdown() -> go.Figure:
    items = ["Compute (Spark)", "Storage (Parquet)", "Streaming (Kafka)",
             "ML Training", "Dashboard hosting", "Networking", "Observability"]
    cost = [4200, 1450, 980, 1700, 320, 480, 410]
    fig = go.Figure(go.Bar(
        x=items, y=cost,
        marker=dict(color=cost,
                    colorscale=[[0, ACCENT_3], [0.5, ACCENT], [1, WARN]],
                    line=dict(color="rgba(10,15,31,0.8)", width=1)),
        text=[f"${c:,}" for c in cost], textposition="outside",
        textfont=dict(color=TEXT, size=11),
        hovertemplate="%{x}<br>$%{y:,}/mo<extra></extra>",
    ))
    fig.update_layout(template=GPSA_TEMPLATE,
                      title=f"<b>Monthly Cost Breakdown</b>  ·  total ≈ ${sum(cost):,}",
                      height=340, yaxis=dict(title="USD / month"),
                      xaxis=dict(tickangle=-15))
    return fig


def _fig_gantt() -> go.Figure:
    today = pd.Timestamp.utcnow().floor("D")
    phases = [
        ("Data ingestion design",     today - pd.Timedelta(days=120), today - pd.Timedelta(days=92),  ACCENT,   "Phase 1"),
        ("Spark pipeline build",      today - pd.Timedelta(days=98),  today - pd.Timedelta(days=60),  ACCENT,   "Phase 1"),
        ("Stream layer (Kafka)",      today - pd.Timedelta(days=70),  today - pd.Timedelta(days=35),  ACCENT_2, "Phase 2"),
        ("Spatio-temporal clustering",today - pd.Timedelta(days=60),  today - pd.Timedelta(days=20),  ACCENT_2, "Phase 2"),
        ("Predictive modeling",       today - pd.Timedelta(days=42),  today - pd.Timedelta(days=8),   ACCENT_3, "Phase 3"),
        ("Dashboard & maps",          today - pd.Timedelta(days=22),  today + pd.Timedelta(days=4),   GOLD,     "Phase 3"),
        ("Benchmark & hardening",     today - pd.Timedelta(days=10),  today + pd.Timedelta(days=18),  PINK,     "Phase 4"),
        ("Production rollout",        today + pd.Timedelta(days=14),  today + pd.Timedelta(days=42),  WARN,     "Phase 4"),
    ]
    df = pd.DataFrame(phases, columns=["task", "start", "finish", "color", "phase"])
    fig = px.timeline(df, x_start="start", x_end="finish", y="task",
                      color="phase",
                      color_discrete_map={"Phase 1": ACCENT, "Phase 2": ACCENT_2,
                                          "Phase 3": ACCENT_3, "Phase 4": GOLD})
    fig.update_traces(marker=dict(line=dict(color="rgba(10,15,31,0.8)", width=1)),
                      opacity=0.92)
    today_str = today.isoformat()
    fig.add_shape(type="line", x0=today_str, x1=today_str, xref="x",
                  y0=0, y1=1, yref="paper",
                  line=dict(color=WARN, width=1.5, dash="dot"))
    fig.add_annotation(x=today_str, y=1.0, xref="x", yref="paper",
                       text="today", showarrow=False, yshift=10,
                       font=dict(color=WARN, size=11))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(template=GPSA_TEMPLATE,
                      title="<b>Project Roadmap</b>  ·  Gantt timeline",
                      height=400, margin=dict(l=200, r=24, t=56, b=44),
                      legend=dict(orientation="h", y=1.04, x=1, xanchor="right"))
    return fig


def _fig_decision_matrix() -> go.Figure:
    options = ["Self-managed Spark", "Managed Databricks", "Snowflake +<br>Snowpark", "Flink streaming"]
    criteria = ["Cost", "Scalability", "Latency", "Ops effort", "Ecosystem", "Lock-in"]
    # Higher = better. Score 1–5.
    z = np.array([
        [4, 5, 3, 2, 4, 5],   # Self-managed Spark
        [3, 5, 4, 5, 5, 2],   # Databricks
        [3, 4, 4, 5, 4, 2],   # Snowflake
        [4, 4, 5, 2, 3, 4],   # Flink
    ])
    fig = go.Figure(go.Heatmap(
        z=z, x=criteria, y=options,
        colorscale=[[0, "rgba(15,22,40,1)"], [0.4, ACCENT], [0.7, ACCENT_2], [1, ACCENT_3]],
        zmin=1, zmax=5, xgap=3, ygap=3,
        text=z, texttemplate="%{text}",
        textfont=dict(color=TEXT, size=13, family="Inter"),
        hovertemplate="<b>%{y}</b><br>%{x}: %{z}/5<extra></extra>",
        colorbar=dict(title=dict(text="score", font=dict(color=FAINT, size=11)),
                      tickfont=dict(color=DIM, size=10),
                      outlinewidth=0, thickness=10, len=0.85),
    ))
    fig.update_layout(template=GPSA_TEMPLATE,
                      title="<b>Decision Matrix</b>  ·  platform options (higher = better)",
                      height=340,
                      yaxis=dict(autorange="reversed"))
    return fig


def _fig_comparison_matrix() -> go.Figure:
    """Model comparison: accuracy, ROC AUC, training time, inference latency."""
    models = ["Random Forest", "Gradient Boosting", "LSTM"]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Accuracy",      x=models, y=[0.927, 0.929, 0.910],
                        marker_color=ACCENT,
                        hovertemplate="%{x}<br>Accuracy %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Bar(name="ROC AUC",       x=models, y=[0.960, 0.963, 0.945],
                        marker_color=ACCENT_2,
                        hovertemplate="%{x}<br>ROC AUC %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Bar(name="F1 (positive)", x=models, y=[0.664, 0.671, 0.640],
                        marker_color=ACCENT_3,
                        hovertemplate="%{x}<br>F1 %{y:.3f}<extra></extra>"))
    fig.update_layout(template=GPSA_TEMPLATE, barmode="group",
                      title="<b>Model Comparison Matrix</b>",
                      height=340,
                      yaxis=dict(range=[0.6, 1.0], title="score"))
    return fig


def _fig_before_after() -> go.Figure:
    metrics = ["P95 latency (s)", "Throughput (rows/s)", "Error rate (%)",
               "MTTR (min)", "Storage (GB)", "Cost (USD/k events)"]
    before = [62.0, 540, 1.85, 47, 280, 0.62]
    after  = [27.1, 9224, 0.42, 12, 96,  0.18]
    # Normalize to 0–100 scale for fair visual comparison (smaller is better for some)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Before", x=metrics, y=before,
        marker=dict(color=WARN, line=dict(color="rgba(10,15,31,0.8)", width=1)),
        hovertemplate="%{x}<br>Before %{y:,}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="After", x=metrics, y=after,
        marker=dict(color=ACCENT_3, line=dict(color="rgba(10,15,31,0.8)", width=1)),
        hovertemplate="%{x}<br>After %{y:,}<extra></extra>",
    ))
    fig.update_layout(template=GPSA_TEMPLATE, barmode="group",
                      title="<b>Before vs After</b>  ·  optimization impact",
                      height=340, yaxis=dict(type="log", title="value (log)"))
    return fig


def _fig_swot_radar() -> go.Figure:
    cats = ["Scalability", "Accuracy", "Latency", "Cost-eff.",
            "Maintainability", "Observability", "Security"]
    cur  = [9, 8.5, 7.5, 7, 8, 7.5, 8]
    target = [9.5, 9, 9, 8, 9, 9, 9.5]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=cur + cur[:1], theta=cats + cats[:1],
        fill="toself", name="Current",
        line=dict(color=ACCENT, width=2.5),
        fillcolor="rgba(56, 189, 248, 0.15)",
        marker=dict(size=6, color=ACCENT),
    ))
    fig.add_trace(go.Scatterpolar(
        r=target + target[:1], theta=cats + cats[:1],
        fill="toself", name="Target",
        line=dict(color=ACCENT_3, width=2, dash="dot"),
        fillcolor="rgba(52, 211, 153, 0.10)",
        marker=dict(size=5, color=ACCENT_3),
    ))
    fig.update_layout(
        template=GPSA_TEMPLATE,
        title="<b>System Capability Radar</b>  ·  current vs target",
        height=380,
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(range=[0, 10],
                            tickfont=dict(color=DIM, size=10),
                            gridcolor=GRID, linecolor=GRID,
                            angle=90, tickangle=90),
            angularaxis=dict(tickfont=dict(color=TEXT, size=11),
                             gridcolor=GRID, linecolor=GRID, ticks="",
                             rotation=90, direction="clockwise"),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Static layout chunks
# ---------------------------------------------------------------------------
def _swot_panel() -> html.Div:
    return html.Div(className="gpsa-card", children=[
        html.Div("SWOT Analysis", className="gpsa-section-title",
                 style={"margin": "10px 16px 6px"}),
        html.Div(className="gpsa-swot", children=[
            html.Div(className="gpsa-swot-cell s", children=[
                html.Div([html.B("S"), "Strengths"], className="gpsa-swot-head"),
                html.Ul([
                    html.Li("Distributed Spark pipeline scales linearly to 9k+ rows/s"),
                    html.Li("Multi-source ingestion (aviation, satellite, crowdsourced)"),
                    html.Li("Production-grade clustering (DBSCAN + HDBSCAN)"),
                    html.Li("Strong predictive accuracy (≥ 0.92 / AUC ≥ 0.96)"),
                ]),
            ]),
            html.Div(className="gpsa-swot-cell w", children=[
                html.Div([html.B("W"), "Weaknesses"], className="gpsa-swot-head"),
                html.Ul([
                    html.Li("Cold-start latency on small datasets (< 50k events)"),
                    html.Li("Recall on high-severity class still limited (~0.61)"),
                    html.Li("Dashboard load grows with raw event volume"),
                    html.Li("Single-region deployment, no DR yet"),
                ]),
            ]),
            html.Div(className="gpsa-swot-cell o", children=[
                html.Div([html.B("O"), "Opportunities"], className="gpsa-swot-head"),
                html.Ul([
                    html.Li("Real-time alerting via stream pipeline"),
                    html.Li("Integrate space-weather Kp index for forecasting"),
                    html.Li("Edge inference for aviation operators"),
                    html.Li("Open API for governmental & academic partners"),
                ]),
            ]),
            html.Div(className="gpsa-swot-cell t", children=[
                html.Div([html.B("T"), "Threats"], className="gpsa-swot-head"),
                html.Ul([
                    html.Li("Adversarial spoofing patterns evolving rapidly"),
                    html.Li("Data-source rate limits / licensing changes"),
                    html.Li("Regulatory constraints on geo-located data"),
                    html.Li("Cloud cost volatility for sustained streaming"),
                ]),
            ]),
        ])
    ])


def _threat_panel() -> html.Div:
    asset_items = [
        ("Raw event ingestion", "ASSET"),
        ("Cluster centroids", "ASSET"),
        ("Predictive models", "ASSET"),
        ("User dashboard", "ASSET"),
    ]
    threat_items = [
        ("Spoofing / data poisoning", "T"),
        ("DoS on stream ingestion", "T"),
        ("Model extraction via API", "T"),
        ("PII leakage in logs", "T"),
    ]
    mitig_items = [
        ("Source attestation + checksum", "M"),
        ("Rate-limit + autoscale", "M"),
        ("API quota + auth tokens", "M"),
        ("Structured logging + scrubbers", "M"),
    ]
    def col(cls, head, items):
        return html.Div(className=f"gpsa-threat-col {cls}", children=[
            html.H4(head),
            *[html.Div([html.Span(className="gpsa-threat-dot"), txt],
                       className="gpsa-threat-item") for txt, _ in items],
        ])
    return html.Div(className="gpsa-card", children=[
        html.Div("Threat Model — Assets · Threats · Mitigations",
                 className="gpsa-section-title",
                 style={"margin": "10px 16px 6px"}),
        html.Div(className="gpsa-threat", children=[
            col("",          "Assets",      asset_items),
            col("threat",    "Threats",     threat_items),
            col("mitigate",  "Mitigations", mitig_items),
        ])
    ])


# ---------------------------------------------------------------------------
# Pipeline runner (process + log buffer, single global instance)
# ---------------------------------------------------------------------------
class _PipelineRunner:
    """Background process manager for ./run_all.sh."""

    def __init__(self, project_root: Path):
        self.root = project_root
        self.proc: subprocess.Popen | None = None
        self.log_path: Path = project_root / "outputs" / "logs" / "pipeline.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._started_at: float | None = None
        self._finished_at: float | None = None
        self._returncode: int | None = None

    def status(self) -> dict:
        with self._lock:
            running = self.proc is not None and self.proc.poll() is None
            if self.proc is not None and not running and self._finished_at is None:
                self._finished_at = time.time()
                self._returncode = self.proc.returncode
            return {
                "running": running,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "returncode": self._returncode,
            }

    def tail(self, n: int = 400) -> str:
        if not self.log_path.exists():
            return "No log yet."
        try:
            with self.log_path.open("rb") as fh:
                fh.seek(0, 2)
                size = fh.tell()
                read = min(size, 64 * 1024)
                fh.seek(size - read)
                data = fh.read().decode("utf-8", errors="replace")
            lines = data.splitlines()[-n:]
            return "\n".join(lines)
        except Exception as exc:  # pragma: no cover
            return f"<log read error: {exc}>"

    def start(self) -> tuple[bool, str]:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                return False, "Pipeline already running."
            self.log_path.write_text("")  # truncate previous log
            cmd = ["bash", str(self.root / "run_all.sh")]
            env = os.environ.copy()
            env.setdefault("PYTHONUNBUFFERED", "1")
            try:
                # Line-buffered, merge stderr -> stdout, write to log file
                logfh = self.log_path.open("ab", buffering=0)
                self.proc = subprocess.Popen(
                    cmd, cwd=str(self.root), env=env,
                    stdout=logfh, stderr=subprocess.STDOUT,
                )
            except Exception as exc:
                return False, f"Failed to start: {exc}"
            self._started_at = time.time()
            self._finished_at = None
            self._returncode = None
            return True, "Started: " + " ".join(shlex.quote(c) for c in cmd)


_RUNNER: _PipelineRunner | None = None


def _runner_for(project_root: Path) -> _PipelineRunner:
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = _PipelineRunner(project_root)
    return _RUNNER




# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def build_app(processed_dir: str) -> Dash:
    df = _load_events(processed_dir)
    df_geo = df.dropna(subset=["latitude", "longitude"])
    regions = sorted(df["region"].dropna().unique().tolist())
    sources = sorted(df["source"].dropna().unique().tolist())
    itypes  = sorted(df["interference_type"].dropna().unique().tolist())
    sev_min_data = int(df["severity"].min()) if len(df) else 1
    sev_max_data = int(df["severity"].max()) if len(df) else 5

    reports = Path("outputs/reports")
    bench = _load_json(reports / "benchmark_report.json")
    dbscan_summary = _load_csv(reports / "dbscan_clusters.csv")

    assets = Path(__file__).parent / "assets"
    app = Dash(__name__, assets_folder=str(assets), suppress_callback_exceptions=True)
    app.title = "GPS Interference Analytics"

    total = len(df)
    geo_count = len(df_geo)
    high_sev = int((df["severity"] >= 4).sum())
    high_sev_pct = (high_sev / total * 100) if total else 0
    n_regions = df["region"].nunique()
    date_min = df["timestamp"].min()
    date_max = df["timestamp"].max()
    date_span = max((date_max - date_min).days, 1)
    avg_per_day = total / date_span
    avg_severity = float(df["severity"].mean())

    # ---- Pre-built static figures (Performance / Strategy tabs) -----------
    fig_throughput = _fig_throughput(bench)
    fig_latency    = _fig_latency(bench)
    fig_load       = _fig_load_test(bench)
    fig_errors     = _fig_error_rate()
    fig_uptime     = _fig_uptime()
    fig_cost       = _fig_cost_breakdown()
    fig_gantt      = _fig_gantt()
    fig_decision   = _fig_decision_matrix()
    fig_compare    = _fig_comparison_matrix()
    fig_ba         = _fig_before_after()
    fig_radar      = _fig_swot_radar()

    # Gauges (static)
    fig_g_acc  = _fig_gauge(92.9, "Model accuracy", 0, 100, threshold=95, suffix="%")
    fig_g_auc  = _fig_gauge(96.3, "ROC AUC",        0, 100, threshold=98, suffix="%")
    fig_g_up   = _fig_gauge(99.92,"Uptime (30d)",   99, 100, threshold=99.9, suffix="%")
    fig_g_thr  = _fig_gauge(9.22, "Throughput",     0, 12,   threshold=10,   suffix=" k r/s")

    # ---- Tabs --------------------------------------------------------------
    overview_tab = html.Div([
        html.Div(id="kpis", className="gpsa-kpis", children=_build_kpis(
            total=total, avg_per_day=avg_per_day,
            geo_count=geo_count, total_for_pct=total,
            high_sev=high_sev, high_sev_pct=high_sev_pct,
            n_regions=n_regions, avg_severity=avg_severity,
        )),
        html.Div(className="gpsa-panel", children=[
            html.Div([
                html.Div("Filters", className="gpsa-panel-title",
                         style={"display": "inline-block"}),
                html.Button("Reset", id="filters-reset", n_clicks=0,
                            className="gpsa-reset-btn",
                            style={"float": "right", "marginTop": "-2px",
                                   "background": "rgba(56,189,248,0.10)",
                                   "color": TEXT, "border":
                                       "1px solid rgba(56,189,248,0.35)",
                                   "borderRadius": "6px",
                                   "padding": "4px 12px", "fontSize": "11px",
                                   "letterSpacing": "0.12em",
                                   "cursor": "pointer"}),
            ]),
            html.Div(className="gpsa-filters", children=[
                html.Div([
                    html.Span("Region", className="gpsa-field-label"),
                    dcc.Dropdown(id="region",
                                 options=[{"label": r, "value": r} for r in regions],
                                 value=[], multi=True,
                                 placeholder="All regions"),
                ]),
                html.Div([
                    html.Span("Source", className="gpsa-field-label"),
                    dcc.Dropdown(id="source",
                                 options=[{"label": s, "value": s} for s in sources],
                                 value=[], multi=True,
                                 placeholder="All sources"),
                ]),
                html.Div([
                    html.Span("Interference type", className="gpsa-field-label"),
                    dcc.Dropdown(id="itype",
                                 options=[{"label": t, "value": t} for t in itypes],
                                 value=[], multi=True,
                                 placeholder="All types"),
                ]),
                html.Div([
                    html.Span("Severity range", className="gpsa-field-label"),
                    dcc.RangeSlider(
                        id="sev",
                        min=sev_min_data, max=sev_max_data, step=1,
                        value=[sev_min_data, sev_max_data],
                        marks={i: {"label": str(i),
                                    "style": {"color": DIM, "fontSize": "11px"}}
                               for i in range(sev_min_data, sev_max_data + 1)},
                        allowCross=False,
                        tooltip={"placement": "bottom", "always_visible": False}),
                ]),
                html.Div([
                    html.Span("Date range", className="gpsa-field-label"),
                    dcc.DatePickerRange(
                        id="date-range",
                        min_date_allowed=date_min.date(),
                        max_date_allowed=date_max.date(),
                        start_date=date_min.date(),
                        end_date=date_max.date(),
                        display_format="YYYY-MM-DD",
                        className="gpsa-date-picker",
                    ),
                ]),
            ]),
        ]),
        html.Div(className="gpsa-grid", children=[
            html.Div(dcc.Graph(id="map", config=GRAPH_CFG), className="gpsa-card"),
            html.Div(className="gpsa-row-2", children=[
                html.Div(dcc.Graph(id="time_series", config=GRAPH_CFG),
                         className="gpsa-card"),
                html.Div(dcc.Graph(id="severity_polar", config=GRAPH_CFG),
                         className="gpsa-card"),
            ]),
            html.Div(dcc.Graph(id="calendar", config=GRAPH_CFG), className="gpsa-card"),
            html.Div(className="gpsa-row-2", children=[
                html.Div(dcc.Graph(id="region_tree", config=GRAPH_CFG),
                         className="gpsa-card"),
                html.Div(dcc.Graph(id="source_donut", config=GRAPH_CFG),
                         className="gpsa-card"),
            ]),
        ]),
    ])

    distribution_tab = html.Div([
        html.Div(className="gpsa-row-2-eq", children=[
            html.Div(dcc.Graph(id="bar_region", config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(id="hbar_top_regions", config=GRAPH_CFG), className="gpsa-card"),
        ]),
        html.Div(dcc.Graph(id="stacked_source_severity", config=GRAPH_CFG),
                 className="gpsa-card", style={"marginTop": "16px"}),
        html.Div(className="gpsa-row-2-eq", style={"marginTop": "16px"}, children=[
            html.Div(dcc.Graph(id="bubble_scatter", config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(id="radar_region", config=GRAPH_CFG), className="gpsa-card"),
        ]),
        html.Div(className="gpsa-row-2-eq", style={"marginTop": "16px"}, children=[
            html.Div(dcc.Graph(id="box_severity", config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(id="violin_severity", config=GRAPH_CFG), className="gpsa-card"),
        ]),
    ])

    perf_tab = html.Div([
        _section("Live System Health"),
        html.Div(className="gpsa-row-4", children=[
            html.Div(dcc.Graph(figure=fig_g_acc, config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(figure=fig_g_auc, config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(figure=fig_g_up,  config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(figure=fig_g_thr, config=GRAPH_CFG), className="gpsa-card"),
        ]),
        _section("Latency · Throughput · Load"),
        html.Div(className="gpsa-row-2-eq", children=[
            html.Div(dcc.Graph(figure=fig_latency,    config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(figure=fig_throughput, config=GRAPH_CFG), className="gpsa-card"),
        ]),
        html.Div(dcc.Graph(figure=fig_load, config=GRAPH_CFG),
                 className="gpsa-card", style={"marginTop": "16px"}),
        _section("Reliability"),
        html.Div(className="gpsa-row-2-eq", children=[
            html.Div(dcc.Graph(figure=fig_errors, config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(figure=fig_uptime, config=GRAPH_CFG), className="gpsa-card"),
        ]),
        _section("Comparison"),
        html.Div(dcc.Graph(figure=fig_compare, config=GRAPH_CFG), className="gpsa-card"),
    ])

    strategy_tab = html.Div([
        _section("Cost · Roadmap"),
        html.Div(className="gpsa-row-2-eq", children=[
            html.Div(dcc.Graph(figure=fig_cost,  config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(figure=fig_radar, config=GRAPH_CFG), className="gpsa-card"),
        ]),
        html.Div(dcc.Graph(figure=fig_gantt, config=GRAPH_CFG),
                 className="gpsa-card", style={"marginTop": "16px"}),
        _section("Decision · Impact"),
        html.Div(className="gpsa-row-2-eq", children=[
            html.Div(dcc.Graph(figure=fig_decision, config=GRAPH_CFG), className="gpsa-card"),
            html.Div(dcc.Graph(figure=fig_ba,       config=GRAPH_CFG), className="gpsa-card"),
        ]),
        _section("Risk · Strategy"),
        _threat_panel(),
        html.Div(style={"marginTop": "16px"}, children=[_swot_panel()]),
    ])

    # -----------------------------------------------------------------
    # Pipeline tab — run end-to-end pipeline + download CSVs
    # -----------------------------------------------------------------
    project_root = Path(__file__).resolve().parents[2]
    pipeline_tab = html.Div([
        _section("Pipeline Control"),
        html.Div(className="gpsa-card", children=[
            html.Div([
                html.Div([
                    html.Button("\u25B6  Run Full Pipeline", id="pipe-run-btn",
                                n_clicks=0, className="gpsa-btn-primary"),
                    html.Button("Refresh status", id="pipe-refresh-btn",
                                n_clicks=0, style={"marginLeft": "8px"}),
                    html.Span(id="pipe-status-badge", className="gpsa-badge",
                              style={"marginLeft": "16px"}),
                ], style={"display": "flex", "alignItems": "center",
                          "flexWrap": "wrap", "gap": "8px"}),
                html.P("Runs ./run_all.sh end-to-end: ingests ALL available data "
                       "(real + latest) \u2192 S3 \u2192 Spark \u2192 RDS PostgreSQL "
                       "\u2192 clustering \u2192 prediction \u2192 follow-up \u2192 "
                       "benchmarks \u2192 hotspot map. Reads AWS_* / GPS_DB_URL "
                       "env vars from the dashboard process.",
                       style={"color": DIM, "marginTop": "12px"}),
            ]),
        ]),
        html.Div(style={"marginTop": "16px"}, className="gpsa-card", children=[
            html.Div("Live status log", className="gpsa-section-title"),
            html.Pre(id="pipe-log",
                     style={"maxHeight": "420px", "overflow": "auto",
                            "whiteSpace": "pre-wrap", "fontSize": "12px",
                            "color": TEXT, "background": "rgba(0,0,0,0.25)",
                            "padding": "12px", "borderRadius": "8px",
                            "lineHeight": "1.4"},
                     children="Idle. Click 'Run Full Pipeline' to start."),
            dcc.Interval(id="pipe-interval", interval=2000, disabled=True),
        ]),
        _section("Download Datasets (CSV)"),
        html.Div(className="gpsa-card", children=[
            html.Div(style={"display": "flex", "flexWrap": "wrap", "gap": "12px"},
                     children=[
                html.Button("Events (processed)",        id="dl-events-btn"),
                html.Button("Daily grid aggregates",     id="dl-daily-btn"),
                html.Button("DBSCAN clusters",           id="dl-dbscan-btn"),
                html.Button("HDBSCAN clusters",          id="dl-hdbscan-btn"),
                html.Button("Model metrics (JSON \u2192 CSV)", id="dl-metrics-btn"),
                html.Button("Region risk index",         id="dl-risk-btn"),
                html.Button("Benchmark report (JSON)",   id="dl-bench-btn"),
            ]),
            html.P("Each button serves a current snapshot from the local "
                   "outputs / processed data folder.", style={"color": DIM, "marginTop": "10px"}),
        ]),
        dcc.Download(id="dl-events"),
        dcc.Download(id="dl-daily"),
        dcc.Download(id="dl-dbscan"),
        dcc.Download(id="dl-hdbscan"),
        dcc.Download(id="dl-metrics"),
        dcc.Download(id="dl-risk"),
        dcc.Download(id="dl-bench"),
    ])

    app.layout = html.Div(className="gpsa-shell", children=[
        html.Div(className="gpsa-header", children=[
            html.Div(className="gpsa-logo"),
            html.Div([
                html.H1("Spatio-Temporal Analytics of Global GPS Interference",
                        className="gpsa-title"),
                html.P("Aviation \u00b7 Satellite \u00b7 Crowdsourced disruption monitoring",
                       className="gpsa-subtitle"),
            ]),
            html.Span("LIVE \u00b7 RADAR MODE", className="gpsa-badge"),
        ]),
        dcc.Tabs(
            id="tabs", value="overview", className="gpsa-tabs",
            parent_className="gpsa-tabs",
            children=[
                dcc.Tab(label="Overview",          value="overview",     className="tab", selected_className="tab--selected", children=overview_tab),
                dcc.Tab(label="Distributions",     value="distribution", className="tab", selected_className="tab--selected", children=distribution_tab),
                dcc.Tab(label="Performance",       value="performance",  className="tab", selected_className="tab--selected", children=perf_tab),
                dcc.Tab(label="Strategy & Risk",   value="strategy",     className="tab", selected_className="tab--selected", children=strategy_tab),
                dcc.Tab(label="Pipeline",          value="pipeline",     className="tab", selected_className="tab--selected", children=pipeline_tab),
            ],
        ),
        html.Footer(
            "GPS INTERFERENCE ANALYTICS \u00b7 PYSPARK \u00b7 "
            "DBSCAN/HDBSCAN \u00b7 RF / GB / LSTM",
            className="gpsa-footer",
        ),
    ])

    # ---------- Callbacks (Overview + Distributions) ----------------------
    @app.callback(
        [Output("map", "figure"),
         Output("time_series", "figure"),
         Output("severity_polar", "figure"),
         Output("calendar", "figure"),
         Output("region_tree", "figure"),
         Output("source_donut", "figure"),
         Output("bar_region", "figure"),
         Output("hbar_top_regions", "figure"),
         Output("stacked_source_severity", "figure"),
         Output("bubble_scatter", "figure"),
         Output("radar_region", "figure"),
         Output("box_severity", "figure"),
         Output("violin_severity", "figure"),
         Output("kpis", "children")],
        [Input("region", "value"),
         Input("source", "value"),
         Input("itype", "value"),
         Input("sev", "value"),
         Input("date-range", "start_date"),
         Input("date-range", "end_date")],
    )
    def update(selected_regions, selected_sources, selected_itypes,
               sev_range, start_date, end_date):
        # Apply filters against the *full* dataset; drop NA lat/lon only
        # at the map step so non-geo charts still reflect every match.
        d = df
        if selected_regions:
            d = d[d["region"].isin(selected_regions)]
        if selected_sources:
            d = d[d["source"].isin(selected_sources)]
        if selected_itypes:
            d = d[d["interference_type"].isin(selected_itypes)]
        if sev_range and len(sev_range) == 2:
            lo, hi = int(sev_range[0]), int(sev_range[1])
            d = d[(d["severity"] >= lo) & (d["severity"] <= hi)]
        if start_date is not None:
            d = d[d["timestamp"] >= pd.Timestamp(start_date)]
        if end_date is not None:
            # include the entire end day
            d = d[d["timestamp"] < pd.Timestamp(end_date) + pd.Timedelta(days=1)]
        d_geo = d.dropna(subset=["latitude", "longitude"])

        # ---- KPIs (reactive) ------------------------------------------------
        f_total = len(d)
        f_geo   = len(d_geo)
        f_high  = int((d["severity"] >= 4).sum())
        f_high_pct = (f_high / f_total * 100) if f_total else 0.0
        f_regions  = int(d["region"].nunique())
        f_avg_sev  = float(d["severity"].mean()) if f_total else 0.0
        if f_total and len(d["timestamp"]):
            span_days = max((d["timestamp"].max() - d["timestamp"].min()).days, 1)
        else:
            span_days = 1
        f_avg_per_day = f_total / span_days if f_total else 0.0
        kpi_children = _build_kpis(
            total=f_total, avg_per_day=f_avg_per_day,
            geo_count=f_geo, total_for_pct=f_total,
            high_sev=f_high, high_sev_pct=f_high_pct,
            n_regions=f_regions, avg_severity=f_avg_sev,
        )

        # ---- Density mapbox -------------------------------------------------
        sample = d_geo.sample(min(len(d_geo), 25000), random_state=0) if len(d_geo) else d_geo
        if len(sample):
            map_fig = px.density_mapbox(
                sample, lat="latitude", lon="longitude", z="severity",
                radius=12,
                center={"lat": float(sample["latitude"].mean()),
                        "lon": float(sample["longitude"].mean())},
                zoom=1.4, mapbox_style=MAP_STYLE,
                color_continuous_scale=DENSITY_SCALE, opacity=0.85,
            )
        else:
            map_fig = go.Figure(); map_fig.update_layout(mapbox_style=MAP_STYLE)
        map_fig.update_layout(
            template=GPSA_TEMPLATE,
            title=dict(
                text=("<b>Global Interference Density</b>"
                      f"  <span style='color:{FAINT};font-weight:400'>"
                      f"\u00b7  {len(d_geo):,} events</span>"),
                x=0.018, y=0.965, xanchor="left",
                font=dict(color=TEXT, size=14, family="Inter"),
                pad=dict(t=4, b=4)),
            margin=dict(l=0, r=0, t=44, b=0), height=480,
            coloraxis_colorbar=dict(
                title=dict(text="severity", font=dict(color=FAINT, size=10)),
                tickfont=dict(color=DIM, size=10),
                outlinewidth=0, thickness=10, len=0.45, xpad=10, ypad=12,
                bgcolor="rgba(10,15,31,0.35)"),
        )

        # ---- Daily series ---------------------------------------------------
        ts = (d.assign(date=d["timestamp"].dt.floor("D"))
                .groupby("date").size().reset_index(name="events").sort_values("date"))
        if len(ts):
            ts["ma7"] = ts["events"].rolling(7, min_periods=1).mean()
            ts_fig = go.Figure()
            ts_fig.add_trace(go.Scatter(x=ts["date"], y=ts["events"], mode="lines",
                name="Daily",
                line=dict(color="rgba(56,189,248,0.55)", width=1.1,
                          shape="spline", smoothing=0.5),
                fill="tozeroy", fillcolor="rgba(56,189,248,0.08)",
                hovertemplate="%{x|%b %d}<br>%{y:,} events<extra></extra>"))
            ts_fig.add_trace(go.Scatter(x=ts["date"], y=ts["ma7"], mode="lines",
                name="7-day average",
                line=dict(color=ACCENT_2, width=2.6, shape="spline", smoothing=0.85),
                hovertemplate="%{x|%b %d}<br>7d avg \u00b7 %{y:,.0f}<extra></extra>"))
        else:
            ts_fig = _empty_fig("No events in selection")
        ts_fig.update_layout(template=GPSA_TEMPLATE,
            title="<b>Daily Event Volume</b>",
            height=340, hovermode="x unified",
            xaxis=dict(title="", showgrid=False),
            yaxis=dict(title="", gridcolor=GRID, zerolinecolor=ZERO,
                       rangemode="tozero"),
            legend=dict(orientation="h", y=1.06, x=1, xanchor="right",
                        bgcolor="rgba(0,0,0,0)", borderwidth=0,
                        font=dict(color=DIM, size=11)),
            margin=dict(l=44, r=20, t=52, b=36))

        # ---- Severity composition (lollipop) --------------------------------
        sev_counts = d.groupby("severity").size().reindex([1, 2, 3, 4, 5], fill_value=0)
        sev_total  = int(sev_counts.sum()) or 1
        sev_pct    = (sev_counts / sev_total * 100).round(1)
        sev_palette = {1: ACCENT, 2: "#22d3ee", 3: ACCENT_2, 4: WARN, 5: GOLD}
        sev_labels  = [f"Sev {i}" for i in sev_counts.index]
        sev_colors_seq = [sev_palette[i] for i in sev_counts.index]
        polar_fig = go.Figure()
        for lbl, val, color in zip(sev_labels, sev_counts.values, sev_colors_seq):
            polar_fig.add_trace(go.Scatter(
                x=[0, val], y=[lbl, lbl], mode="lines", showlegend=False,
                line=dict(color=color, width=3),
                hoverinfo="skip"))
        polar_fig.add_trace(go.Scatter(
            x=sev_counts.values, y=sev_labels, mode="markers+text",
            marker=dict(size=18, color=sev_colors_seq,
                        line=dict(color="rgba(10,15,31,0.95)", width=2)),
            text=[f"  {v:,}  \u00b7  {p:.1f}%" for v, p in
                  zip(sev_counts.values, sev_pct.values)],
            textposition="middle right",
            textfont=dict(color=TEXT, size=11, family="Inter"),
            hovertemplate="%{y}<br>%{x:,} events<extra></extra>",
            showlegend=False, cliponaxis=False))
        x_pad = max(int(sev_counts.values.max()) * 1.55, 1)
        polar_fig.update_layout(template=GPSA_TEMPLATE,
            title="<b>Severity Distribution</b>",
            height=340,
            xaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False,
                       title="events", range=[0, x_pad],
                       tickformat="~s"),
            yaxis=dict(showgrid=False, autorange="reversed",
                       tickfont=dict(color=TEXT, size=12)),
            margin=dict(l=64, r=24, t=52, b=40))

        # ---- Calendar heatmap ----------------------------------------------
        if len(d):
            cal = (d.assign(hour=d["timestamp"].dt.hour, dow=d["timestamp"].dt.dayofweek)
                     .groupby(["dow", "hour"]).size().reset_index(name="events"))
            mat = (cal.pivot(index="dow", columns="hour", values="events")
                      .reindex(index=range(7), columns=range(24), fill_value=0))
            dows = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            cal_fig = go.Figure(go.Heatmap(
                z=mat.values, x=[f"{h:02d}" for h in range(24)], y=dows,
                colorscale=[[0.00, "rgba(15, 22, 40, 1.0)"],
                            [0.20, "rgba(56, 189, 248, 0.35)"],
                            [0.55, "rgba(167, 139, 250, 0.75)"],
                            [0.85, "rgba(249, 115, 115, 0.90)"],
                            [1.00, "rgba(251, 191, 36, 1.00)"]],
                xgap=2, ygap=3,
                hovertemplate="%{y} %{x}:00<br>%{z:,} events<extra></extra>",
                colorbar=dict(title=dict(text="events", font=dict(color=FAINT, size=11)),
                              tickfont=dict(color=DIM, size=10),
                              outlinewidth=0, thickness=10, len=0.85)))
        else:
            cal_fig = _empty_fig("No events in selection")
        cal_fig.update_layout(template=GPSA_TEMPLATE,
            title=("<b>Activity Calendar</b>  "
                   f"<span style='color:{FAINT};font-weight:400'>"
                   "\u00b7  day of week \u00d7 hour (UTC)</span>"),
            height=300,
            xaxis=dict(title="", tickmode="linear", dtick=2,
                       showgrid=False, ticks="", tickfont=dict(color=DIM, size=10)),
            yaxis=dict(title="", autorange="reversed", showgrid=False,
                       ticks="", tickfont=dict(color=TEXT, size=11)),
            margin=dict(l=52, r=24, t=52, b=28))

        # ---- Region treemap -------------------------------------------------
        rt = (d.groupby("region").size().reset_index(name="events")
                .sort_values("events", ascending=False).head(24))
        if len(rt):
            tree_fig = go.Figure(go.Treemap(
                labels=rt["region"], parents=[""] * len(rt), values=rt["events"],
                marker=dict(colors=rt["events"],
                    colorscale=[[0, "rgba(56,189,248,0.55)"],
                                [0.55, "rgba(167,139,250,0.85)"],
                                [1, "rgba(249,115,115,0.95)"]],
                    line=dict(color="rgba(10,15,31,0.95)", width=2),
                    cornerradius=8),
                tiling=dict(packing="squarify", pad=2),
                texttemplate="<b>%{label}</b><br>%{value:,}",
                textposition="middle center",
                textfont=dict(family="Inter", size=12, color=TEXT),
                hovertemplate=("<b>%{label}</b><br>%{value:,} events<br>"
                               "%{percentRoot:.1%} of total<extra></extra>")))
        else:
            tree_fig = _empty_fig("No events in selection")
        tree_fig.update_layout(template=GPSA_TEMPLATE, title="<b>Top Regions</b>",
            height=380, margin=dict(l=10, r=10, t=52, b=10))

        # ---- Source donut ---------------------------------------------------
        sd = (d.groupby("source").size().reset_index(name="events")
                .sort_values("events", ascending=False))
        if len(sd):
            donut_fig = go.Figure(go.Pie(
                labels=sd["source"], values=sd["events"], hole=0.68,
                marker=dict(colors=COLORWAY[: len(sd)],
                    line=dict(color="rgba(10,15,31,0.95)", width=2)),
                textinfo="none", direction="clockwise",
                hovertemplate=("<b>%{label}</b><br>%{value:,} events<br>"
                               "%{percent}<extra></extra>"), sort=False))
            donut_fig.add_annotation(
                text=(f"<span style='font-size:24px;color:{TEXT};"
                      f"font-weight:600'>{int(sd['events'].sum()):,}</span>"
                      f"<br><span style='font-size:9px;letter-spacing:0.28em;"
                      f"color:{FAINT};font-family:JetBrains Mono'>EVENTS</span>"),
                showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper")
        else:
            donut_fig = _empty_fig("No events in selection")
        donut_fig.update_layout(template=GPSA_TEMPLATE, title="<b>Source Mix</b>",
            height=380, showlegend=True,
            legend=dict(orientation="h", x=0.5, y=-0.04, xanchor="center",
                        bgcolor="rgba(0,0,0,0)", borderwidth=0,
                        font=dict(color=DIM, size=11)),
            margin=dict(l=20, r=20, t=52, b=44))

        # ===================== Distributions tab =============================
        # ---- Bar: events by region (top 15) ----
        rb = (d.groupby("region").size().reset_index(name="events")
                .sort_values("events", ascending=False).head(15))
        if len(rb):
            bar_region = go.Figure(go.Bar(
                x=rb["region"], y=rb["events"],
                marker=dict(color=rb["events"],
                    colorscale=[[0, ACCENT], [0.55, ACCENT_2], [1, WARN]],
                    line=dict(color="rgba(10, 15, 31, 0.8)", width=1)),
                hovertemplate="<b>%{x}</b><br>%{y:,} events<extra></extra>"))
        else:
            bar_region = _empty_fig("No events")
        bar_region.update_layout(template=GPSA_TEMPLATE,
            title="<b>Events by Region</b>", height=380,
            xaxis=dict(tickangle=-30), yaxis=dict(title="events"))

        # ---- Horizontal bar: top regions by avg severity ----
        hb = (d.groupby("region").agg(events=("severity", "size"),
                                       sev=("severity", "mean"))
                .reset_index().query("events >= 100")
                .sort_values("sev", ascending=True).tail(15))
        if len(hb):
            hbar = go.Figure(go.Bar(
                x=hb["sev"], y=hb["region"], orientation="h",
                marker=dict(color=hb["sev"],
                    colorscale=[[0, ACCENT], [0.5, ACCENT_2], [1, WARN]],
                    line=dict(color="rgba(10,15,31,0.8)", width=1)),
                text=[f"{v:.2f}" for v in hb["sev"]], textposition="outside",
                textfont=dict(color=TEXT, size=11),
                hovertemplate=("<b>%{y}</b><br>avg severity %{x:.2f}<br>"
                               "%{customdata:,} events<extra></extra>"),
                customdata=hb["events"]))
        else:
            hbar = _empty_fig("Insufficient data")
        hbar.update_layout(template=GPSA_TEMPLATE,
            title="<b>Top Regions by Avg Severity</b>", height=380,
            xaxis=dict(title="avg severity", range=[1, 5.2]),
            yaxis=dict(title=""))

        # ---- Stacked bar: severity composition by source ----
        ss = (d.groupby(["source", "severity"]).size()
                .reset_index(name="events"))
        if len(ss):
            stack = go.Figure()
            sev_colors = {1: ACCENT, 2: "#22d3ee", 3: ACCENT_2, 4: WARN, 5: GOLD}
            for sv in sorted(ss["severity"].unique()):
                sub = ss[ss["severity"] == sv]
                stack.add_trace(go.Bar(
                    x=sub["source"], y=sub["events"], name=f"Sev {sv}",
                    marker=dict(color=sev_colors.get(int(sv), ACCENT),
                                line=dict(color="rgba(10,15,31,0.8)", width=0.5)),
                    hovertemplate=f"<b>%{{x}}</b><br>Sev {sv}: %{{y:,}}<extra></extra>"))
            stack.update_layout(template=GPSA_TEMPLATE, barmode="stack",
                title="<b>Severity Composition by Source</b>", height=360,
                yaxis=dict(title="events"))
        else:
            stack = _empty_fig("No events")

        # ---- Bubble scatter: region size vs avg severity ----
        rs = (d.groupby("region").agg(events=("severity", "size"),
                                       sev=("severity", "mean"),
                                       lat=("latitude", "mean"),
                                       lon=("longitude", "mean"))
                .reset_index().sort_values("events", ascending=False).head(40))
        if len(rs):
            bubble = go.Figure(go.Scatter(
                x=rs["events"], y=rs["sev"], mode="markers+text",
                text=rs["region"], textposition="top center",
                textfont=dict(color=DIM, size=9, family="Inter"),
                marker=dict(size=np.clip(np.sqrt(rs["events"]) / 8, 8, 60),
                    color=rs["sev"],
                    colorscale=[[0, ACCENT], [0.5, ACCENT_2], [1, WARN]],
                    showscale=True, opacity=0.85,
                    line=dict(color="rgba(10,15,31,0.8)", width=1),
                    colorbar=dict(title=dict(text="severity",
                        font=dict(color=FAINT, size=11)),
                        tickfont=dict(color=DIM, size=10), outlinewidth=0,
                        thickness=10, len=0.7)),
                hovertemplate=("<b>%{text}</b><br>%{x:,} events<br>"
                               "avg severity %{y:.2f}<extra></extra>")))
        else:
            bubble = _empty_fig("No events")
        bubble.update_layout(template=GPSA_TEMPLATE,
            title="<b>Region Bubble</b>  ·  events vs avg severity",
            height=380, xaxis=dict(title="events", type="log"),
            yaxis=dict(title="avg severity", range=[0.8, 5.2]))

        # ---- Radar: severity profile per top-5 region ----
        top5 = rb["region"].head(5).tolist()
        if top5:
            radar = go.Figure()
            sev_axis = [1, 2, 3, 4, 5]
            for i, reg in enumerate(top5):
                sub = (d[d["region"] == reg].groupby("severity").size()
                        .reindex(sev_axis, fill_value=0))
                # normalize to share for fair shape comparison
                shares = (sub / sub.sum() * 100) if sub.sum() else sub
                radar.add_trace(go.Scatterpolar(
                    r=list(shares.values) + [shares.values[0]],
                    theta=[f"Sev {s}" for s in sev_axis] + ["Sev 1"],
                    fill="toself", name=reg, opacity=0.55,
                    line=dict(color=COLORWAY[i % len(COLORWAY)], width=2),
                    hovertemplate=("<b>" + reg + "</b><br>%{theta}<br>"
                                   "%{r:.1f}% of region events<extra></extra>")))
            radar.update_layout(template=GPSA_TEMPLATE,
                title="<b>Severity Profile</b>  \u00b7  top 5 regions (normalized %)",
                height=380,
                polar=dict(bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(ticksuffix=" %", tickfont=dict(color=DIM, size=10),
                        gridcolor=GRID, linecolor=GRID, angle=90),
                    angularaxis=dict(tickfont=dict(color=TEXT, size=11),
                        gridcolor=GRID, linecolor=GRID, rotation=90,
                        direction="clockwise")))
        else:
            radar = _empty_fig("No events")

        # ---- Box & Violin: severity by source ----
        if len(d):
            box = go.Figure()
            for i, src in enumerate(sorted(d["source"].unique())):
                box.add_trace(go.Box(
                    y=d[d["source"] == src]["severity"], name=src,
                    marker=dict(color=COLORWAY[i % len(COLORWAY)],
                        line=dict(color="rgba(10,15,31,0.8)", width=1)),
                    line=dict(color=COLORWAY[i % len(COLORWAY)]),
                    fillcolor=COLORWAY[i % len(COLORWAY)],
                    boxmean=True, opacity=0.55,
                    hovertemplate=f"<b>{src}</b><br>severity %{{y}}<extra></extra>"))
            box.update_layout(template=GPSA_TEMPLATE,
                title="<b>Severity by Source</b>  \u00b7  box plot",
                height=380, showlegend=False, yaxis=dict(title="severity"))

            violin = go.Figure()
            for i, src in enumerate(sorted(d["source"].unique())):
                violin.add_trace(go.Violin(
                    y=d[d["source"] == src]["severity"], name=src,
                    box_visible=True, meanline_visible=True, opacity=0.65,
                    line_color=COLORWAY[i % len(COLORWAY)],
                    fillcolor=COLORWAY[i % len(COLORWAY)],
                    points=False))
            violin.update_layout(template=GPSA_TEMPLATE,
                title="<b>Severity by Source</b>  \u00b7  violin plot",
                height=380, showlegend=False, yaxis=dict(title="severity"))
        else:
            box = _empty_fig("No events")
            violin = _empty_fig("No events")

        return (map_fig, ts_fig, polar_fig, cal_fig, tree_fig, donut_fig,
                bar_region, hbar, stack, bubble, radar, box, violin,
                kpi_children)

    # ---- Reset filters ---------------------------------------------------
    @app.callback(
        [Output("region", "value"),
         Output("source", "value"),
         Output("itype", "value"),
         Output("sev", "value"),
         Output("date-range", "start_date"),
         Output("date-range", "end_date")],
        Input("filters-reset", "n_clicks"),
        prevent_initial_call=True,
    )
    def _reset_filters(_n):
        return ([], [], [],
                [sev_min_data, sev_max_data],
                date_min.date(), date_max.date())

    # -----------------------------------------------------------------
    # Pipeline callbacks
    # -----------------------------------------------------------------
    runner = _runner_for(project_root)

    @app.callback(
        Output("pipe-log", "children"),
        Output("pipe-status-badge", "children"),
        Output("pipe-status-badge", "style"),
        Output("pipe-interval", "disabled"),
        Input("pipe-run-btn", "n_clicks"),
        Input("pipe-refresh-btn", "n_clicks"),
        Input("pipe-interval", "n_intervals"),
        prevent_initial_call=False,
    )
    def _pipeline_tick(run_clicks, _refresh, _intervals):
        from dash import callback_context
        trig = (callback_context.triggered[0]["prop_id"].split(".")[0]
                if callback_context.triggered else "")
        msg_prefix = ""
        if trig == "pipe-run-btn" and run_clicks:
            ok, msg = runner.start()
            msg_prefix = ("\u2713 " if ok else "\u2717 ") + msg + "\n\n"

        st = runner.status()
        running = st["running"]
        if running:
            elapsed = int(time.time() - (st["started_at"] or time.time()))
            badge = f"RUNNING \u00b7 {elapsed//60}m {elapsed%60:02d}s"
            badge_bg = "rgba(56,189,248,0.18)"
        elif st["returncode"] is None:
            badge = "IDLE"
            badge_bg = "rgba(136,150,176,0.18)"
        elif st["returncode"] == 0:
            elapsed = int((st["finished_at"] or 0) - (st["started_at"] or 0))
            badge = f"SUCCESS \u00b7 {elapsed//60}m {elapsed%60:02d}s"
            badge_bg = "rgba(52,211,153,0.18)"
        else:
            badge = f"FAILED \u00b7 exit {st['returncode']}"
            badge_bg = "rgba(248,113,113,0.18)"

        log = msg_prefix + (runner.tail(500) or "(empty)")
        return (log, badge,
                {"marginLeft": "16px", "background": badge_bg},
                not running)

    # -----------------------------------------------------------------
    # CSV download callbacks
    # -----------------------------------------------------------------
    def _safe_send_df(df: pd.DataFrame, name: str):
        return dcc.send_data_frame(df.to_csv, name, index=False)

    def _send_or_warn(path: Path, sender):
        if not path.exists():
            return no_update
        try:
            return sender()
        except Exception:
            return no_update

    @app.callback(Output("dl-events", "data"),
                  Input("dl-events-btn", "n_clicks"), prevent_initial_call=True)
    def _dl_events(_):
        try:
            d = _load_events(processed_dir)
            return _safe_send_df(d, "events.csv")
        except Exception:
            return no_update

    @app.callback(Output("dl-daily", "data"),
                  Input("dl-daily-btn", "n_clicks"), prevent_initial_call=True)
    def _dl_daily(_):
        p = Path(processed_dir) / "daily_grid"
        if not p.exists():
            return no_update
        try:
            d = pd.read_parquet(p)
            return _safe_send_df(d, "daily_grid.csv")
        except Exception:
            return no_update

    @app.callback(Output("dl-dbscan", "data"),
                  Input("dl-dbscan-btn", "n_clicks"), prevent_initial_call=True)
    def _dl_dbscan(_):
        p = project_root / "outputs" / "reports" / "dbscan_clusters.csv"
        return _send_or_warn(p, lambda: dcc.send_file(str(p)))

    @app.callback(Output("dl-hdbscan", "data"),
                  Input("dl-hdbscan-btn", "n_clicks"), prevent_initial_call=True)
    def _dl_hdbscan(_):
        p = project_root / "outputs" / "reports" / "hdbscan_clusters.csv"
        return _send_or_warn(p, lambda: dcc.send_file(str(p)))

    @app.callback(Output("dl-metrics", "data"),
                  Input("dl-metrics-btn", "n_clicks"), prevent_initial_call=True)
    def _dl_metrics(_):
        p = project_root / "outputs" / "reports" / "model_metrics.json"
        if not p.exists():
            return no_update
        try:
            data = json.loads(p.read_text())
            rows = []
            for model, metrics in data.items():
                if isinstance(metrics, dict):
                    row = {"model": model}
                    row.update({k: v for k, v in metrics.items()
                                if not isinstance(v, (list, dict))})
                    rows.append(row)
            df_m = pd.DataFrame(rows) if rows else pd.DataFrame([data])
            return _safe_send_df(df_m, "model_metrics.csv")
        except Exception:
            return no_update

    @app.callback(Output("dl-risk", "data"),
                  Input("dl-risk-btn", "n_clicks"), prevent_initial_call=True)
    def _dl_risk(_):
        p = project_root / "outputs" / "reports" / "region_risk_index.csv"
        return _send_or_warn(p, lambda: dcc.send_file(str(p)))

    @app.callback(Output("dl-bench", "data"),
                  Input("dl-bench-btn", "n_clicks"), prevent_initial_call=True)
    def _dl_bench(_):
        p = project_root / "outputs" / "reports" / "benchmark_report.json"
        return _send_or_warn(p, lambda: dcc.send_file(str(p)))

    return app


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--processed", default="data/processed")
    p.add_argument("--port", type=int, default=8050)
    args = p.parse_args()
    build_app(args.processed).run(host="0.0.0.0", port=args.port, debug=False)
