"""Loaders for the three real datasets referenced in the synopsis.

Each loader normalises its source into the unified event schema produced by
``synthetic_generator``. The loaders gracefully no-op when the raw files are
absent so the pipeline still runs on synthetic data.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

UNIFIED_COLS = [
    "event_id", "timestamp", "latitude", "longitude", "altitude_ft",
    "source", "severity", "interference_type", "region",
    "aircraft_id", "snr_db", "kp_index",
]


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=UNIFIED_COLS)


def _coerce(df: pd.DataFrame) -> pd.DataFrame:
    for col in UNIFIED_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dt.tz_convert(None)
    return df[UNIFIED_COLS]


# ---------------------------------------------------------------------------
# 1. Mendeley GPS interference dataset (https://data.mendeley.com/datasets/ccdgjcfvn5/1)
# ---------------------------------------------------------------------------

def load_mendeley_interference(raw_dir: Path | str) -> pd.DataFrame:
    """Best-effort loader. The Mendeley dump ships CSV/Excel files of
    ADS-B/GPS-quality observations. We accept any *.csv with lat/lon/time."""
    raw_dir = Path(raw_dir) / "mendeley"
    if not raw_dir.exists():
        return _empty()
    frames: List[pd.DataFrame] = []
    for csv in raw_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv)
        except Exception:
            continue
        cols = {c.lower(): c for c in df.columns}
        lat = cols.get("latitude") or cols.get("lat")
        lon = cols.get("longitude") or cols.get("lon")
        ts = cols.get("timestamp") or cols.get("time") or cols.get("datetime")
        if not (lat and lon and ts):
            continue
        out = pd.DataFrame({
            "timestamp": df[ts],
            "latitude": pd.to_numeric(df[lat], errors="coerce"),
            "longitude": pd.to_numeric(df[lon], errors="coerce"),
            "altitude_ft": pd.to_numeric(df.get(cols.get("altitude", ""), np.nan), errors="coerce"),
            "source": "adsb",
            "severity": pd.to_numeric(df.get(cols.get("severity", ""), 3), errors="coerce").fillna(3).astype(int),
            "interference_type": df.get(cols.get("type", ""), "anomaly"),
            "region": "mendeley",
        })
        frames.append(out)
    if not frames:
        return _empty()
    df = pd.concat(frames, ignore_index=True).dropna(subset=["latitude", "longitude", "timestamp"])
    df["event_id"] = [f"MEN-{i:08d}" for i in range(len(df))]
    return _coerce(df)


# ---------------------------------------------------------------------------
# 2. Aviation Safety Reporting System (Kaggle: andrewda/aviation-safety-reporting-system)
# ---------------------------------------------------------------------------

def load_asrs(raw_dir: Path | str) -> pd.DataFrame:
    """Pulls GPS/navigation incidents from the ASRS narrative dataset.
    We filter narratives mentioning GPS/jamming/spoofing/navigation."""
    raw_dir = Path(raw_dir) / "asrs"
    if not raw_dir.exists():
        return _empty()
    keywords = ("gps", "gnss", "jamm", "spoof", "rnav", "navigation")
    frames: List[pd.DataFrame] = []
    for csv in raw_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv, low_memory=False)
        except Exception:
            continue
        text_col = next((c for c in df.columns if "narrative" in c.lower()), None)
        if text_col is None:
            continue
        mask = df[text_col].astype(str).str.lower().apply(
            lambda s: any(k in s for k in keywords)
        )
        df = df[mask]
        if df.empty:
            continue
        # ASRS lacks coordinates, so we attach NaN — these rows still inform
        # temporal analysis and severity distributions.
        out = pd.DataFrame({
            "timestamp": df.get("Date", df.get("Time / Day", pd.NaT)),
            "latitude": np.nan,
            "longitude": np.nan,
            "altitude_ft": pd.to_numeric(df.get("Altitude", np.nan), errors="coerce"),
            "source": "crowdsource",
            "severity": 3,
            "interference_type": "anomaly",
            "region": "asrs",
        })
        frames.append(out)
    if not frames:
        return _empty()
    df = pd.concat(frames, ignore_index=True)
    df["event_id"] = [f"ASRS-{i:08d}" for i in range(len(df))]
    return _coerce(df)


# ---------------------------------------------------------------------------
# 3. gpsjam.org crowdsourced interference (https://gpsjam.org/)
# ---------------------------------------------------------------------------

def load_gpsjam(raw_dir: Path | str) -> pd.DataFrame:
    """gpsjam.org publishes daily GeoJSON tiles of NIC-degraded aircraft.
    We expect a folder of *.geojson files."""
    raw_dir = Path(raw_dir) / "gpsjam"
    if not raw_dir.exists():
        return _empty()
    try:
        import geopandas as gpd  # local import to keep core deps light
    except ImportError:
        return _empty()
    frames: List[pd.DataFrame] = []
    for gj in raw_dir.glob("*.geojson"):
        try:
            gdf = gpd.read_file(gj)
        except Exception:
            continue
        if gdf.empty:
            continue
        cent = gdf.geometry.centroid
        date = pd.to_datetime(gj.stem, errors="coerce")
        out = pd.DataFrame({
            "timestamp": date if pd.notna(date) else pd.Timestamp.utcnow(),
            "latitude": cent.y.values,
            "longitude": cent.x.values,
            "altitude_ft": np.nan,
            "source": "crowdsource",
            "severity": pd.to_numeric(gdf.get("bad", 1), errors="coerce").fillna(1).clip(1, 5).astype(int),
            "interference_type": "jamming",
            "region": "gpsjam",
        })
        frames.append(out)
    if not frames:
        return _empty()
    df = pd.concat(frames, ignore_index=True)
    df["event_id"] = [f"JAM-{i:08d}" for i in range(len(df))]
    return _coerce(df)


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def load_all_real(raw_dir: Path | str) -> pd.DataFrame:
    parts = [
        load_mendeley_interference(raw_dir),
        load_asrs(raw_dir),
        load_gpsjam(raw_dir),
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return _empty()
    return pd.concat(parts, ignore_index=True)


def merge_with_synthetic(real: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    if real.empty:
        return synthetic
    if synthetic.empty:
        return real
    return pd.concat([real, synthetic], ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def load_or_generate(
    raw_dir: Path | str,
    synthetic_dir: Path | str,
    *,
    n_events: int,
    hotspots,
    start_date: str,
    end_date: str,
    use_synthetic: Optional[bool] = None,
) -> pd.DataFrame:
    """Returns a unified dataframe. If real data is missing or the user
    forces synthetic, generates a synthetic corpus."""
    from .synthetic_generator import generate_events, write_events

    real = load_all_real(raw_dir)
    if use_synthetic is None:
        use_synthetic = real.empty

    if use_synthetic:
        synth = generate_events(n_events, hotspots, start_date, end_date)
        write_events(synth, synthetic_dir)
        return merge_with_synthetic(real, synth)
    return real
