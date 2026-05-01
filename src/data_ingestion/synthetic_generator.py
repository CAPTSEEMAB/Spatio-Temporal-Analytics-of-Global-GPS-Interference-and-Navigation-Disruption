"""Synthetic generator producing a unified GPS-interference event corpus.

The synopsis lists three real datasets (Mendeley GPS interference, ASRS, gpsjam.org).
When the user has not yet downloaded them, this module produces a
statistically realistic stand-in so the *entire* pipeline (ingestion ->
distributed processing -> clustering -> prediction -> dashboard) can run.

Schema (single event row) -- aligned with the real-data loaders:
    event_id           str
    timestamp          datetime64[ns]   UTC
    latitude           float            degrees
    longitude          float            degrees
    altitude_ft        float            (NaN for ground reports)
    source             str              {"adsb", "satellite", "crowdsource"}
    severity           int              1..5
    interference_type  str              {"jamming","spoofing","outage","anomaly"}
    region             str              hotspot name or "background"
    aircraft_id        str              optional
    snr_db             float            signal-to-noise ratio (satellite only)
    kp_index           float            geomagnetic / ionospheric proxy
"""
from __future__ import annotations

import math
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088


def _km_to_deg(km: float) -> float:
    return km / 111.0


def _sample_hotspot(rng: np.random.Generator, hotspot: Dict, n: int) -> pd.DataFrame:
    """Sample n events around a hotspot using a 2D Gaussian on lat/lon."""
    sigma_deg = _km_to_deg(hotspot["radius_km"]) / 2.5
    lat = rng.normal(hotspot["lat"], sigma_deg, n)
    lon = rng.normal(hotspot["lon"], sigma_deg / max(math.cos(math.radians(hotspot["lat"])), 0.1), n)
    return pd.DataFrame({
        "latitude": lat,
        "longitude": lon,
        "region": hotspot["name"],
    })


def _sample_background(rng: np.random.Generator, n: int) -> pd.DataFrame:
    # Weighted toward populated/aviation-busy bands (-60..70 lat).
    lat = rng.uniform(-60, 70, n)
    lon = rng.uniform(-180, 180, n)
    return pd.DataFrame({"latitude": lat, "longitude": lon, "region": "background"})


def generate_events(
    n_events: int,
    hotspots: List[Dict],
    start_date: str,
    end_date: str,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Allocate counts per hotspot vs. background using listed intensities.
    intensities = np.array([h["intensity"] for h in hotspots], dtype=float)
    bg_weight = max(1.0 - intensities.sum(), 0.05)
    weights = np.append(intensities, bg_weight)
    weights = weights / weights.sum()
    counts = rng.multinomial(n_events, weights)

    frames = [_sample_hotspot(rng, h, int(c)) for h, c in zip(hotspots, counts[:-1])]
    frames.append(_sample_background(rng, int(counts[-1])))
    df = pd.concat(frames, ignore_index=True)

    # Time stamps biased toward later dates (escalation trend in conflict zones).
    t0 = pd.Timestamp(start_date).value
    t1 = pd.Timestamp(end_date).value
    skew = rng.beta(2.0, 1.4, len(df))  # right-skewed -> recent bias
    ts_ns = (t0 + skew * (t1 - t0)).astype("int64")
    df["timestamp"] = pd.to_datetime(ts_ns, utc=True).tz_convert(None)

    # Source mix per synopsis (ADS-B dominant, satellite, crowdsource).
    df["source"] = rng.choice(
        ["adsb", "satellite", "crowdsource"], size=len(df), p=[0.55, 0.25, 0.20]
    )

    # Severity higher inside hotspots.
    base_sev = rng.integers(1, 4, len(df))
    boost = (df["region"] != "background").astype(int) * rng.integers(0, 3, len(df))
    df["severity"] = np.clip(base_sev + boost, 1, 5).astype(int)

    df["interference_type"] = rng.choice(
        ["jamming", "spoofing", "outage", "anomaly"],
        size=len(df),
        p=[0.45, 0.25, 0.20, 0.10],
    )

    df["altitude_ft"] = np.where(
        df["source"] == "adsb",
        rng.normal(33000, 8000, len(df)).clip(1000, 45000),
        np.nan,
    )
    df["aircraft_id"] = np.where(
        df["source"] == "adsb",
        ["AC" + format(int(x), "06d") for x in rng.integers(0, 50000, len(df))],
        None,
    )
    df["snr_db"] = np.where(
        df["source"] == "satellite",
        rng.normal(35, 10, len(df)).clip(0, 60),
        np.nan,
    )

    # Geomagnetic / ionospheric proxy (Kp index 0..9, modest day-to-day correlation).
    days = (df["timestamp"].dt.floor("D").astype("int64") // 10**9 // 86400).to_numpy()
    unique_days, inverse = np.unique(days, return_inverse=True)
    kp_per_day = rng.gamma(2.0, 1.0, len(unique_days)).clip(0, 9)
    df["kp_index"] = kp_per_day[inverse]

    df["event_id"] = [uuid.uuid4().hex for _ in range(len(df))]

    return df.sort_values("timestamp").reset_index(drop=True)


def write_events(df: pd.DataFrame, out_dir: Path | str, fmt: str = "parquet") -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        path = out_dir / "events.parquet"
        # Spark cannot read Parquet with nanosecond timestamps; coerce to
        # microseconds so the file is portable across engines.
        df.to_parquet(path, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)
    elif fmt == "csv":
        path = out_dir / "events.csv"
        df.to_csv(path, index=False)
    else:
        raise ValueError(f"Unsupported format: {fmt}")
    return path


if __name__ == "__main__":  # pragma: no cover - manual invocation
    from ..utils import load_config, get_logger

    cfg = load_config()
    log = get_logger("synthetic")
    df = generate_events(
        n_events=cfg["synthetic"]["n_events"],
        hotspots=cfg["synthetic"]["hotspots"],
        start_date=cfg["synthetic"]["start_date"],
        end_date=cfg["synthetic"]["end_date"],
    )
    out = write_events(df, cfg["paths"]["synthetic_dir"])
    log.info("Wrote %d synthetic events to %s", len(df), out)
