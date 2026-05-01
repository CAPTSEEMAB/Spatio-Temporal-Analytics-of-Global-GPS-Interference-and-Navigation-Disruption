"""Spatio-temporal clustering using DBSCAN and HDBSCAN.

Both algorithms are explicitly named in the synopsis. DBSCAN uses the
haversine metric (distance in radians on the unit sphere) so the ``eps``
parameter is a real geographic distance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

EARTH_RADIUS_KM = 6371.0088


@dataclass
class ClusterResult:
    labels: np.ndarray
    n_clusters: int
    n_noise: int
    summary: pd.DataFrame  # one row per cluster


def _to_radians(latlon: np.ndarray) -> np.ndarray:
    return np.radians(latlon)


def run_dbscan(
    df: pd.DataFrame,
    eps_km: float = 75.0,
    min_samples: int = 25,
) -> ClusterResult:
    coords = df[["latitude", "longitude"]].dropna().to_numpy()
    if len(coords) == 0:
        return ClusterResult(np.array([]), 0, 0, pd.DataFrame())
    rad = _to_radians(coords)
    eps_rad = eps_km / EARTH_RADIUS_KM
    model = DBSCAN(
        eps=eps_rad,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree",
        n_jobs=-1,
    )
    labels = model.fit_predict(rad)
    return _summarise(df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True), labels, "dbscan")


def run_hdbscan(
    df: pd.DataFrame,
    min_cluster_size: int = 50,
    min_samples: Optional[int] = 10,
) -> ClusterResult:
    try:
        import hdbscan
    except ImportError as exc:  # pragma: no cover - environment specific
        raise ImportError("Install the 'hdbscan' package to use run_hdbscan") from exc

    coords = df[["latitude", "longitude"]].dropna().to_numpy()
    if len(coords) == 0:
        return ClusterResult(np.array([]), 0, 0, pd.DataFrame())
    rad = _to_radians(coords)
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="haversine",
        core_dist_n_jobs=-1,
    )
    labels = model.fit_predict(rad)
    return _summarise(df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True), labels, "hdbscan")


def _summarise(df: pd.DataFrame, labels: np.ndarray, algo: str) -> ClusterResult:
    df = df.copy()
    df["cluster"] = labels
    n_noise = int((labels == -1).sum())
    clusters = df[df["cluster"] != -1]
    if clusters.empty:
        return ClusterResult(labels, 0, n_noise, pd.DataFrame())

    agg = (
        clusters.groupby("cluster")
        .agg(
            algo=("cluster", lambda _: algo),
            events=("event_id", "count"),
            centroid_lat=("latitude", "mean"),
            centroid_lon=("longitude", "mean"),
            lat_std=("latitude", "std"),
            lon_std=("longitude", "std"),
            avg_severity=("severity", "mean"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
            top_region=("region", lambda s: s.mode().iat[0] if not s.mode().empty else "unknown"),
        )
        .reset_index()
        .sort_values("events", ascending=False)
    )
    agg["duration_days"] = (
        pd.to_datetime(agg["last_seen"]) - pd.to_datetime(agg["first_seen"])
    ).dt.total_seconds() / 86400.0
    return ClusterResult(labels, len(agg), n_noise, agg)


def merge_clusters(df: pd.DataFrame, result: ClusterResult, col: str = "cluster") -> pd.DataFrame:
    """Attach cluster labels back to the (geo-non-null) subset of df."""
    sub = df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True).copy()
    sub[col] = result.labels
    return sub


def run_both(df: pd.DataFrame, cfg: dict) -> Tuple[ClusterResult, ClusterResult]:
    dbs = run_dbscan(df, eps_km=cfg["dbscan"]["eps_km"], min_samples=cfg["dbscan"]["min_samples"])
    try:
        hdb = run_hdbscan(
            df,
            min_cluster_size=cfg["hdbscan"]["min_cluster_size"],
            min_samples=cfg["hdbscan"]["min_samples"],
        )
    except ImportError:
        hdb = ClusterResult(np.array([]), 0, 0, pd.DataFrame())
    return dbs, hdb
