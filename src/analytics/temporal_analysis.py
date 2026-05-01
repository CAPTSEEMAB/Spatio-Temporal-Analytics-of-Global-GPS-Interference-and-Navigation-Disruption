"""Time-series analysis: daily/weekly/seasonal patterns of GPS interference."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def daily_counts(df: pd.DataFrame) -> pd.DataFrame:
    s = df.assign(date=pd.to_datetime(df["timestamp"]).dt.floor("D"))
    out = (
        s.groupby("date")
         .agg(events=("event_id", "count"),
              avg_severity=("severity", "mean"),
              avg_kp=("kp_index", "mean"))
         .reset_index()
         .sort_values("date")
    )
    out["events_7d"] = out["events"].rolling(7, min_periods=1).mean()
    out["events_30d"] = out["events"].rolling(30, min_periods=1).mean()
    return out


def hour_of_day_profile(df: pd.DataFrame) -> pd.DataFrame:
    h = pd.to_datetime(df["timestamp"]).dt.hour
    return (
        df.assign(hour=h)
          .groupby("hour")
          .agg(events=("event_id", "count"),
               avg_severity=("severity", "mean"))
          .reset_index()
    )


def day_of_week_profile(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.to_datetime(df["timestamp"]).dt.day_name()
    return (
        df.assign(dow=d)
          .groupby("dow")
          .agg(events=("event_id", "count"))
          .reset_index()
    )


def monthly_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    m = pd.to_datetime(df["timestamp"]).dt.month
    return (
        df.assign(month=m)
          .groupby("month")
          .agg(events=("event_id", "count"),
               avg_severity=("severity", "mean"))
          .reset_index()
    )


def detect_anomalies(daily: pd.DataFrame, z_threshold: float = 3.0) -> pd.DataFrame:
    """Z-score anomaly detection on the daily event count."""
    if daily.empty:
        return daily.assign(zscore=[], anomaly=[])
    mu = daily["events"].mean()
    sigma = daily["events"].std(ddof=0) or 1.0
    out = daily.copy()
    out["zscore"] = (out["events"] - mu) / sigma
    out["anomaly"] = out["zscore"].abs() >= z_threshold
    return out


def temporal_report(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    daily = daily_counts(df)
    return {
        "daily": daily,
        "hour_of_day": hour_of_day_profile(df),
        "day_of_week": day_of_week_profile(df),
        "monthly": monthly_seasonality(df),
        "anomalies": detect_anomalies(daily),
    }
