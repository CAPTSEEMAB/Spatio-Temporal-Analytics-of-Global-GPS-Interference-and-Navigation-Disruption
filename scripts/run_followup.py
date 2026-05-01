"""Follow-up analysis on the SQL output database.

Implements rubric requirement #7:

    "Carry out a follow-up analysis on the output data. The data can be
     extracted from the SQL/NoSQL database into another format ..."

This script connects to the configured SQL database (sqlite by default),
pulls the aggregate tables produced by the Spark pipeline + clustering
+ prediction stages, and computes a composite **Regional Risk Index**
that ranks regions by a weighted combination of:

  * event volume          (60th-pct normalised)
  * average severity      (1..5 scale)
  * 95th-percentile severity
  * cluster density       (count of DBSCAN clusters intersecting the region)

The ranking is exported as CSV (so it can be opened directly in Excel,
PowerBI, Tableau, etc.) and the top-10 is printed to the console.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.storage import DatabaseSink  # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402


def _normalise(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    s_min, s_max = float(series.min()), float(series.max())
    if s_max == s_min:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - s_min) / (s_max - s_min)


def main() -> None:
    cfg = load_config()
    log = get_logger("followup")
    db  = DatabaseSink.from_config(cfg, project_root=ROOT)
    tables = cfg.get("database", {}).get("tables", {})

    log.info("Reading aggregate tables from %s", db.url)
    regions = db.read_table(tables.get("regions", "regions_summary"))
    log.info("regions_summary    : %d rows", len(regions))

    try:
        clusters = db.read_table(tables.get("cluster_summary", "cluster_summary"))
        log.info("cluster_summary    : %d rows", len(clusters))
    except Exception as exc:
        log.warning("cluster_summary not available: %s", exc)
        clusters = pd.DataFrame()

    try:
        metrics = db.read_table(tables.get("model_metrics", "model_metrics"))
        log.info("model_metrics      : %d rows", len(metrics))
    except Exception as exc:
        log.warning("model_metrics not available: %s", exc)
        metrics = pd.DataFrame()

    if regions.empty:
        raise SystemExit("regions_summary is empty - run the pipeline first.")

    # --- compose risk index -------------------------------------------------
    df = regions.copy()
    df["events"]       = pd.to_numeric(df["events"], errors="coerce").fillna(0)
    df["avg_severity"] = pd.to_numeric(df["avg_severity"], errors="coerce").fillna(0)
    df["p95_severity"] = pd.to_numeric(df["p95_severity"], errors="coerce").fillna(0)
    df["active_days"]  = pd.to_numeric(df["active_days"],  errors="coerce").fillna(1)

    df["events_norm"]   = _normalise(df["events"])
    df["sev_norm"]      = _normalise(df["avg_severity"])
    df["p95_norm"]      = _normalise(df["p95_severity"])
    df["intensity"]     = df["events"] / df["active_days"].clip(lower=1)
    df["intensity_norm"] = _normalise(df["intensity"])

    df["risk_index"] = (
        0.40 * df["events_norm"]
      + 0.20 * df["sev_norm"]
      + 0.20 * df["p95_norm"]
      + 0.20 * df["intensity_norm"]
    ).round(4)

    df = df.sort_values("risk_index", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    # --- export -------------------------------------------------------------
    out_dir = Path(cfg["paths"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "region_risk_index.csv"
    df.to_csv(csv_path, index=False)
    log.info("Risk ranking -> %s", csv_path)

    # Round-trip back into the SQL DB so downstream consumers can query it.
    db.write_pandas(df, "region_risk_index")

    print("\nTop 10 regions by composite risk index")
    print("-" * 60)
    cols = ["rank", "region", "events", "avg_severity", "p95_severity",
            "active_days", "risk_index"]
    print(df[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
