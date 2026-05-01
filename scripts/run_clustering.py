"""Run DBSCAN + HDBSCAN clustering on the processed events."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analytics.spatial_clustering import run_both  # noqa: E402
from src.storage import BlobStore, DatabaseSink, read_processed_events  # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402


def _read_events(blob: BlobStore, processed_dir: str) -> pd.DataFrame:
    """Read processed events from S3, falling back to local synthetic data."""
    fallback = Path(processed_dir).parent / "synthetic" / "events.parquet"
    return read_processed_events(blob, local_fallback=fallback)


def main() -> None:
    cfg = load_config()
    log = get_logger("clustering")
    blob = BlobStore.from_config(cfg, project_root=ROOT)
    db   = DatabaseSink.from_config(cfg, project_root=ROOT)

    df = _read_events(blob, cfg["paths"]["processed_dir"])
    log.info("Loaded %d events for clustering", len(df))

    dbs, hdb = run_both(df, cfg["clustering"])
    out = Path(cfg["paths"]["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)

    log.info("DBSCAN: %d clusters, %d noise", dbs.n_clusters, dbs.n_noise)
    dbs.summary.to_csv(out / "dbscan_clusters.csv", index=False)

    if hdb.summary.empty:
        log.warning("HDBSCAN produced no clusters or hdbscan not installed")
    else:
        log.info("HDBSCAN: %d clusters, %d noise", hdb.n_clusters, hdb.n_noise)
        hdb.summary.to_csv(out / "hdbscan_clusters.csv", index=False)

    # Persist DBSCAN/HDBSCAN summaries directly to SQL.
    tbl = cfg.get("database", {}).get("tables", {}).get("cluster_summary", "cluster_summary")
    combined = []
    if not dbs.summary.empty:
        combined.append(dbs.summary.assign(algorithm="dbscan"))
    if not hdb.summary.empty:
        combined.append(hdb.summary.assign(algorithm="hdbscan"))
    if combined:
        db.write_pandas(pd.concat(combined, ignore_index=True), tbl)

    log.info("Cluster summaries -> %s and %s", out, db.url)


if __name__ == "__main__":
    main()
