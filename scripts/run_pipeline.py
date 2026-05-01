"""Run the distributed Spark batch pipeline end-to-end.

Behaviour
---------
* **Always ingests *all* available data.**  Every real file under
  ``data/raw/`` (Mendeley, ASRS, gpsjam, ...) is loaded by
  ``load_all_real``.  If no real data is found we fall back to the
  configured synthetic generator.
* **Latest data is preserved on every run.**  Each run uploads the
  freshly-built event corpus to S3 under a UTC-timestamped key
  (``raw/events_<UTC>.parquet``) *and* refreshes the canonical
  ``raw/events.parquet`` pointer that Spark reads from.  Re-running
  the pipeline therefore *appends* the latest dataset rather than
  overwriting historical raw files.
* **No CLI knobs that hard-code volumes.**  The only flag is
  ``--force-synthetic`` for the offline-grading mode.  Everything
  else is read from ``config.yaml``.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root on sys.path when running as a script.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_ingestion.loaders import load_all_real, merge_with_synthetic  # noqa: E402
from src.data_ingestion.synthetic_generator import (                         # noqa: E402
    generate_events, write_events,
)
from src.pipeline.spark_pipeline import run_batch                            # noqa: E402
from src.storage import BlobStore, DatabaseSink                              # noqa: E402
from src.utils import get_logger, load_config                                # noqa: E402


def _ingest_all(cfg: dict, force_synthetic: bool, log):
    """Materialise the unified event corpus on local disk and return
    ``(path, row_count)``.  Always loads every real file available;
    only synthesises when no real data exists or the user forces it."""
    raw_dir       = cfg["paths"]["raw_dir"]
    synthetic_dir = Path(cfg["paths"]["synthetic_dir"])
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    real = load_all_real(raw_dir)
    log.info("Loaded %d real rows from %s", len(real), raw_dir)

    if force_synthetic or real.empty:
        n_events = int(cfg["synthetic"]["n_events"])
        log.info("Generating %d synthetic rows", n_events)
        synth = generate_events(
            n_events,
            cfg["synthetic"]["hotspots"],
            cfg["synthetic"]["start_date"],
            cfg["synthetic"]["end_date"],
        )
        merged = merge_with_synthetic(real, synth)
    else:
        merged = real

    out_path = synthetic_dir / "events.parquet"
    write_events(merged, synthetic_dir)
    log.info("Wrote %d rows to %s", len(merged), out_path)
    return out_path, len(merged)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force-synthetic", action="store_true",
                   help="Skip real-data loaders even if files exist.")
    args = p.parse_args()

    cfg = load_config()
    log = get_logger("pipeline")

    blob = BlobStore.from_config(cfg, project_root=ROOT)
    db   = DatabaseSink.from_config(cfg, project_root=ROOT)
    log.info("Blob store : %s -> %s", blob.backend, blob.uri(""))
    log.info("Database   : %s", db.url)

    # 1. Ingest *all* available data.
    raw_local, n_rows = _ingest_all(cfg, args.force_synthetic, log)

    # 2. Upload to S3 with a versioned + canonical pointer.
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    versioned_key = f"{blob.raw_prefix}/events_{stamp}.parquet"
    canonical_key = f"{blob.raw_prefix}/events.parquet"
    log.info("Uploading raw events -> %s/%s", blob.bucket, versioned_key)
    blob.upload_file(raw_local, versioned_key)
    log.info("Refreshing canonical pointer -> %s/%s", blob.bucket, canonical_key)
    blob.upload_file(raw_local, canonical_key)

    # 3. Run the Spark ETL (extract -> transform -> load).
    log.info("Running Spark ETL on %d rows ...", n_rows)
    in_n, out_n = run_batch(
        raw_uri=blob.raw_uri("events.parquet"),
        blob=blob,
        db=db,
        db_tables=cfg.get("database", {}).get("tables", {}),
    )
    log.info("Pipeline complete: input=%d cleaned=%d", in_n, out_n)
    log.info("Processed Parquet -> %s", blob.processed_uri(""))
    log.info("Aggregate tables  -> %s", db.url)


if __name__ == "__main__":
    main()
