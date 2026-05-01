"""Run scalability + accuracy benchmarks."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.benchmarks import (  # noqa: E402
    benchmark_clustering, benchmark_models, benchmark_pipeline, write_report,
)
from src.storage import BlobStore, DatabaseSink  # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402


def _read_events(blob: BlobStore, processed_dir: str) -> pd.DataFrame:
    from src.storage import read_processed_events
    fallback = Path(processed_dir).parent / "synthetic" / "events.parquet"
    return read_processed_events(blob, local_fallback=fallback)


def main() -> None:
    cfg = load_config()
    log = get_logger("benchmarks")
    blob = BlobStore.from_config(cfg, project_root=ROOT)
    db   = DatabaseSink.from_config(cfg, project_root=ROOT)

    sizes = cfg["benchmarks"]["sizes"]
    log.info("Pipeline scalability benchmark across sizes=%s", sizes)
    pipe_df = benchmark_pipeline(
        sizes=sizes,
        hotspots=cfg["synthetic"]["hotspots"],
        start_date=cfg["synthetic"]["start_date"],
        end_date=cfg["synthetic"]["end_date"],
        processed_dir=cfg["paths"]["processed_dir"],
    )

    events = _read_events(blob, cfg["paths"]["processed_dir"])
    log.info("Clustering benchmark ...")
    clust_df = benchmark_clustering(events, sizes)

    log.info("Model accuracy benchmark ...")
    model_df = benchmark_models(events)

    out = write_report({
        "pipeline": pipe_df,
        "clustering": clust_df,
        "models": model_df,
    }, cfg["paths"]["reports_dir"])

    # Persist the pipeline benchmark table directly to SQL.
    bench_tbl = cfg.get("database", {}).get("tables", {}).get("benchmarks", "pipeline_benchmarks")
    db.write_pandas(pipe_df, bench_tbl)

    log.info("Benchmark report -> %s and %s", out, db.url)
    print(pipe_df.to_string(index=False))
    print(clust_df.to_string(index=False))
    print(model_df.to_string(index=False))


if __name__ == "__main__":
    main()
