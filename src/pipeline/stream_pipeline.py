"""Near-real-time stream processing using Spark Structured Streaming.

The synopsis explicitly calls for "stream processing capabilities for
near-real-time monitoring". This module reads micro-batches of newly arrived
event JSON files from a watch folder and continuously updates a rolling
hotspot table.

Usage:
    python -m src.pipeline.stream_pipeline --watch data/raw/stream
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pyspark.sql import functions as F

from .spark_pipeline import EVENT_SCHEMA, enrich, get_spark


def run_stream(watch_dir: str, output_dir: str, checkpoint_dir: str) -> None:
    spark = get_spark("gps-interference-stream")
    Path(watch_dir).mkdir(parents=True, exist_ok=True)
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

    raw = (
        spark.readStream
        .schema(EVENT_SCHEMA)
        .option("maxFilesPerTrigger", 1)
        .json(watch_dir)
    )

    enriched = enrich(raw)

    rolling = (
        enriched
        .withWatermark("timestamp", "1 hour")
        .groupBy(
            F.window("timestamp", "15 minutes", "5 minutes"),
            "grid_id",
        )
        .agg(
            F.count("*").alias("events"),
            F.avg("severity").alias("avg_severity"),
        )
    )

    query = (
        rolling.writeStream
        .outputMode("append")
        .format("parquet")
        .option("path", output_dir)
        .option("checkpointLocation", checkpoint_dir)
        .trigger(processingTime="10 seconds")
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":  # pragma: no cover
    p = argparse.ArgumentParser()
    p.add_argument("--watch", required=True)
    p.add_argument("--output", default="data/processed/stream")
    p.add_argument("--checkpoint", default="data/processed/stream_ckpt")
    args = p.parse_args()
    run_stream(args.watch, args.output, args.checkpoint)
