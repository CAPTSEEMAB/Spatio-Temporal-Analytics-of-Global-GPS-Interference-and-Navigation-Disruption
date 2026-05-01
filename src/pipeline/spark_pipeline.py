"""Thin orchestration facade over :mod:`src.pipeline.etl`.

Historically this module contained the whole batch pipeline in one
function.  All real work has been moved into :mod:`src.pipeline.etl`
(``extract`` / ``transform`` / ``load`` / ``run_etl``) so each stage
is independently testable and reusable.

Responsibilities kept here:

* :func:`get_spark` - build a SparkSession with the JARs and S3A
  performance tuning required for production runs (magic committer,
  multipart uploads, AQE, larger thread pool).
* :func:`run_batch` - tiny wrapper that hands off to
  :func:`src.pipeline.etl.run_etl` and preserves the historical
  ``(in_rows, out_rows)`` return signature used by ``run_pipeline.py``
  and the benchmarks script.

Nothing in this module is hard-coded; every value is either an
argument or read from ``cfg`` / ``BlobStore`` / ``DatabaseSink``.
"""
from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

from pyspark.sql import SparkSession

from ..storage import BlobStore, DatabaseSink
from .etl import EVENT_SCHEMA, run_etl

LOG = logging.getLogger("spark_pipeline")

# Spark JAR coordinates.  Bumping these in one place propagates
# everywhere - no other module references them.
_HADOOP_AWS = "org.apache.hadoop:hadoop-aws:3.3.4"
_AWS_SDK    = "com.amazonaws:aws-java-sdk-bundle:1.12.262"
_PG_JDBC    = "org.postgresql:postgresql:42.7.3"


def get_spark(app_name: str = "gps-interference-pipeline",
              *, driver_memory: str = "2g") -> SparkSession:
    """Return a tuned :class:`SparkSession`.

    Tunings applied (S3 performance + correctness):

    * ``spark.jars.packages`` - hadoop-aws + aws-sdk-bundle + pg-jdbc.
    * Magic committer - eliminates the ``_temporary`` rename step that
      makes vanilla S3 writes O(N) round-trips.
    * Adaptive Query Execution + coalescing of small shuffle partitions.
    * Larger S3A thread pool / multipart upload size for big writes.
    """
    extra_packages = os.environ.get("SPARK_EXTRA_PACKAGES", "")
    packages = ",".join(p for p in [_HADOOP_AWS, _AWS_SDK, _PG_JDBC,
                                    extra_packages] if p)

    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.jars.packages", packages)
        .config("spark.driver.memory", driver_memory)
        # ----- S3A staging committer (faster for local -> S3) ------
        # "directory" staging committer writes to a temp dir, then
        # renames atomically.  Better than "magic" from a non-EMR host
        # because it avoids long waits for concurrent MPU completions.
        .config("spark.hadoop.fs.s3a.committer.name",       "directory")
        # ----- S3A throughput tuning --------------------------------
        .config("spark.hadoop.fs.s3a.fast.upload",          "true")
        .config("spark.hadoop.fs.s3a.fast.upload.buffer",   "disk")
        .config("spark.hadoop.fs.s3a.multipart.size",       str(8 * 1024 * 1024))
        .config("spark.hadoop.fs.s3a.multipart.threshold",  str(128 * 1024 * 1024))
        .config("spark.hadoop.fs.s3a.threads.max",          "16")
        .config("spark.hadoop.fs.s3a.connection.maximum",   "32")
        # ----- Adaptive Query Execution -----------------------------
        .config("spark.sql.adaptive.enabled",               "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.shuffle.partitions",             "32")
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def run_batch(
    *,
    raw_uri: str,
    blob: Optional[BlobStore] = None,
    db: Optional[DatabaseSink] = None,
    db_tables: Optional[dict] = None,
    out_dir: Optional[str] = None,
    grid_deg: float = 1.0,
) -> Tuple[int, int]:
    """Run the end-to-end batch pipeline.

    Thin wrapper around :func:`src.pipeline.etl.run_etl` kept for
    backwards compatibility.  Returns ``(input_rows, output_rows)``.
    """
    spark = get_spark()
    metrics = run_etl(
        spark,
        source_uri=raw_uri,
        blob=blob,
        db=db,
        db_tables=db_tables,
        out_dir=out_dir,
        grid_deg=grid_deg,
    )
    LOG.info("run_batch metrics: %s", metrics)
    return metrics["input_rows"], metrics["output_rows"]


__all__ = ["EVENT_SCHEMA", "get_spark", "run_batch", "run_etl"]
