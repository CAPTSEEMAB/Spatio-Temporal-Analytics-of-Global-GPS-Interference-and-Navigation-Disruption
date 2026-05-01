"""Modular ETL stages for the GPS interference batch pipeline.

The original ``spark_pipeline.run_batch`` orchestrated everything in
one function.  This module breaks the work into the three textbook
ETL phases - **Extract**, **Transform**, **Load** - so that each
stage can be unit-tested, reused, and reasoned about in isolation.

Layout
------
* :func:`extract`   - read raw events from S3 (or a pandas frame) into
  a Spark DataFrame using the canonical ``EVENT_SCHEMA``.
* :func:`transform` - quality filter, dedup, geo-binning, calendar
  enrichment, and aggregations (daily grid, region summary).
* :func:`load`      - write Parquet outputs back to S3 *and* push the
  small aggregate tables straight into the SQL database.

The :func:`run_etl` function wires the three stages together.  Every
parameter is config-driven (via ``BlobStore`` / ``DatabaseSink`` /
``cfg``) - nothing is hard-coded.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType, IntegerType, StringType, StructField, StructType, TimestampType,
)

from ..storage import BlobStore, DatabaseSink

LOG = logging.getLogger("etl")


# ---------------------------------------------------------------------------
# Canonical schema (single source of truth)
# ---------------------------------------------------------------------------
EVENT_SCHEMA = StructType([
    StructField("event_id",          StringType(),    False),
    StructField("timestamp",         TimestampType(), True),
    StructField("latitude",          DoubleType(),    True),
    StructField("longitude",         DoubleType(),    True),
    StructField("altitude_ft",       DoubleType(),    True),
    StructField("source",            StringType(),    True),
    StructField("severity",          IntegerType(),   True),
    StructField("interference_type", StringType(),    True),
    StructField("region",            StringType(),    True),
    StructField("aircraft_id",       StringType(),    True),
    StructField("snr_db",            DoubleType(),    True),
    StructField("kp_index",          DoubleType(),    True),
])


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
@dataclass
class ExtractResult:
    raw: DataFrame
    row_count: int
    source_uri: str


@dataclass
class TransformResult:
    events:  DataFrame  # cleaned + enriched fact table
    daily:   DataFrame  # daily grid aggregates
    regions: DataFrame  # region-level summary
    in_rows:  int
    out_rows: int


# ===========================================================================
# 1.  EXTRACT
# ===========================================================================
def _pandas_to_spark(spark: SparkSession, pdf: pd.DataFrame) -> DataFrame:
    """Convert a pandas DataFrame to Spark, coercing every column to the
    canonical :data:`EVENT_SCHEMA`.  Used only for the in-memory testing
    path; production extracts read directly from S3.
    """
    pdf = pdf.copy()
    pdf["timestamp"] = pd.to_datetime(pdf["timestamp"]).astype("datetime64[ns]")
    for col in ("latitude", "longitude", "altitude_ft", "snr_db", "kp_index"):
        pdf[col] = pd.to_numeric(pdf[col], errors="coerce")
    pdf["severity"] = (pd.to_numeric(pdf["severity"], errors="coerce")
                         .fillna(0).astype("int32"))
    for col in ("event_id", "source", "interference_type", "region", "aircraft_id"):
        pdf[col] = pdf[col].astype("object").where(pdf[col].notna(), None)
    ordered = [f.name for f in EVENT_SCHEMA.fields]
    pdf = pdf[ordered]
    records = pdf.to_dict(orient="records")
    for row in records:
        ts = row.get("timestamp")
        if ts is not None and not isinstance(ts, str):
            row["timestamp"] = pd.Timestamp(ts).to_pydatetime()
        for k, v in list(row.items()):
            if isinstance(v, float) and math.isnan(v):
                row[k] = None
    return spark.createDataFrame(records, schema=EVENT_SCHEMA)


def extract(
    spark: SparkSession,
    *,
    source_uri: Optional[str] = None,
    pdf: Optional[pd.DataFrame] = None,
) -> ExtractResult:
    """Read raw events into a Spark DataFrame.

    Either ``source_uri`` (preferred - reads Parquet from S3 / s3a://...
    or any URI Spark understands) or ``pdf`` (in-memory pandas) must
    be supplied.
    """
    if source_uri is None and pdf is None:
        raise ValueError("extract requires either source_uri or pdf")

    if source_uri is not None:
        LOG.info("EXTRACT  reading raw events <- %s", source_uri)
        raw = spark.read.parquet(source_uri)
        # Cast known columns to canonical types and drop unknown extras
        # so downstream stages can rely on EVENT_SCHEMA.
        for f in EVENT_SCHEMA.fields:
            if f.name in raw.columns:
                raw = raw.withColumn(f.name, F.col(f.name).cast(f.dataType))
        keep = [f.name for f in EVENT_SCHEMA.fields if f.name in raw.columns]
        raw = raw.select(*keep)
    else:
        LOG.info("EXTRACT  loading %d rows from in-memory pandas frame", len(pdf))
        raw = _pandas_to_spark(spark, pdf)
        source_uri = "<pandas>"

    # Counting an S3 Parquet read is cheap (footers only); doing it once
    # here makes the log line accurate without forcing two scans later.
    n = raw.count()
    LOG.info("EXTRACT  %d rows", n)
    return ExtractResult(raw=raw, row_count=n, source_uri=source_uri)


# ===========================================================================
# 2.  TRANSFORM
# ===========================================================================
def clean(df: DataFrame) -> DataFrame:
    """Drop rows with bad coordinates / no timestamp; deduplicate by id."""
    return (
        df.filter(F.col("timestamp").isNotNull())
          .filter(F.col("latitude").between(-90, 90))
          .filter(F.col("longitude").between(-180, 180))
          .dropDuplicates(["event_id"])
    )


def enrich(df: DataFrame, grid_deg: float = 1.0) -> DataFrame:
    """Add date partitions and a coarse geo-grid id for downstream joins."""
    return (
        df.withColumn("event_date", F.to_date("timestamp"))
          .withColumn("event_hour", F.hour("timestamp"))
          .withColumn("dow",        F.dayofweek("timestamp"))
          .withColumn("month",      F.month("timestamp"))
          .withColumn("lat_bin",    F.floor(F.col("latitude")  / grid_deg) * grid_deg)
          .withColumn("lon_bin",    F.floor(F.col("longitude") / grid_deg) * grid_deg)
          .withColumn(
              "grid_id",
              F.concat_ws("_",
                          F.col("lat_bin").cast("string"),
                          F.col("lon_bin").cast("string"))
          )
    )


def aggregate_daily_grid(df: DataFrame) -> DataFrame:
    return (
        df.groupBy("event_date", "grid_id", "lat_bin", "lon_bin")
          .agg(
              F.count("*").alias("event_count"),
              F.avg("severity").alias("avg_severity"),
              F.max("severity").alias("max_severity"),
              F.countDistinct("aircraft_id").alias("affected_aircraft"),
              F.avg("kp_index").alias("avg_kp"),
              F.sum(F.when(F.col("interference_type") == "jamming",  1).otherwise(0))
                .alias("jamming_n"),
              F.sum(F.when(F.col("interference_type") == "spoofing", 1).otherwise(0))
                .alias("spoofing_n"),
          )
    )


def aggregate_region(df: DataFrame) -> DataFrame:
    return (
        df.groupBy("region")
          .agg(
              F.count("*").alias("events"),
              F.avg("severity").alias("avg_severity"),
              F.expr("percentile_approx(severity, 0.95)").alias("p95_severity"),
              F.countDistinct("event_date").alias("active_days"),
          )
          .orderBy(F.desc("events"))
    )


def transform(extract_result: ExtractResult, *, grid_deg: float = 1.0) -> TransformResult:
    """Quality filter -> enrich -> aggregate.  Caches the enriched frame
    because both the daily and region summaries scan it."""
    LOG.info("TRANSFORM clean + enrich (grid_deg=%.2f)", grid_deg)
    cleaned  = clean(extract_result.raw)
    enriched = enrich(cleaned, grid_deg=grid_deg).cache()
    out_n    = enriched.count()  # also materialises the cache
    LOG.info("TRANSFORM kept %d / %d rows", out_n, extract_result.row_count)

    daily   = aggregate_daily_grid(enriched)
    regions = aggregate_region(enriched)
    return TransformResult(
        events=enriched, daily=daily, regions=regions,
        in_rows=extract_result.row_count, out_rows=out_n,
    )


# ===========================================================================
# 3.  LOAD
# ===========================================================================
def load(
    result: TransformResult,
    *,
    blob: Optional[BlobStore] = None,
    db: Optional[DatabaseSink] = None,
    db_tables: Optional[dict] = None,
    out_dir: Optional[str] = None,
    events_partitions: int = 1,
    summary_partitions: int = 1,
) -> dict:
    """Write Parquet outputs and aggregate tables.

    *  Events fact table: partitioned by ``event_date`` (selective reads)
       coalesced to ``events_partitions`` files per date to limit S3 objects.
       Default 1 → 1 file per date; increase for very large corpora.
    *  Daily grid + region summaries: small, written as a single file
       (``summary_partitions=1``) and *also* mirrored into the SQL
       database for downstream analytics.
    """
    if blob is not None:
        events_uri  = blob.processed_uri("events")
        daily_uri   = blob.processed_uri("daily_grid")
        regions_uri = blob.processed_uri("regions")
        target = "blob"
    else:
        from pathlib import Path
        out = Path(out_dir or "data/processed")
        events_uri, daily_uri, regions_uri = (
            str(out / "events"), str(out / "daily_grid"), str(out / "regions"))
        target = "local"

    LOG.info("LOAD     [%s] events  -> %s",  target, events_uri)
    (result.events.coalesce(events_partitions)
                  .write.mode("overwrite")
                  .parquet(events_uri))

    LOG.info("LOAD     [%s] daily   -> %s", target, daily_uri)
    (result.daily.coalesce(summary_partitions)
                 .write.mode("overwrite")
                 .parquet(daily_uri))

    LOG.info("LOAD     [%s] regions -> %s", target, regions_uri)
    (result.regions.coalesce(summary_partitions)
                   .write.mode("overwrite")
                   .parquet(regions_uri))

    if db is not None:
        tables = db_tables or {}
        try:
            LOG.info("LOAD     [sql] daily_grid_aggregates  -> %s",
                     tables.get("daily_grid", "daily_grid_aggregates"))
            db.write_spark(result.daily,
                           tables.get("daily_grid", "daily_grid_aggregates"))
            LOG.info("LOAD     [sql] regions_summary        -> %s",
                     tables.get("regions", "regions_summary"))
            db.write_spark(result.regions,
                           tables.get("regions", "regions_summary"))
        except Exception as exc:
            LOG.warning(
                "LOAD     [sql] SKIPPED — could not reach DB (%s). "
                "S3 Parquet outputs are complete. RDS will be populated "
                "when the pipeline runs from within the same VPC (EC2).",
                exc,
            )

    result.events.unpersist()
    return {"events_uri": events_uri, "daily_uri": daily_uri, "regions_uri": regions_uri}


# ===========================================================================
# Orchestrator
# ===========================================================================
def run_etl(
    spark: SparkSession,
    *,
    source_uri: Optional[str] = None,
    pdf: Optional[pd.DataFrame] = None,
    blob: Optional[BlobStore] = None,
    db: Optional[DatabaseSink] = None,
    db_tables: Optional[dict] = None,
    out_dir: Optional[str] = None,
    grid_deg: float = 1.0,
    events_partitions: int = 1,
    summary_partitions: int = 1,
) -> dict:
    """Run extract -> transform -> load and return a dict of metrics."""
    if blob is not None:
        blob.configure_spark(spark)

    e = extract(spark, source_uri=source_uri, pdf=pdf)
    t = transform(e, grid_deg=grid_deg)
    sinks = load(t, blob=blob, db=db, db_tables=db_tables,
                 out_dir=out_dir,
                 events_partitions=events_partitions,
                 summary_partitions=summary_partitions)
    return {
        "input_rows":  t.in_rows,
        "output_rows": t.out_rows,
        "source_uri":  e.source_uri,
        **sinks,
    }
