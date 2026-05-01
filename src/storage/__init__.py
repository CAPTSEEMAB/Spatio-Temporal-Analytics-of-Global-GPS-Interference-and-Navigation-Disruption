"""Storage backends: AWS S3 (blob) + AWS RDS / PostgreSQL (database).

Both are config-driven via ``config.yaml`` so calling code never sees a
hard-coded bucket name, region, endpoint or connection string.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .blob import BlobStore
from .database import DatabaseSink

LOG = logging.getLogger("storage")

__all__ = ["BlobStore", "DatabaseSink", "read_processed_events"]


def read_processed_events(
    blob: BlobStore,
    *,
    local_fallback: Optional[Path] = None,
) -> pd.DataFrame:
    """Read the processed events Parquet dataset from S3 into pandas.

    Uses ``pandas.read_parquet`` with the ``s3://`` URI which delegates
    to ``s3fs`` (and therefore boto3) for credentials.  Falls back to
    the local synthetic file when ``local_fallback`` is provided and
    S3 is unreachable.
    """
    s3_uri = f"s3://{blob.bucket}/{blob.processed_prefix}/events"
    storage_options = {}
    if blob.endpoint:
        storage_options["client_kwargs"] = {"endpoint_url": blob.endpoint}
    if blob.access_key and blob.secret_key:
        storage_options["key"] = blob.access_key
        storage_options["secret"] = blob.secret_key
    try:
        return pd.read_parquet(s3_uri, storage_options=storage_options or None)
    except Exception as exc:
        LOG.warning("S3 read failed (%s); trying local fallback", exc)
        if local_fallback and Path(local_fallback).exists():
            return pd.read_parquet(local_fallback)
        raise
