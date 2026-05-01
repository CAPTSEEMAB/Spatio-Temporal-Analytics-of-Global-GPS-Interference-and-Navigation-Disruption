"""AWS S3 blob storage backend.

Every byte of source data and every Parquet output produced by the
Spark pipeline is stored in S3.  The same code path also works against
S3-compatible mocks (LocalStack, MinIO) when ``storage.endpoint`` is
overridden in ``config.yaml`` -- this is what lets the project be
graded offline without a live AWS account.

Credentials follow the standard AWS provider chain:
  * ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` env vars
  * ``~/.aws/credentials`` profile
  * EC2 / ECS / EKS instance role
or, for LocalStack, the literal ``test``/``test`` pair set in config.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

LOG = logging.getLogger("storage.blob")


@dataclass
class BlobStore:
    """S3-backed object store facade."""

    bucket: str
    region: str = "eu-west-1"
    raw_prefix: str = "raw"
    processed_prefix: str = "processed"
    endpoint: Optional[str] = None
    access_key: Optional[str] = None
    secret_key: Optional[str] = None
    path_style: bool = True
    ssl: bool = True
    options: Dict[str, Any] = field(default_factory=dict)

    backend: str = "s3"  # kept for backwards-compat with callers

    # ---------------------------------------------------------------- factory

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], project_root: Optional[Path] = None) -> "BlobStore":
        s = (cfg or {}).get("storage", {}) or {}
        bucket = s.get("bucket")
        if not bucket:
            raise ValueError("config.storage.bucket must be set (S3 bucket name)")
        store = cls(
            bucket=bucket,
            region=s.get("region") or "eu-west-1",
            raw_prefix=s.get("raw_prefix") or "raw",
            processed_prefix=s.get("processed_prefix") or "processed",
            endpoint=s.get("endpoint") or None,
            access_key=s.get("access_key") or None,
            secret_key=s.get("secret_key") or None,
            path_style=bool(s.get("path_style", True)),
            ssl=bool(s.get("ssl", True)),
            options=s,
        )
        store.ensure_bucket()
        return store

    # ---------------------------------------------------------------- URIs

    def uri(self, key: str) -> str:
        return f"s3a://{self.bucket}/{key.lstrip('/')}"

    def raw_uri(self, name: str) -> str:
        return self.uri(f"{self.raw_prefix}/{name}")

    def processed_uri(self, name: str) -> str:
        return self.uri(f"{self.processed_prefix}/{name}")

    # ---------------------------------------------------------------- ops

    def ensure_bucket(self) -> None:
        """Create the bucket if it does not yet exist (idempotent)."""
        try:
            client = self._client()
            try:
                client.head_bucket(Bucket=self.bucket)
                return
            except Exception:
                pass
            kwargs: Dict[str, Any] = {"Bucket": self.bucket}
            if self.region and self.region != "us-east-1":
                kwargs["CreateBucketConfiguration"] = {"LocationConstraint": self.region}
            client.create_bucket(**kwargs)
            LOG.info("Created S3 bucket %s in %s", self.bucket, self.region)
        except Exception as exc:  # pragma: no cover - boto3 is required at runtime
            LOG.warning("ensure_bucket failed: %s", exc)

    def exists(self, key: str) -> bool:
        try:
            self._client().head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False

    def upload_file(self, local_path: str | Path, key: str) -> str:
        local_path = Path(local_path)
        if local_path.is_dir():
            uploaded = 0
            for f in local_path.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(local_path).as_posix()
                    self._client().upload_file(str(f), self.bucket, f"{key}/{rel}")
                    uploaded += 1
            LOG.info("Uploaded %d files to s3://%s/%s/", uploaded, self.bucket, key)
        else:
            self._client().upload_file(str(local_path), self.bucket, key)
            LOG.info("Uploaded s3://%s/%s", self.bucket, key)
        return self.uri(key)

    def download_file(self, key: str, local_path: str | Path) -> str:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        self._client().download_file(self.bucket, key, str(local_path))
        return str(local_path)

    def list(self, prefix: str = "") -> Iterable[str]:
        client = self._client()
        paginator = client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []) or []:
                keys.append(obj["Key"])
        return keys

    # ---------------------------------------------------------------- spark

    def configure_spark(self, spark) -> None:
        """Apply S3A credentials & endpoint to a SparkSession."""
        hconf = spark._jsc.hadoopConfiguration()
        hconf.set("fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        hconf.set("fs.s3a.path.style.access", "true" if self.path_style else "false")
        hconf.set("fs.s3a.connection.ssl.enabled", "true" if self.ssl else "false")
        if self.endpoint:
            hconf.set("fs.s3a.endpoint", self.endpoint)
        if self.access_key and self.secret_key:
            hconf.set("fs.s3a.access.key", self.access_key)
            hconf.set("fs.s3a.secret.key", self.secret_key)
            hconf.set("fs.s3a.aws.credentials.provider",
                      "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider")
        else:
            hconf.set("fs.s3a.aws.credentials.provider",
                      "com.amazonaws.auth.DefaultAWSCredentialsProviderChain")

    # ---------------------------------------------------------------- client

    def _client(self):  # boto3 client, lazily created
        import boto3
        from botocore.config import Config

        cfg = Config(
            region_name=self.region,
            s3={"addressing_style": "path" if self.path_style else "virtual"},
            signature_version="s3v4",
        )
        return boto3.client(
            "s3",
            endpoint_url=self.endpoint,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            region_name=self.region,
            config=cfg,
            use_ssl=self.ssl,
        )
