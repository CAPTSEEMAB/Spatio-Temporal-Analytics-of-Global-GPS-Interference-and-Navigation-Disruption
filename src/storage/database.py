"""AWS RDS (PostgreSQL) output sink.

Spark writes its post-processing aggregate tables, the clustering
summaries and the model metrics directly into an RDS Postgres database
so that follow-up analyses can query a real datastore (per the brief:
"the MapReduce / Spark task should write directly to the database").

The ``database.url`` value in ``config.yaml`` is a SQLAlchemy URL.  The
default points at a local Postgres for development; for production it
is overridden via the ``GPS_DB_URL`` environment variable, e.g.::

    export GPS_DB_URL=postgresql+psycopg2://admin:secret@\
      gps-analytics.cluster-xyz.eu-west-1.rds.amazonaws.com:5432/gps
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import pandas as pd

LOG = logging.getLogger("storage.database")


@dataclass
class DatabaseSink:
    url: str
    options: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], project_root: Optional[Path] = None) -> "DatabaseSink":
        d = (cfg or {}).get("database", {}) or {}
        url = d.get("url")
        if not url:
            raise ValueError("config.database.url must be set (RDS PostgreSQL URL)")
        return cls(url=url, options=d)

    def engine(self):
        from sqlalchemy import create_engine
        return create_engine(self.url, future=True, pool_pre_ping=True)

    @property
    def driver(self) -> str:
        return urlparse(self.url).scheme.split("+")[0]

    # ---------------------------------------------------------------- writes

    def write_pandas(self, df: pd.DataFrame, table: str, *, if_exists: str = "replace") -> int:
        if df is None or df.empty:
            LOG.warning("write_pandas: dataframe for %s is empty - skipping", table)
            return 0
        eng = self.engine()
        with eng.begin() as conn:
            df.to_sql(table, conn, if_exists=if_exists, index=False, method="multi")
        LOG.info("Wrote %d rows to %s.%s", len(df), self.driver, table)
        return len(df)

    def write_spark(self, spark_df, table: str, *, if_exists: str = "replace") -> int:
        return self.write_pandas(spark_df.toPandas(), table, if_exists=if_exists)

    def write_spark_jdbc(self, spark_df, table: str, *, mode: str = "overwrite") -> None:
        """Direct Spark JDBC writer for very large tables.

        Requires the Postgres JDBC driver on the Spark classpath:
            spark.jars.packages = org.postgresql:postgresql:42.7.3
        """
        jdbc_url, props = self._jdbc_url_and_props()
        (spark_df.write.mode(mode)
         .format("jdbc")
         .option("url", jdbc_url)
         .option("dbtable", table)
         .options(**props)
         .save())

    def _jdbc_url_and_props(self):
        u = urlparse(self.url)
        if not u.scheme.startswith("postgresql"):
            raise ValueError(f"JDBC writer only supports PostgreSQL; got {self.url!r}")
        props = {
            "user": u.username or "",
            "password": u.password or "",
            "driver": "org.postgresql.Driver",
        }
        jdbc = f"jdbc:postgresql://{u.hostname}:{u.port or 5432}{u.path}"
        return jdbc, props

    # ---------------------------------------------------------------- reads

    def read_pandas(self, query: str) -> pd.DataFrame:
        eng = self.engine()
        with eng.begin() as conn:
            return pd.read_sql(query, conn)

    def read_table(self, table: str) -> pd.DataFrame:
        return self.read_pandas(f'SELECT * FROM "{table}"')

    def write_json(self, payload: Dict[str, Any], table: str) -> int:
        df = pd.DataFrame([{"key": k, "value": json.dumps(v, default=str)}
                           for k, v in payload.items()])
        return self.write_pandas(df, table)
