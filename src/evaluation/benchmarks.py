"""Scalability + accuracy evaluation. The synopsis lists three eval items:
  * Scalability testing across varying data volumes
  * Model accuracy assessment using historical validation sets
  * Performance benchmarking of distributed processing pipelines
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

from ..analytics.prediction_models import (
    build_classification_features, train_gradient_boosting, train_random_forest,
)
from ..analytics.spatial_clustering import run_dbscan
from ..data_ingestion.synthetic_generator import generate_events
from ..pipeline.etl import run_etl
from ..pipeline.spark_pipeline import get_spark


def benchmark_pipeline(
    sizes: List[int],
    hotspots,
    start_date: str,
    end_date: str,
    processed_dir: str,
) -> pd.DataFrame:
    """Run the Spark pipeline at varying input sizes and record timings."""
    spark = get_spark("gps-bench")
    rows = []
    try:
        for n in sizes:
            df = generate_events(n, hotspots, start_date, end_date, seed=n)
            t0 = time.perf_counter()
            metrics = run_etl(
                spark,
                pdf=df,
                out_dir=str(Path(processed_dir) / f"bench_{n}"),
            )
            in_n, out_n = metrics["input_rows"], metrics["output_rows"]
            dt = time.perf_counter() - t0
            throughput = in_n / dt if dt else float("inf")
            rows.append({
                "n_events": n, "input_rows": in_n, "output_rows": out_n,
                "elapsed_s": round(dt, 3),
                "throughput_rows_per_s": round(throughput, 1),
            })
    finally:
        spark.stop()
    return pd.DataFrame(rows)


def benchmark_clustering(df: pd.DataFrame, sizes: List[int]) -> pd.DataFrame:
    rows = []
    for n in sizes:
        sub = df.sample(min(n, len(df)), random_state=0)
        t0 = time.perf_counter()
        res = run_dbscan(sub, eps_km=75, min_samples=25)
        dt = time.perf_counter() - t0
        rows.append({
            "n_events": len(sub), "elapsed_s": round(dt, 3),
            "n_clusters": res.n_clusters, "n_noise": res.n_noise,
        })
    return pd.DataFrame(rows)


def benchmark_models(df: pd.DataFrame) -> pd.DataFrame:
    feats = build_classification_features(df)
    rows = []
    for trainer, name in ((train_random_forest, "random_forest"),
                          (train_gradient_boosting, "gradient_boosting")):
        t0 = time.perf_counter()
        _, m = trainer(feats)
        dt = time.perf_counter() - t0
        rows.append({
            "model": name, "elapsed_s": round(dt, 3),
            "accuracy": round(m.accuracy, 4), "roc_auc": round(m.roc_auc, 4),
        })
    return pd.DataFrame(rows)


def write_report(report: Dict[str, pd.DataFrame], out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: v.to_dict(orient="records") for k, v in report.items()}
    path = out_dir / "benchmark_report.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    for k, v in report.items():
        v.to_csv(out_dir / f"{k}.csv", index=False)
    return path
