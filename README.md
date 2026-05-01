# Spatio-Temporal Analytics of Global GPS Interference and Navigation Disruption

Reference implementation of the dissertation synopsis
Spatio-Temporal Analytics of Global GPS Interference and Navigation Disruption
Using Aviation and Satellite Data.

The system delivers every component called out in the synopsis:

| Synopsis objective | Module |
|---|---|
| Distributed data pipeline (multi-source ingestion) | `src/data_ingestion/`, `src/pipeline/spark_pipeline.py` |
| Stream processing (near-real-time monitoring) | `src/pipeline/stream_pipeline.py` |
| Spatio-temporal clustering (DBSCAN, HDBSCAN) | `src/analytics/spatial_clustering.py` |
| Time-series / temporal pattern analysis | `src/analytics/temporal_analysis.py` |
| Predictive models (Random Forest, Gradient Boosting, LSTM) | `src/analytics/prediction_models.py` |
| Visualization dashboards & hotspot maps | `src/visualization/hotspot_map.py`, `src/visualization/dashboard.py` |
| Scalability / accuracy evaluation | `src/evaluation/benchmarks.py` |

## Data sources

The synopsis references three data sources:

1. <https://data.mendeley.com/datasets/ccdgjcfvn5/1> (GPS interference dataset)
2. <https://www.kaggle.com/datasets/andrewda/aviation-safety-reporting-system>
3. <https://gpsjam.org/>

Drop downloaded files into `data/raw/` (see `src/data_ingestion/*_loader.py`
for the expected schemas). When real files are absent the
`synthetic_generator` produces a statistically plausible corpus
(global hotspots around documented conflict zones: Eastern Mediterranean,
Black Sea, Persian Gulf, Kashmir, Korean Peninsula) so the full pipeline
can be exercised end-to-end.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate / ingest data and run the distributed Spark pipeline
python scripts/run_pipeline.py --rows 200000

# 2. Spatio-temporal clustering (DBSCAN + HDBSCAN)
python scripts/run_clustering.py

# 3. Train predictive models (RF, Gradient Boosting, LSTM)
python scripts/run_prediction.py

# 4. Build the Folium hotspot map
python scripts/run_dashboard.py --map-only

# 5. Launch the interactive Dash dashboard
python scripts/run_dashboard.py

# 6. Scalability + accuracy benchmarks
python scripts/run_benchmarks.py
```

Outputs land in `data/processed/` (Parquet), `outputs/models/`,
`outputs/maps/` and `outputs/reports/`.
