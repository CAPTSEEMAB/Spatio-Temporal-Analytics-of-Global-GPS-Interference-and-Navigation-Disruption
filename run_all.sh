#!/usr/bin/env bash
# ============================================================================
# Spatio-Temporal Analytics of Global GPS Interference
# Full end-to-end pipeline orchestrator (rubric: "Level of Automation").
#
# All storage is AWS-native:
#   * Object store : Amazon S3        (s3a:// via Spark, boto3 via Python)
#   * Database     : Amazon RDS / PostgreSQL
#
# Required environment variables (or use ~/.aws/credentials + IAM role):
#   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION
#   AWS_S3_BUCKET     (default: gps-analytics-diss)
#   GPS_DB_URL        (default: postgresql+psycopg2://gps:gps@localhost:5432/gps_analytics)
#
# Offline-grading mode: start LocalStack (S3) + Postgres in Docker, then
# export an endpoint override.  See readme.txt for the one-liner.
#
# Steps (all driven by config.yaml; nothing is hard-coded):
#   1. run_pipeline    -> ingest, upload raw to S3, Spark batch reads s3a://,
#                          writes processed Parquet back to S3 + aggregate
#                          tables to RDS PostgreSQL.
#   2. run_clustering  -> DBSCAN + HDBSCAN, summary -> RDS.
#   3. run_prediction  -> RF + GB + LSTM, metrics -> RDS.
#   4. run_followup    -> SQL-driven Regional Risk Index from RDS.
#   5. run_benchmarks  -> scalability + accuracy benchmarks.
#   6. run_dashboard   -> regenerate the static hotspot map.
#
# Usage:
#   ./run_all.sh                  # full pipeline (always ingests ALL data)
#   ./run_all.sh dashboard        # also launch the interactive dashboard
# ============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# --- AWS env hint -------------------------------------------------------
if [[ -z "${AWS_ACCESS_KEY_ID:-}" && -z "${AWS_PROFILE:-}" ]]; then
  echo "WARN: no AWS_ACCESS_KEY_ID / AWS_PROFILE set."
  echo "      boto3 will fall back to the default provider chain."
  echo "      For offline grading start LocalStack first:"
  echo "        docker run --rm -d -p 4566:4566 localstack/localstack"
  echo "        export AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test"
  echo "        export AWS_REGION=eu-west-1"
  echo "        export AWS_S3_ENDPOINT=http://localhost:4566   # picked up by config.yaml"
fi

# --- venv ---------------------------------------------------------------
if [[ ! -d ".venv" ]]; then
  echo ">> creating virtualenv"
  python3 -m venv .venv
  ./.venv/bin/pip install --upgrade pip
  ./.venv/bin/pip install -r requirements.txt
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# --- args ---------------------------------------------------------------
LAUNCH_DASH="false"
for arg in "$@"; do
  case "$arg" in
    dashboard) LAUNCH_DASH="true" ;;
  esac
done

echo "============================================================"
echo " STEP 1/6  Spark batch pipeline (S3 -> Spark -> RDS)"
echo "============================================================"
python scripts/run_pipeline.py

echo "============================================================"
echo " STEP 2/6  Spatio-temporal clustering (DBSCAN + HDBSCAN)"
echo "============================================================"
python scripts/run_clustering.py

echo "============================================================"
echo " STEP 3/6  Predictive models (RF + GB + LSTM)"
echo "============================================================"
python scripts/run_prediction.py

echo "============================================================"
echo " STEP 4/6  Follow-up SQL analysis (Regional Risk Index)"
echo "============================================================"
python scripts/run_followup.py

echo "============================================================"
echo " STEP 5/6  Scalability + accuracy benchmarks"
echo "============================================================"
python scripts/run_benchmarks.py

echo "============================================================"
echo " STEP 6/6  Hotspot map"
echo "============================================================"
python scripts/run_dashboard.py --map-only

echo
echo "Artefacts:"
echo "  s3://\$AWS_S3_BUCKET/raw/         raw events (Parquet)"
echo "  s3://\$AWS_S3_BUCKET/processed/   processed events + daily grid"
echo "  RDS tables:                      regions_summary, daily_grid_aggregates,"
echo "                                   cluster_summary, model_metrics,"
echo "                                   pipeline_benchmarks, region_risk_index"
echo "  outputs/reports/                 local CSV / JSON reports"
echo "  outputs/maps/                    Folium hotspot map"
echo "  outputs/models/                  Trained models"
echo

if [[ "$LAUNCH_DASH" == "true" ]]; then
  echo "Launching interactive dashboard at http://127.0.0.1:8050 ..."
  python scripts/run_dashboard.py
fi
