================================================================================
Spatio-Temporal Analytics of Global GPS Interference - AWS Edition
NCI H9DISS1 Dissertation Artefact (readme.txt)
================================================================================

1. WHAT THIS PROJECT DOES
-------------------------
End-to-end big-data pipeline that:
  * synthesises / ingests GPS-interference event records,
  * stages them on Amazon S3,
  * processes them with Apache Spark (`s3a://` reads/writes),
  * writes aggregate tables to Amazon RDS for PostgreSQL,
  * trains DBSCAN / HDBSCAN clustering and Random Forest / Gradient
    Boosting / LSTM prediction models,
  * runs a SQL-driven follow-up analysis (Regional Risk Index),
  * benchmarks scalability + accuracy,
  * publishes an interactive Plotly/Dash dashboard with 27 chart
    types across 4 tabs.

Nothing is hard-coded - every path, bucket, region, endpoint, table
name, and SQL connection string is read from `config.yaml`, with
`${VAR:-default}` placeholders so deployment values come from the
environment.

2. AWS SERVICES USED
--------------------
  * Amazon S3                 - object/blob storage
                                (s3a:// from Spark, boto3 from Python)
  * Amazon RDS for PostgreSQL - SQL database sink
                                (psycopg2 + SQLAlchemy + Spark JDBC)
  * (optional) AWS EMR / EC2  - cluster execution
  * (optional) IAM Role       - credential provider for EC2/EMR/EKS

LocalStack and Docker Postgres can stand in for S3 + RDS when grading
offline; nothing in the source code changes - only environment
variables differ.

3. PREREQUISITES
----------------
  * Python 3.10+
  * Java 11+ (for PySpark 3.5.x)
  * Internet (first run downloads Spark JARs:
        org.apache.hadoop:hadoop-aws:3.3.4
        com.amazonaws:aws-java-sdk-bundle:1.12.262
        org.postgresql:postgresql:42.7.3)
  * AWS credentials available via one of:
        - env vars  AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
        - shared credentials file ~/.aws/credentials (AWS_PROFILE)
        - IAM role on EC2/EMR/EKS

4. ENVIRONMENT VARIABLES
------------------------
  AWS_ACCESS_KEY_ID       (required unless using IAM/profile)
  AWS_SECRET_ACCESS_KEY   (required unless using IAM/profile)
  AWS_REGION              default eu-west-1
  AWS_S3_BUCKET           default gps-analytics-diss
  AWS_S3_ENDPOINT         optional - set to LocalStack URL for offline mode
  GPS_DB_URL              default postgresql+psycopg2://gps:gps@localhost:5432/gps_analytics

5. QUICK START - LIVE AWS
-------------------------
    export AWS_ACCESS_KEY_ID=...
    export AWS_SECRET_ACCESS_KEY=...
    export AWS_REGION=eu-west-1
    export AWS_S3_BUCKET=my-gps-bucket
    export GPS_DB_URL='postgresql+psycopg2://USER:PASS@RDS-ENDPOINT:5432/gps_analytics'
    ./run_all.sh

6. QUICK START - OFFLINE / LOCALSTACK
-------------------------------------
    # 1. start LocalStack (S3) and a Postgres container
    docker run --rm -d -p 4566:4566 --name localstack localstack/localstack
    docker run --rm -d -p 5432:5432 \
        -e POSTGRES_USER=gps -e POSTGRES_PASSWORD=gps \
        -e POSTGRES_DB=gps_analytics --name pg postgres:15

    # 2. point the project at LocalStack
    export AWS_ACCESS_KEY_ID=test
    export AWS_SECRET_ACCESS_KEY=test
    export AWS_REGION=eu-west-1
    export AWS_S3_BUCKET=gps-analytics-diss
    export AWS_S3_ENDPOINT=http://localhost:4566
    export GPS_DB_URL='postgresql+psycopg2://gps:gps@localhost:5432/gps_analytics'

    # 3. run the full pipeline
    ./run_all.sh --rows 20000

    # 4. (optional) launch the interactive dashboard
    ./run_all.sh dashboard

7. PROJECT LAYOUT
-----------------
    config.yaml                  single source of truth (env-var driven)
    run_all.sh                   one-shot orchestrator
    requirements.txt             pinned dependency list
    scripts/
        run_pipeline.py          ingest -> S3 -> Spark batch -> RDS
        run_clustering.py        DBSCAN + HDBSCAN -> RDS
        run_prediction.py        RF + GB + LSTM -> RDS
        run_followup.py          SQL-driven Regional Risk Index
        run_benchmarks.py        scalability + accuracy benchmarks
        run_dashboard.py         Plotly/Dash interactive UI + Folium map
    src/
        storage/
            blob.py              AWS S3 facade (boto3 + s3a config)
            database.py          AWS RDS / PostgreSQL sink
        pipeline/
            spark_pipeline.py    Spark batch (reads s3a://, writes JDBC)
            stream_pipeline.py   structured-streaming variant
        analytics/
            spatial_clustering.py
            prediction_models.py
            temporal_analysis.py
        evaluation/benchmarks.py
        visualization/
            dashboard.py         premium 4-tab Dash app, 27 charts
            hotspot_map.py       Folium static map
        data_ingestion/
            synthetic_generator.py
            loaders.py
        utils.py                 config loader + ${VAR:-default} expansion
    tests/test_smoke.py
    outputs/                     local artefacts (reports, models, maps)

8. RUBRIC TRACE (NCI H9DISS1)
-----------------------------
    Big Data ingestion         -> scripts/run_pipeline.py + synthetic_generator
    Distributed processing     -> src/pipeline/spark_pipeline.py (Spark 3.5)
    Object/blob storage        -> src/storage/blob.py  (Amazon S3)
    SQL database               -> src/storage/database.py (Amazon RDS Postgres)
    Spatio-temporal analytics  -> src/analytics/spatial_clustering.py
                                  src/analytics/temporal_analysis.py
    Predictive modelling       -> src/analytics/prediction_models.py
                                  (RF, Gradient Boosting, LSTM)
    Evaluation / benchmarking  -> src/evaluation/benchmarks.py
    Follow-up analysis         -> scripts/run_followup.py (Regional Risk Index)
    Visualisation              -> src/visualization/dashboard.py (Dash, 27 charts)
                                  src/visualization/hotspot_map.py (Folium)
    Automation                 -> run_all.sh (single command, idempotent)
    Reproducibility            -> config.yaml + requirements.txt + venv
    No hard-coded values       -> every parameter resolves from
                                  config.yaml with ${VAR:-default} env
                                  expansion in src/utils.py

9. TROUBLESHOOTING
------------------
  "NoSuchBucket"           -> set AWS_S3_BUCKET, or let ensure_bucket()
                               create it (needs s3:CreateBucket).
  "could not connect to server: localhost:5432"
                            -> start the Postgres container or set GPS_DB_URL
                               to your live RDS endpoint.
  "Class org.apache.hadoop.fs.s3a.S3AFileSystem not found"
                            -> first run downloads the JAR; ensure Internet
                               access or pre-populate ~/.ivy2/cache.
  "An error occurred (InvalidLocationConstraint)"
                            -> bucket name already exists in another region;
                               pick a unique AWS_S3_BUCKET.

10. AUTHOR / SUBMISSION
-----------------------
  Module : H9DISS1 - MSc Dissertation
  Topic  : Spatio-Temporal Analytics of Global GPS Interference
  Stack  : Python 3.10 / Spark 3.5 / AWS S3 / AWS RDS PostgreSQL /
           scikit-learn / TensorFlow / Plotly Dash / Folium
================================================================================
