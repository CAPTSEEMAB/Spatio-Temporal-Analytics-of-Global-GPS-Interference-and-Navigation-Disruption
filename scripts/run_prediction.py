"""Train predictive models (Random Forest, Gradient Boosting, LSTM) and
persist artifacts + metrics."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analytics.prediction_models import (  # noqa: E402
    build_classification_features, save_metrics, save_pickle, train_gradient_boosting,
    train_lstm, train_random_forest,
)
from src.analytics.temporal_analysis import daily_counts  # noqa: E402
from src.storage import BlobStore, DatabaseSink, read_processed_events  # noqa: E402
from src.utils import get_logger, load_config  # noqa: E402


def _read_events(blob: BlobStore, processed_dir: str) -> pd.DataFrame:
    fallback = Path(processed_dir).parent / "synthetic" / "events.parquet"
    return read_processed_events(blob, local_fallback=fallback)


def main() -> None:
    cfg = load_config()
    log = get_logger("prediction")
    blob = BlobStore.from_config(cfg, project_root=ROOT)
    db   = DatabaseSink.from_config(cfg, project_root=ROOT)

    df = _read_events(blob, cfg["paths"]["processed_dir"])
    log.info("Loaded %d events for modeling", len(df))

    feats = build_classification_features(df)
    log.info("Built %d feature rows; positives=%d",
             len(feats), int(feats["high_risk"].sum()))

    rf, rf_m = train_random_forest(feats,
                                   test_size=cfg["prediction"]["test_size"],
                                   random_state=cfg["prediction"]["random_state"])
    log.info("RandomForest accuracy=%.3f roc_auc=%.3f", rf_m.accuracy, rf_m.roc_auc)

    gb, gb_m = train_gradient_boosting(feats,
                                       test_size=cfg["prediction"]["test_size"],
                                       random_state=cfg["prediction"]["random_state"])
    log.info("GradientBoosting accuracy=%.3f roc_auc=%.3f", gb_m.accuracy, gb_m.roc_auc)

    daily = daily_counts(df)
    lstm_bundle, lstm_m = train_lstm(
        daily,
        sequence_length=cfg["prediction"]["lstm"]["sequence_length"],
        epochs=cfg["prediction"]["lstm"]["epochs"],
        batch_size=cfg["prediction"]["lstm"]["batch_size"],
    )
    if lstm_m:
        log.info("LSTM mae=%.2f rmse=%.2f", lstm_m.mae, lstm_m.rmse)
    else:
        log.warning("LSTM skipped (TensorFlow unavailable or insufficient data)")

    models_dir = Path(cfg["paths"]["models_dir"])
    save_pickle(rf, models_dir / "random_forest.pkl")
    save_pickle(gb, models_dir / "gradient_boosting.pkl")
    if lstm_bundle:
        try:
            lstm_model, scaler = lstm_bundle
            lstm_model.save(models_dir / "lstm_model.keras")
            save_pickle(scaler, models_dir / "lstm_scaler.pkl")
        except Exception as exc:  # pragma: no cover
            log.warning("Could not save LSTM model: %s", exc)

    save_metrics([rf_m, gb_m, lstm_m],
                 Path(cfg["paths"]["reports_dir"]) / "model_metrics.json")

    # Persist a tidy metrics table directly to SQL.
    rows = []
    for m, name in ((rf_m, "random_forest"), (gb_m, "gradient_boosting")):
        rows.append({"model": name, "accuracy": m.accuracy, "roc_auc": m.roc_auc,
                     "mae": None, "rmse": None})
    if lstm_m:
        rows.append({"model": "lstm", "accuracy": None, "roc_auc": None,
                     "mae": lstm_m.mae, "rmse": lstm_m.rmse})
    metrics_tbl = cfg.get("database", {}).get("tables", {}).get("model_metrics", "model_metrics")
    db.write_pandas(pd.DataFrame(rows), metrics_tbl)

    log.info("Models + metrics written to %s and %s", models_dir, db.url)


if __name__ == "__main__":
    main()
