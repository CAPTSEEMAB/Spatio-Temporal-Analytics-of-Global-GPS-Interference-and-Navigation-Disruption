"""Predictive models for GPS interference disruption forecasting.

Per the synopsis we implement:
  * Random Forest classifier (high-risk grid/day prediction)
  * Gradient Boosting classifier
  * LSTM regressor for daily event-count forecasting

LSTM is only trained when TensorFlow is importable; otherwise the trainer
returns ``None`` and the rest of the pipeline still completes.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, mean_absolute_error,
    mean_squared_error, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_classification_features(df: pd.DataFrame, grid_deg: float = 2.0) -> pd.DataFrame:
    """Build per (date, grid-cell) feature rows for *forecasting* whether
    an active cell will be high-risk on day T.

    Target  : ``high_risk_T`` = 1 if the cell's events on day T are at or
              above the 90th-percentile of events across all cells active
              that day.
    Features: only signals computable strictly *before* day T (lagged
              counts, lagged severity / jamming / spoofing share, calendar
              features). No same-day aggregates are used.

    The panel is sparse (one row per active cell-day) which is the
    operational decision surface — "which currently active cells are
    likely to be high-risk tomorrow given their recent history".
    """
    d = df.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    d["date"] = d["timestamp"].dt.floor("D")
    d["lat_bin"] = (np.floor(d["latitude"] / grid_deg) * grid_deg).round(4)
    d["lon_bin"] = (np.floor(d["longitude"] / grid_deg) * grid_deg).round(4)

    grouped = d.groupby(["date", "lat_bin", "lon_bin"]).agg(
        events=("event_id", "count"),
        avg_severity=("severity", "mean"),
        max_severity=("severity", "max"),
        avg_kp=("kp_index", "mean"),
        affected_aircraft=("aircraft_id", "nunique"),
        jamming_n=("interference_type", lambda s: (s == "jamming").sum()),
        spoofing_n=("interference_type", lambda s: (s == "spoofing").sum()),
    ).reset_index().sort_values(["lat_bin", "lon_bin", "date"])

    # Target: same-day high-risk indicator (90th percentile across all cells
    # active that day).
    threshold = grouped.groupby("date")["events"].transform(lambda s: s.quantile(0.9))
    grouped["high_risk"] = (grouped["events"] >= threshold).astype(int)

    g = grouped.groupby(["lat_bin", "lon_bin"], group_keys=False)
    # Strictly-prior features (shifted by >= 1 day relative to the cell's
    # own observation history). NB: "lag1" here means "the previous time
    # this cell was active", which is the only history available in a
    # sparse panel; this is conservative but never leaks the target.
    grouped["events_lag1"] = g["events"].shift(1).fillna(0)
    grouped["events_lag2"] = g["events"].shift(2).fillna(0)
    grouped["events_roll3"] = (
        g["events"].shift(1).rolling(3, min_periods=1).mean().fillna(0).to_numpy()
    )
    grouped["sev_lag1"] = g["avg_severity"].shift(1).fillna(0)
    grouped["maxsev_lag1"] = g["max_severity"].shift(1).fillna(0)
    grouped["jam_lag1"] = g["jamming_n"].shift(1).fillna(0)
    grouped["spoof_lag1"] = g["spoofing_n"].shift(1).fillna(0)
    grouped["aircraft_lag1"] = g["affected_aircraft"].shift(1).fillna(0)
    grouped["kp_lag1"] = g["avg_kp"].shift(1).fillna(0)
    grouped["high_risk_lag1"] = g["high_risk"].shift(1).fillna(0)
    grouped["dow"] = grouped["date"].dt.dayofweek
    grouped["month"] = grouped["date"].dt.month
    return grouped.reset_index(drop=True)


def _split_xy(features: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    # Only lagged / calendar features -- no same-day signals.
    feature_cols = [
        "lat_bin", "lon_bin",
        "events_lag1", "events_lag2", "events_roll3",
        "sev_lag1", "maxsev_lag1",
        "jam_lag1", "spoof_lag1", "aircraft_lag1",
        "kp_lag1", "high_risk_lag1",
        "dow", "month",
    ]
    X = features[feature_cols].fillna(0.0)
    y = features["high_risk"].astype(int)
    return X, y


# ---------------------------------------------------------------------------
# Tree-based classifiers
# ---------------------------------------------------------------------------

@dataclass
class ClassifierMetrics:
    model: str
    accuracy: float
    roc_auc: float
    report: str
    feature_importance: Dict[str, float] = field(default_factory=dict)


def train_random_forest(features: pd.DataFrame, *, test_size=0.2, random_state=42) -> Tuple[RandomForestClassifier, ClassifierMetrics]:
    return _train_tree(RandomForestClassifier(
        n_estimators=200, max_depth=12, n_jobs=-1, random_state=random_state,
    ), features, test_size, random_state, name="random_forest")


def train_gradient_boosting(features: pd.DataFrame, *, test_size=0.2, random_state=42) -> Tuple[GradientBoostingClassifier, ClassifierMetrics]:
    return _train_tree(GradientBoostingClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05, random_state=random_state,
    ), features, test_size, random_state, name="gradient_boosting")


def _train_tree(model, features, test_size, random_state, name):
    X, y = _split_xy(features)
    if y.nunique() < 2:
        # Pathological case: degenerate target — return dummy metrics.
        model.fit(X, y)
        return model, ClassifierMetrics(name, accuracy=float((y == y.iloc[0]).mean()), roc_auc=float("nan"), report="degenerate target")
    # Time-based split: train on the earlier portion, test on the most
    # recent ``test_size`` fraction. This avoids leaking future information
    # into the training set when forecasting.
    if "date" in features.columns:
        order = features["date"].argsort(kind="mergesort").to_numpy()
        X = X.iloc[order].reset_index(drop=True)
        y = y.iloc[order].reset_index(drop=True)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    else:  # pragma: no cover - defensive
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y,
        )
    if y_test.nunique() < 2 or y_train.nunique() < 2:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        return model, ClassifierMetrics(
            name, accuracy=float(accuracy_score(y_test, pred)),
            roc_auc=float("nan"),
            report="single-class fold",
            feature_importance=dict(zip(X.columns, map(float, getattr(model, "feature_importances_", [0]*len(X.columns))))),
        )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = ClassifierMetrics(
        model=name,
        accuracy=float(accuracy_score(y_test, pred)),
        roc_auc=float(roc_auc_score(y_test, proba)),
        report=classification_report(y_test, pred, digits=3),
        feature_importance=dict(zip(X.columns, map(float, model.feature_importances_))),
    )
    return model, metrics


# ---------------------------------------------------------------------------
# LSTM forecaster
# ---------------------------------------------------------------------------

@dataclass
class LSTMMetrics:
    model: str
    mae: float
    rmse: float
    sequence_length: int
    epochs: int


def train_lstm(
    daily: pd.DataFrame,
    sequence_length: int = 14,
    epochs: int = 10,
    batch_size: int = 64,
) -> Tuple[Optional[object], Optional[LSTMMetrics]]:
    """Train an LSTM to forecast next-day event counts. Returns (None, None)
    if TensorFlow is not available."""
    try:
        import tensorflow as tf  # noqa: WPS433
    except Exception:  # pragma: no cover - TF optional
        return None, None

    series = daily.sort_values("date")["events"].astype("float32").to_numpy()
    if len(series) < sequence_length + 10:
        return None, None

    scaler = StandardScaler()
    scaled = scaler.fit_transform(series.reshape(-1, 1)).flatten()

    X, y = [], []
    for i in range(len(scaled) - sequence_length):
        X.append(scaled[i:i + sequence_length])
        y.append(scaled[i + sequence_length])
    X = np.asarray(X)[..., np.newaxis]
    y = np.asarray(y)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    tf.random.set_seed(42)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(sequence_length, 1)),
        tf.keras.layers.LSTM(64, return_sequences=False),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs, batch_size=batch_size, verbose=0,
    )
    pred_scaled = model.predict(X_test, verbose=0).flatten()
    pred = scaler.inverse_transform(pred_scaled.reshape(-1, 1)).flatten()
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    metrics = LSTMMetrics(
        model="lstm",
        mae=float(mean_absolute_error(actual, pred)),
        rmse=float(np.sqrt(mean_squared_error(actual, pred))),
        sequence_length=sequence_length,
        epochs=epochs,
    )
    return (model, scaler), metrics


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_pickle(obj, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)
    return path


def save_metrics(metrics_list, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for m in metrics_list:
        if m is None:
            continue
        payload.append(asdict(m) if hasattr(m, "__dataclass_fields__") else dict(m))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path
