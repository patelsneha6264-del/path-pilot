"""ML travel-time prediction module using XGBoost (with sklearn fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from config.settings import MODELS_DIR, ROAD_CLASS_SPEED_KMPH, WEATHER_OPTIONS
from src.utils.geo import save_json

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

WEATHER_ID_MAP = {w: i for i, w in enumerate(WEATHER_OPTIONS)}
WEATHER_SLOWDOWN = {
    0: 1.00,  # Clear
    1: 1.04,  # Cloudy
    2: 1.18,  # Rain
    3: 1.38,  # Heavy Rain
    4: 1.28,  # Fog
}

FEATURE_COLS = [
    "distance_km",
    "freeflow_speed_kmph",
    "hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "weather_id",
    "road_class_id",
]

MODEL_PATH = MODELS_DIR / "travel_time_xgb.joblib"
METRICS_PATH = MODELS_DIR / "travel_time_metrics.json"


def _traffic_multiplier_truth(
    hour: np.ndarray,
    day_of_week: np.ndarray,
    weather_id: np.ndarray,
    road_class_id: np.ndarray,
) -> np.ndarray:
    """Ground-truth synthetic urban congestion factor (mirrors Indian metro rush patterns)."""
    is_weekend = (day_of_week >= 5).astype(np.float64)

    # Morning peak (09:00) and evening peak (18:30)
    morning_peak = 0.62 * np.exp(-0.5 * ((hour - 9.2) / 1.45) ** 2)
    evening_peak = 0.78 * np.exp(-0.5 * ((hour - 18.5) / 1.85) ** 2)
    midday_bump = 0.18 * np.exp(-0.5 * ((hour - 13.5) / 2.2) ** 2)

    # Weekends have milder midday leisure peaks and lower morning commute
    weekday_factor = 1.0 - 0.35 * is_weekend
    rush = (morning_peak + evening_peak + midday_bump) * weekday_factor

    # Friday evening extra congestion
    fri_evening = ((day_of_week == 4) & (hour >= 17) & (hour <= 21)).astype(np.float64) * 0.12

    # Arterial roads congest most, residential moderately, highways less except peak bottlenecks
    rc_sensitivity = np.where(road_class_id == 1, 1.15, np.where(road_class_id == 2, 0.90, 0.80))

    weather_mult = np.vectorize(WEATHER_SLOWDOWN.get)(weather_id).astype(np.float64)
    # Rain compounds congestion even more during rush hour
    mult = (1.0 + (rush + fri_evening) * rc_sensitivity) * weather_mult
    return np.clip(mult, 0.95, 3.2)


def generate_traffic_training_data(n_samples: int = 12000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic historical road-segment travel-time dataset."""
    rng = np.random.default_rng(seed)

    road_class_id = rng.choice([0, 1, 2], size=n_samples, p=[0.28, 0.44, 0.28])
    base_speeds = np.where(
        road_class_id == 0,
        ROAD_CLASS_SPEED_KMPH["highway"],
        np.where(road_class_id == 1, ROAD_CLASS_SPEED_KMPH["arterial"], ROAD_CLASS_SPEED_KMPH["residential"]),
    )
    freeflow_speed = base_speeds * rng.uniform(0.88, 1.12, size=n_samples)
    distance_km = np.clip(rng.lognormal(mean=1.1, sigma=0.65, size=n_samples), 0.3, 25.0)
    hour = rng.integers(0, 24, size=n_samples).astype(np.float64)
    day_of_week = rng.integers(0, 7, size=n_samples)
    weather_id = rng.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.48, 0.22, 0.16, 0.06, 0.08])

    congestion = _traffic_multiplier_truth(hour, day_of_week, weather_id, road_class_id)
    noise = rng.normal(1.0, 0.075, size=n_samples)
    actual_speed = np.clip(freeflow_speed / (congestion * np.clip(noise, 0.80, 1.25)), 6.0, 90.0)
    freeflow_time_min = (distance_km / freeflow_speed) * 60.0
    travel_time_min = (distance_km / actual_speed) * 60.0

    df = pd.DataFrame(
        {
            "distance_km": distance_km,
            "freeflow_speed_kmph": freeflow_speed,
            "hour": hour,
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            "day_of_week": day_of_week,
            "is_weekend": (day_of_week >= 5).astype(int),
            "weather_id": weather_id,
            "road_class_id": road_class_id,
            "freeflow_time_min": freeflow_time_min,
            "congestion_factor": travel_time_min / freeflow_time_min,
            "travel_time_min": travel_time_min,
        }
    )
    return df


def _eval_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 0.1, None))) * 100.0)
    return {
        "mae_min": round(mae, 3),
        "rmse_min": round(rmse, 3),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
    }


def train_and_save_model(
    n_samples: int = 12000,
    seed: int = 42,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Train XGBoost (or fallback GBDT) + Random Forest comparison and persist best model."""
    df = generate_traffic_training_data(n_samples=n_samples, seed=seed)
    X = df[FEATURE_COLS]
    # Predicting congestion multiplier improves generalization across unseen distances
    y_mult = df["congestion_factor"].to_numpy()
    y_time = df["travel_time_min"].to_numpy()
    ff_time = df["freeflow_time_min"].to_numpy()

    X_train, X_test, ym_train, ym_test, yt_train, yt_test, ff_train, ff_test = train_test_split(
        X, y_mult, y_time, ff_time, test_size=0.2, random_state=seed
    )

    if HAS_XGBOOST:
        model_name = "XGBoost Regressor"
        primary_model = XGBRegressor(
            n_estimators=260,
            max_depth=6,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=4,
            verbosity=0,
        )
    else:
        model_name = "Gradient Boosting Regressor (sklearn)"
        primary_model = GradientBoostingRegressor(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            random_state=seed,
        )

    primary_model.fit(X_train, ym_train)
    pred_mult = np.clip(primary_model.predict(X_test), 0.90, 3.6)
    pred_time = pred_mult * ff_test

    # Static free-flow baseline evaluation
    static_metrics = _eval_regression(yt_test, ff_test)
    primary_metrics = _eval_regression(yt_test, pred_time)

    # Lightweight Random Forest comparison model
    rf_model = RandomForestRegressor(
        n_estimators=120, max_depth=12, random_state=seed, n_jobs=-1
    )
    rf_model.fit(X_train, ym_train)
    rf_pred_time = np.clip(rf_model.predict(X_test), 0.90, 3.6) * ff_test
    rf_metrics = _eval_regression(yt_test, rf_pred_time)

    # Feature importance dictionary
    importances = {
        feat: round(float(imp), 4)
        for feat, imp in sorted(
            zip(FEATURE_COLS, primary_model.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    # Subsample actual vs predicted points for dashboard scatter plot
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(yt_test), size=min(350, len(yt_test)), replace=False)

    # Build diurnal congestion curve (0-23h) on arterial road: Clear vs Rain
    hours = np.arange(24, dtype=np.float64)
    diurnal = {}
    for label, w_id, dow in [
        ("Weekday - Clear", 0, 1),
        ("Weekday - Rain", 2, 1),
        ("Weekend - Clear", 0, 6),
    ]:
        curve_df = pd.DataFrame(
            {
                "distance_km": np.full(24, 5.0),
                "freeflow_speed_kmph": np.full(24, ROAD_CLASS_SPEED_KMPH["arterial"]),
                "hour": hours,
                "hour_sin": np.sin(2.0 * np.pi * hours / 24.0),
                "hour_cos": np.cos(2.0 * np.pi * hours / 24.0),
                "day_of_week": np.full(24, dow),
                "is_weekend": np.full(24, 1 if dow >= 5 else 0),
                "weather_id": np.full(24, w_id),
                "road_class_id": np.full(24, 1),
            }
        )
        diurnal[label] = [round(float(v), 3) for v in np.clip(primary_model.predict(curve_df), 0.9, 3.6)]

    metadata = {
        "model_name": model_name,
        "has_xgboost": HAS_XGBOOST,
        "n_samples": n_samples,
        "features": FEATURE_COLS,
        "metrics": {
            model_name: primary_metrics,
            "Random Forest": rf_metrics,
            "Static Free-Flow (No ML)": static_metrics,
        },
        "feature_importance": importances,
        "scatter_sample": {
            "actual_min": [round(float(v), 2) for v in yt_test[sample_idx]],
            "predicted_min": [round(float(v), 2) for v in pred_time[sample_idx]],
            "freeflow_min": [round(float(v), 2) for v in ff_test[sample_idx]],
        },
        "diurnal_curve": diurnal,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": primary_model, "metadata": metadata}, model_path)
    save_json(metadata, metrics_path)
    return {"model": primary_model, "metadata": metadata}


def load_or_train_model(
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict[str, Any]:
    """Load cached travel-time predictor, or train automatically on first run."""
    if model_path.exists():
        try:
            bundle = joblib.load(model_path)
            if isinstance(bundle, dict) and "model" in bundle and "metadata" in bundle:
                return bundle
        except Exception:
            pass
    return train_and_save_model(model_path=model_path, metrics_path=metrics_path)


def predict_time_matrix(
    dist_km: np.ndarray,
    freeflow_time_min: np.ndarray,
    freeflow_speed_kmph: np.ndarray,
    road_class_matrix: np.ndarray,
    hour: int,
    day_of_week: int,
    weather: str,
    model_bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Predict full N x N travel-time matrix under current time/day/weather context.

    Returns `(predicted_time_min, ground_truth_time_min)` where ground_truth represents
    realized road travel time with minor stochastic noise (used for ablation accuracy tests).
    """
    n = dist_km.shape[0]
    w_id = WEATHER_ID_MAP.get(weather, 0)
    is_wknd = 1 if day_of_week >= 5 else 0

    d_flat = dist_km.ravel()
    s_flat = freeflow_speed_kmph.ravel()
    rc_flat = road_class_matrix.ravel()
    size = len(d_flat)

    X = pd.DataFrame(
        {
            "distance_km": d_flat,
            "freeflow_speed_kmph": s_flat,
            "hour": np.full(size, float(hour)),
            "hour_sin": np.full(size, np.sin(2.0 * np.pi * hour / 24.0)),
            "hour_cos": np.full(size, np.cos(2.0 * np.pi * hour / 24.0)),
            "day_of_week": np.full(size, day_of_week),
            "is_weekend": np.full(size, is_wknd),
            "weather_id": np.full(size, w_id),
            "road_class_id": rc_flat,
        }
    )

    model = model_bundle["model"]
    pred_mult = np.clip(model.predict(X), 0.95, 3.5).reshape(n, n)
    pred_time = freeflow_time_min * pred_mult
    np.fill_diagonal(pred_time, 0.0)

    # Realized traffic (for honest ablation & actual-vs-plan evaluation)
    true_mult = _traffic_multiplier_truth(
        np.full(size, float(hour)),
        np.full(size, day_of_week),
        np.full(size, w_id),
        rc_flat,
    ).reshape(n, n)
    rng = np.random.default_rng(1000 + hour * 13 + day_of_week * 7 + w_id)
    noise = rng.normal(1.0, 0.04, size=(n, n))
    noise = 0.5 * (noise + noise.T)
    realized_time = freeflow_time_min * true_mult * np.clip(noise, 0.9, 1.12)
    np.fill_diagonal(realized_time, 0.0)

    return pred_time, realized_time
