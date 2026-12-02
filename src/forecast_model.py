from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def resample_hourly(df_1min: pd.DataFrame) -> pd.DataFrame:
    """Resample 1-minute telemetry (excluding frozen sensor intervals) to 1-hour means."""
    required = {"timestamp", "p_el_kw", "t_aussen_c"}
    missing = required.difference(df_1min.columns)
    if missing:
        raise ValueError(f"Missing columns for hourly resampling: {sorted(missing)}")

    df = df_1min.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="raise")
    if "is_sensor_frozen" in df.columns:
        df.loc[df["is_sensor_frozen"], "p_el_kw"] = np.nan

    df = df.set_index("timestamp").sort_index()
    hourly = df[["p_el_kw", "t_aussen_c"]].resample("1h").mean()
    hourly["p_el_kw"] = hourly["p_el_kw"].interpolate(method="time", limit=3)
    hourly["t_aussen_c"] = hourly["t_aussen_c"].interpolate(method="time", limit=3)
    return hourly.dropna()


def build_forecast_dataset(
    df_hourly: pd.DataFrame,
    horizon_hours: int = 24,
) -> tuple[pd.DataFrame, pd.Series]:
    """Construct causal feature matrix X and future target y = P_el(t + horizon_hours)."""
    if horizon_hours < 1:
        raise ValueError("horizon_hours must be >= 1")
    if not isinstance(df_hourly.index, pd.DatetimeIndex):
        raise TypeError("df_hourly must have a DatetimeIndex")
    if not df_hourly.index.is_monotonic_increasing:
        raise ValueError("df_hourly index must be sorted chronologically")

    required_columns = {"p_el_kw", "t_aussen_c"}
    missing = required_columns.difference(df_hourly.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    hour = df_hourly.index.hour
    X = pd.DataFrame(index=df_hourly.index)
    X["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    X["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    X["t_aussen_c"] = df_hourly["t_aussen_c"]
    X["p_el_lag_1h"] = df_hourly["p_el_kw"].shift(1)
    X["p_el_lag_24h"] = df_hourly["p_el_kw"].shift(24)
    X["p_el_roll_24h"] = df_hourly["p_el_kw"].rolling(window=24, min_periods=24).mean()

    y = df_hourly["p_el_kw"].shift(-horizon_hours)

    valid_rows = X.notna().all(axis=1) & y.notna()
    return X.loc[valid_rows], y.loc[valid_rows]


def evaluate_forecast_model(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 4,
    gap_hours: int = 24,
) -> dict[str, float]:
    """Evaluate Ridge regression against 24h persistence using chronological TimeSeriesSplit."""
    if "p_el_lag_24h" not in X.columns:
        raise ValueError("X must contain 'p_el_lag_24h' for seasonal persistence baseline")

    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap_hours)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    ridge_maes: list[float] = []
    ridge_rmses: list[float] = []
    baseline_maes: list[float] = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        ridge_pred = model.predict(X_test)
        baseline_pred = X_test["p_el_lag_24h"]

        ridge_maes.append(float(mean_absolute_error(y_test, ridge_pred)))
        ridge_rmses.append(float(root_mean_squared_error(y_test, ridge_pred)))
        baseline_maes.append(float(mean_absolute_error(y_test, baseline_pred)))

    return {
        "ridge_mae_kw": round(float(np.mean(ridge_maes)), 4),
        "ridge_rmse_kw": round(float(np.mean(ridge_rmses)), 4),
        "baseline_mae_kw": round(float(np.mean(baseline_maes)), 4),
    }


def fit_and_predict_latest(
    X: pd.DataFrame,
    y: pd.Series,
    test_hours: int = 48,
    gap_hours: int = 24,
) -> pd.DataFrame:
    """Train on historical window with embargo gap and return holdout predictions."""
    split_idx = len(X) - test_hours
    if split_idx <= gap_hours + 24:
        raise ValueError("Insufficient samples for train/embargo/test split")

    X_train, y_train = X.iloc[: split_idx - gap_hours], y.iloc[: split_idx - gap_hours]
    X_test, y_test = X.iloc[split_idx:], y.iloc[split_idx:]

    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)

    return pd.DataFrame(
        {
            "actual_kw": y_test,
            "ridge_pred_kw": model.predict(X_test),
            "baseline_pred_kw": X_test["p_el_lag_24h"],
        },
        index=X_test.index,
    )