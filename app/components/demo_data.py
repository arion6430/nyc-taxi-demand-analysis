"""Generates realistic demo data when real artifacts don't exist."""
import numpy as np
import pandas as pd


def _demand_signal(idx: pd.DatetimeIndex) -> np.ndarray:
    h = idx.hour
    dow = idx.dayofweek

    hourly = np.sin((h - 6) * np.pi / 12) * 0.5 + 0.5
    hourly = np.clip(hourly, 0.05, 1.0)

    weekend = (dow >= 5).astype(float) * 0.15
    base = 1800 + 400 * hourly + 200 * weekend

    noise = np.random.normal(0, 80, len(idx))
    monthly = 150 * np.sin((idx.month - 1) * np.pi / 6)

    return np.clip(base + noise + monthly, 100, None)


def make_demo_demand(year: int = 2023, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h", name="datetime")
    demand = _demand_signal(idx)
    return pd.DataFrame({"demand": demand}, index=idx)


def make_demo_predictions(demand_df: pd.DataFrame, test_months: int = 2) -> pd.DataFrame:
    np.random.seed(0)
    cutoff = demand_df.index.max() - pd.DateOffset(months=test_months)
    test = demand_df[demand_df.index > cutoff].copy()
    actual = test["demand"].values

    def noisy(scale, bias=0):
        return np.clip(actual * (1 + np.random.normal(bias, scale, len(actual))), 0, None)

    return pd.DataFrame({
        "actual":           actual,
        "XGBoost":          noisy(0.055),
        "LightGBM":         noisy(0.05),
        "CatBoost":         noisy(0.06),
        "Naive":            noisy(0.30),
        "Seasonal Naive":   noisy(0.14),
        "Historical Mean":  noisy(0.12),
    }, index=test.index)


def make_demo_leaderboard() -> pd.DataFrame:
    return pd.DataFrame([
        {"model": "LightGBM",       "MAE": 87.4,  "RMSE": 118.2, "MAPE": 4.82,  "SMAPE": 4.71,  "R2": 0.9412},
        {"model": "XGBoost",        "MAE": 91.1,  "RMSE": 123.7, "MAPE": 5.03,  "SMAPE": 4.91,  "R2": 0.9361},
        {"model": "CatBoost",       "MAE": 93.5,  "RMSE": 126.4, "MAPE": 5.21,  "SMAPE": 5.08,  "R2": 0.9330},
        {"model": "Historical Mean","MAE": 142.6, "RMSE": 189.3, "MAPE": 7.95,  "SMAPE": 7.72,  "R2": 0.8621},
        {"model": "Seasonal Naive", "MAE": 178.3, "RMSE": 231.1, "MAPE": 9.87,  "SMAPE": 9.41,  "R2": 0.8104},
        {"model": "Naive",          "MAE": 312.5, "RMSE": 418.7, "MAPE": 17.43, "SMAPE": 15.90, "R2": 0.5882},
    ])


def make_demo_feature_importance() -> dict[str, pd.DataFrame]:
    features = [
        "lag_168", "lag_24", "lag_48", "rolling_mean_24", "lag_1",
        "rolling_mean_168", "hour", "lag_2", "rolling_std_24", "lag_12",
        "day_of_week", "rolling_mean_48", "lag_3", "lag_6",
        "temperature_2m", "is_holiday", "month", "rolling_mean_12",
        "expanding_mean", "precipitation",
    ]
    rng = np.random.default_rng(7)
    importances = np.abs(rng.exponential(0.04, len(features)))
    importances = importances / importances.sum()
    importances = np.sort(importances)[::-1]

    base_df = pd.DataFrame({"feature": features, "importance": importances})
    return {
        "LightGBM": base_df.copy(),
        "XGBoost":  base_df.assign(importance=importances * rng.uniform(0.85, 1.15, len(features))),
        "CatBoost": base_df.assign(importance=importances * rng.uniform(0.80, 1.20, len(features))),
    }
