import pandas as pd
import numpy as np


def naive_forecast(train: pd.Series, test: pd.Series) -> pd.Series:
    last_value = train.iloc[-1]
    return pd.Series(last_value, index=test.index)


def seasonal_naive_forecast(
    train: pd.Series, test: pd.Series, period: int = 168
) -> pd.Series:
    combined = pd.concat([train, test])
    preds = []
    for i in range(len(train), len(combined)):
        preds.append(combined.iloc[i - period])
    return pd.Series(preds, index=test.index)


def historical_mean_forecast(train: pd.Series, test: pd.Series) -> pd.Series:
    df_train = train.to_frame("demand")
    df_train["hour"]        = df_train.index.hour
    df_train["day_of_week"] = df_train.index.dayofweek
    lookup = df_train.groupby(["hour", "day_of_week"])["demand"].mean()

    preds = []
    for ts in test.index:
        key = (ts.hour, ts.dayofweek)
        preds.append(lookup.get(key, train.mean()))
    return pd.Series(preds, index=test.index)


def run_all_baselines(
    train: pd.Series, test: pd.Series
) -> dict[str, pd.Series]:
    return {
        "Naive":            naive_forecast(train, test),
        "Seasonal Naive":   seasonal_naive_forecast(train, test),
        "Historical Mean":  historical_mean_forecast(train, test),
    }
