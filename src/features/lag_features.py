import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import LAG_HOURS


def add_lag_features(df: pd.DataFrame, lags: list[int] = LAG_HOURS) -> pd.DataFrame:
    df = df.copy()
    for lag in lags:
        df[f"demand_lag_{lag}h"] = df["demand"].shift(lag)
    return df


def add_diff_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["demand_diff_1h"]  = df["demand"].diff(1)
    df["demand_diff_24h"] = df["demand"].diff(24)
    df["demand_diff_168h"] = df["demand"].diff(168)
    return df
