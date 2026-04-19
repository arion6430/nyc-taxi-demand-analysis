import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import ROLLING_WINDOWS


def add_rolling_features(
    df: pd.DataFrame, windows: list[int] = ROLLING_WINDOWS
) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        shifted = df["demand"].shift(1)  # avoid leakage — exclude current hour
        df[f"demand_rolling_mean_{w}h"] = shifted.rolling(w, min_periods=1).mean()
        df[f"demand_rolling_std_{w}h"]  = shifted.rolling(w, min_periods=1).std().fillna(0)
    return df


def add_expanding_mean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["demand_expanding_mean"] = df["demand"].shift(1).expanding(min_periods=1).mean()
    return df
