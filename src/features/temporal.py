import numpy as np
import pandas as pd


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    idx = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.to_datetime(df.index)

    df = df.copy()
    df["hour"]          = idx.hour
    df["day_of_week"]   = idx.dayofweek          # 0=Mon … 6=Sun
    df["day_of_month"]  = idx.day
    df["month"]         = idx.month
    df["quarter"]       = idx.quarter
    df["week_of_year"]  = idx.isocalendar().week.astype(int)
    df["is_weekend"]    = (idx.dayofweek >= 5).astype(int)
    df["is_rush_hour"]  = (
        ((idx.hour >= 7) & (idx.hour <= 9))
        | ((idx.hour >= 16) & (idx.hour <= 19))
    ).astype(int)

    # Cyclical encodings — preserve periodicity for tree models & neural nets
    df["hour_sin"]  = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * idx.hour / 24)
    df["dow_sin"]   = np.sin(2 * np.pi * idx.dayofweek / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * idx.dayofweek / 7)
    df["month_sin"] = np.sin(2 * np.pi * idx.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * idx.month / 12)

    return df
