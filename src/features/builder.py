import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import FEATURES_PATH, TEST_MONTHS, LAG_HOURS, ROLLING_WINDOWS
from src.features.temporal import add_temporal_features
from src.features.lag_features import add_lag_features, add_diff_features
from src.features.rolling_stats import add_rolling_features, add_expanding_mean
from src.data.external import merge_external_features


def build_feature_matrix(
    demand_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    holiday_df: pd.DataFrame,
    lags: list[int] | None = None,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    lags    = lags    or LAG_HOURS
    windows = windows or ROLLING_WINDOWS

    df = demand_df.copy()
    df = merge_external_features(df, weather_df, holiday_df)
    df = add_temporal_features(df)
    df = add_lag_features(df, lags)
    df = add_diff_features(df)
    df = add_rolling_features(df, windows)
    df = add_expanding_mean(df)

    # Drop rows where lag features are NaN (initial lookback period)
    df = df.dropna()
    print(f"  Feature matrix: {df.shape}  |  columns: {df.columns.tolist()[:5]} ...")
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"demand", "holiday_name"}
    return [c for c in df.columns if c not in exclude]


def train_test_split_temporal(
    df: pd.DataFrame, test_months: int = TEST_MONTHS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = df.index.max() - pd.DateOffset(months=test_months)
    train = df[df.index <= cutoff]
    test  = df[df.index >  cutoff]
    print(
        f"  Train: {train.index[0].date()} → {train.index[-1].date()}  ({len(train):,} rows)\n"
        f"  Test:  {test.index[0].date()}  → {test.index[-1].date()}   ({len(test):,} rows)"
    )
    return train, test


def save_features(df: pd.DataFrame, path: Path = FEATURES_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow")
    print(f"  Saved → {path}  ({path.stat().st_size / 1e3:.0f} KB)")
