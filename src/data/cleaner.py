import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import DATASET_YEAR


def filter_date_range(df: pd.DataFrame, year: int = DATASET_YEAR) -> pd.DataFrame:
    mask = (
        df["tpep_pickup_datetime"].dt.year == year
    )
    return df[mask].copy()


def remove_invalid_trips(df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        (df["passenger_count"] > 0)
        & (df["trip_distance"] > 0)
        & (df["fare_amount"] >= 2.50)
        & df["PULocationID"].notna()
    )
    return df[mask].copy()


def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> pd.DataFrame:
    if columns is None:
        columns = ["trip_distance", "fare_amount"]
    mask = pd.Series(True, index=df.index)
    for col in columns:
        lo = df[col].quantile(lower_q)
        hi = df[col].quantile(upper_q)
        mask &= df[col].between(lo, hi)
    return df[mask].copy()


def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    print(f"  Raw rows:              {n0:>12,}")

    df = filter_date_range(df)
    print(f"  After date filter:     {len(df):>12,}  (−{n0 - len(df):,})")

    n1 = len(df)
    df = remove_invalid_trips(df)
    print(f"  After invalid filter:  {len(df):>12,}  (−{n1 - len(df):,})")

    n2 = len(df)
    df = remove_outliers_iqr(df)
    print(f"  After IQR clip:        {len(df):>12,}  (−{n2 - len(df):,})")

    total_removed = n0 - len(df)
    print(f"  Total removed: {total_removed:,} ({total_removed / n0:.1%})")
    return df
