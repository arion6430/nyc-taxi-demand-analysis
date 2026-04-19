import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import DATASET_YEAR, HOURLY_DEMAND_PATH


def aggregate_citywide_hourly(df: pd.DataFrame) -> pd.DataFrame:
    ts = (
        df.set_index("tpep_pickup_datetime")
        .resample("h")["PULocationID"]
        .count()
        .rename("demand")
    )
    full_idx = pd.date_range(
        start=f"{DATASET_YEAR}-01-01",
        end=f"{DATASET_YEAR}-12-31 23:00",
        freq="h",
        tz=None,
    )
    ts = ts.reindex(full_idx, fill_value=0)
    ts.index.name = "datetime"
    print(f"  Hourly demand shape: {ts.shape}  |  zeros: {(ts == 0).sum()}")
    return ts.to_frame()


def aggregate_by_zone_hourly(df: pd.DataFrame, top_n_zones: int = 20) -> pd.DataFrame:
    top_zones = (
        df["PULocationID"].value_counts().head(top_n_zones).index.tolist()
    )
    subset = df[df["PULocationID"].isin(top_zones)].copy()
    zone_ts = (
        subset.groupby([pd.Grouper(key="tpep_pickup_datetime", freq="h"), "PULocationID"])
        .size()
        .rename("demand")
    )
    zone_ts.index.names = ["datetime", "zone_id"]
    return zone_ts.to_frame()


def save_hourly_demand(ts: pd.DataFrame, path: Path = HOURLY_DEMAND_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts.to_parquet(path, engine="pyarrow")
    print(f"  Saved → {path}  ({path.stat().st_size / 1e3:.1f} KB)")
