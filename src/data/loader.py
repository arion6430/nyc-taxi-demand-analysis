import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import DATA_RAW_DIR, RAW_COLUMNS, DATASET_YEAR


def load_month(filepath: Path) -> pd.DataFrame:
    df = pd.read_parquet(filepath, engine="pyarrow", columns=RAW_COLUMNS)
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])
    return df


def load_all_months(raw_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    files = sorted(Path(raw_dir).glob("yellow_tripdata_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {raw_dir}")

    parts = []
    for f in files:
        print(f"  Loading {f.name} ...", end=" ")
        df = load_month(f)
        print(f"{len(df):,} rows")
        parts.append(df)

    full = pd.concat(parts, ignore_index=True)
    print(f"\nTotal rows: {len(full):,}  |  Memory: {full.memory_usage(deep=True).sum() / 1e9:.2f} GB")
    return full


def validate_schema(df: pd.DataFrame) -> bool:
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if not pd.api.types.is_datetime64_any_dtype(df["tpep_pickup_datetime"]):
        raise TypeError("tpep_pickup_datetime must be datetime64")
    return True
