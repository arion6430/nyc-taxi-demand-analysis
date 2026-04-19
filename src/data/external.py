import sys
from pathlib import Path

import pandas as pd
import requests
import holidays as hol

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import DATASET_YEAR, NYC_LAT, NYC_LON, WEATHER_PATH, HOLIDAYS_PATH


def fetch_weather_open_meteo(
    year: int = DATASET_YEAR,
    lat: float = NYC_LAT,
    lon: float = NYC_LON,
) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": "temperature_2m,precipitation,snowfall,windspeed_10m,weathercode",
        "timezone": "America/New_York",
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()["hourly"]

    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"])
    df = df.rename(columns={"time": "datetime"})
    df = df.set_index("datetime")
    print(f"  Weather fetched: {df.shape}  ({df.index[0]} → {df.index[-1]})")
    return df


def build_holiday_dataframe(year: int = DATASET_YEAR) -> pd.DataFrame:
    ny_holidays = hol.US(state="NY", years=year)
    holiday_dates = set(ny_holidays.keys())

    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    df = pd.DataFrame({"date": idx})
    df["is_holiday"] = df["date"].dt.date.isin(holiday_dates).astype(int)
    df["holiday_name"] = df["date"].dt.date.map(lambda d: ny_holidays.get(d, ""))
    df = df.set_index("date")
    print(f"  Holidays: {df['is_holiday'].sum()} days flagged")
    return df


def save_weather(df: pd.DataFrame, path: Path = WEATHER_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"  Saved weather → {path}")


def save_holidays(df: pd.DataFrame, path: Path = HOLIDAYS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"  Saved holidays → {path}")


def load_weather(path: Path = WEATHER_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="datetime", parse_dates=True)
    return df


def load_holidays(path: Path = HOLIDAYS_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    return df


def merge_external_features(
    demand_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    holiday_df: pd.DataFrame,
) -> pd.DataFrame:
    df = demand_df.copy()
    df = df.join(weather_df, how="left")
    df["date"] = df.index.normalize()
    df = df.merge(
        holiday_df[["is_holiday", "holiday_name"]],
        left_on="date",
        right_index=True,
        how="left",
    )
    df = df.drop(columns=["date"])
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
    df["holiday_name"] = df["holiday_name"].fillna("")
    weather_cols = ["temperature_2m", "precipitation", "snowfall", "windspeed_10m", "weathercode"]
    for col in weather_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    return df
