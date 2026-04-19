import sys
from pathlib import Path

import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics

sys.path.insert(0, str(Path(__file__).parents[2]))


WEATHER_REGRESSORS = ["temperature_2m", "precipitation", "snowfall", "windspeed_10m"]


def prepare_prophet_df(
    df: pd.DataFrame, regressors: list[str] | None = None
) -> pd.DataFrame:
    out = df.reset_index().rename(columns={"datetime": "ds", "demand": "y"})
    if regressors:
        cols = ["ds", "y"] + [r for r in regressors if r in out.columns]
        out = out[cols]
    return out


def fit_prophet(
    df: pd.DataFrame,
    regressors: list[str] | None = None,
    yearly_seasonality: bool = True,
    weekly_seasonality: bool = True,
    daily_seasonality: bool = True,
    changepoint_prior_scale: float = 0.05,
) -> Prophet:
    model = Prophet(
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
        daily_seasonality=daily_seasonality,
        changepoint_prior_scale=changepoint_prior_scale,
    )
    if regressors:
        for r in regressors:
            if r in df.columns:
                model.add_regressor(r)
    model.fit(df)
    return model


def prophet_forecast(
    model: Prophet, future_df: pd.DataFrame
) -> pd.DataFrame:
    forecast = model.predict(future_df)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]


def make_future_df(
    model: Prophet,
    test_df: pd.DataFrame,
    regressors: list[str] | None = None,
) -> pd.DataFrame:
    future = model.make_future_dataframe(periods=len(test_df), freq="h")
    if regressors and test_df is not None:
        for r in regressors:
            if r in test_df.columns:
                # Append test regressor values to future frame
                future = future.merge(
                    test_df[["ds", r]], on="ds", how="left"
                )
    return future


def prophet_cross_validate(
    model: Prophet,
    initial: str = "270 days",
    period: str = "30 days",
    horizon: str = "60 days",
) -> pd.DataFrame:
    cv_results = cross_validation(model, initial=initial, period=period, horizon=horizon)
    return performance_metrics(cv_results)
