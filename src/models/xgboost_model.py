import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import XGBOOST_PARAMS
from src.evaluation.metrics import evaluate_model


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    params: dict | None = None,
) -> xgb.XGBRegressor:
    p = {**XGBOOST_PARAMS, **(params or {})}
    model = xgb.XGBRegressor(**p)

    fit_kwargs: dict = {}
    if X_val is not None and y_val is not None:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["verbose"] = False

    model.fit(X_train, y_train, **fit_kwargs)
    return model


def xgb_time_series_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = 5,
    params: dict | None = None,
) -> pd.DataFrame:
    X = df[feature_cols].values
    y = df["demand"].values
    tscv = TimeSeriesSplit(n_splits=n_splits)
    records = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        model = train_xgboost(
            pd.DataFrame(X[train_idx], columns=feature_cols),
            pd.Series(y[train_idx]),
            params=params,
        )
        preds = model.predict(X[val_idx])
        records.append({
            "fold": fold + 1,
            **evaluate_model(f"XGB_fold{fold+1}", y[val_idx], preds),
        })
    return pd.DataFrame(records)


def get_feature_importance(
    model: xgb.XGBRegressor, feature_names: list[str]
) -> pd.DataFrame:
    return (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
