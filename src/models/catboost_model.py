import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from catboost import CatBoostRegressor, Pool

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import CATBOOST_PARAMS
from src.evaluation.metrics import evaluate_model


def train_catboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    params: dict | None = None,
) -> CatBoostRegressor:
    p = {**CATBOOST_PARAMS, **(params or {})}
    model = CatBoostRegressor(**p)

    if X_val is not None and y_val is not None:
        train_pool = Pool(X_train, y_train)
        val_pool   = Pool(X_val,   y_val)
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=50)
    else:
        model.fit(X_train, y_train)

    return model


def catboost_time_series_cv(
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
        model = train_catboost(
            pd.DataFrame(X[train_idx], columns=feature_cols),
            pd.Series(y[train_idx]),
            params=params,
        )
        preds = model.predict(X[val_idx])
        records.append({
            "fold": fold + 1,
            **evaluate_model(f"CatBoost_fold{fold+1}", y[val_idx], preds),
        })
    return pd.DataFrame(records)


def get_feature_importance(
    model: CatBoostRegressor, feature_names: list[str]
) -> pd.DataFrame:
    return (
        pd.DataFrame({"feature": feature_names, "importance": model.get_feature_importance()})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_catboost_model(model: CatBoostRegressor, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))
    print(f"  CatBoost model saved → {path}")


def load_catboost_model(path: Path) -> CatBoostRegressor:
    model = CatBoostRegressor()
    model.load_model(str(path))
    return model
