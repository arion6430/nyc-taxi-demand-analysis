import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import LIGHTGBM_PARAMS
from src.evaluation.metrics import evaluate_model


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    params: dict | None = None,
) -> lgb.LGBMRegressor:
    p = {**LIGHTGBM_PARAMS, **(params or {})}
    model = lgb.LGBMRegressor(**p)

    fit_kwargs: dict = {}
    if X_val is not None and y_val is not None:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]

    model.fit(X_train, y_train, **fit_kwargs)
    return model


def lgbm_time_series_cv(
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
        model = train_lightgbm(
            pd.DataFrame(X[train_idx], columns=feature_cols),
            pd.Series(y[train_idx]),
            params=params,
        )
        preds = model.predict(X[val_idx])
        records.append({
            "fold": fold + 1,
            **evaluate_model(f"LGB_fold{fold+1}", y[val_idx], preds),
        })
    return pd.DataFrame(records)


def get_shap_values(model: lgb.LGBMRegressor, X: pd.DataFrame) -> np.ndarray:
    import shap
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(X)


def get_feature_importance(
    model: lgb.LGBMRegressor, feature_names: list[str]
) -> pd.DataFrame:
    return (
        pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def train_quantile_models(
    X_train, y_train, alpha_low: float = 0.05, alpha_high: float = 0.95
) -> tuple:
    low = lgb.LGBMRegressor(objective="quantile", alpha=alpha_low, **{k: v for k, v in LIGHTGBM_PARAMS.items() if k != "n_jobs"}, n_jobs=-1)
    high = lgb.LGBMRegressor(objective="quantile", alpha=alpha_high, **{k: v for k, v in LIGHTGBM_PARAMS.items() if k != "n_jobs"}, n_jobs=-1)
    low.fit(X_train, y_train)
    high.fit(X_train, y_train)
    return low, high
