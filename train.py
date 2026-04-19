"""
Full training pipeline: data → features → models → leaderboard.
Run: python train.py
"""
import sys
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config import (
    HOURLY_DEMAND_PATH, FEATURES_PATH, MODELS_DIR, LEADERBOARD_PATH,
    WEATHER_PATH, HOLIDAYS_PATH,
    MLFLOW_EXP_BASELINES, MLFLOW_EXP_ML,
    TEST_MONTHS,
)
from src.data.downloader import download_year
from src.data.cleaner import clean_raw
from src.data.aggregator import aggregate_hourly
from src.data.loader import load_raw_files
from src.data.external import (
    fetch_weather_open_meteo, build_holiday_dataframe,
    save_weather, save_holidays, load_weather, load_holidays,
)
from src.features.builder import build_feature_matrix, get_feature_columns, train_test_split_temporal
from src.models.baseline import run_all_baselines
from src.models.xgboost_model import train_xgboost, get_feature_importance as xgb_importance
from src.models.lightgbm_model import train_lightgbm, get_feature_importance as lgbm_importance
from src.models.catboost_model import train_catboost, get_feature_importance as cb_importance, save_catboost_model
from src.evaluation.metrics import evaluate_model, build_leaderboard
from src.tracking.mlflow_utils import setup_mlflow, log_sklearn_model, log_catboost_model


MODELS_DIR = Path(MODELS_DIR)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def step_download():
    print("\n[1/6] Downloading raw data...")
    from config import DATA_RAW_DIR, DATASET_YEAR, DATASET_MONTHS
    raw_dir = Path(DATA_RAW_DIR)
    if any(raw_dir.glob("*.parquet")):
        print("  Raw files already exist — skipping download.")
        return
    download_year(DATA_RAW_DIR)


def step_process():
    print("\n[2/6] Processing → hourly demand...")
    if Path(HOURLY_DEMAND_PATH).exists():
        print(f"  {HOURLY_DEMAND_PATH} already exists — skipping.")
        return
    from config import DATA_RAW_DIR
    raw = load_raw_files(DATA_RAW_DIR)
    cleaned = clean_raw(raw)
    hourly = aggregate_hourly(cleaned)
    Path(HOURLY_DEMAND_PATH).parent.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(HOURLY_DEMAND_PATH)
    print(f"  Saved hourly demand: {hourly.shape}")


def step_external():
    print("\n[3/6] Fetching external data (weather + holidays)...")
    if not Path(WEATHER_PATH).exists():
        weather = fetch_weather_open_meteo()
        save_weather(weather)
    else:
        print("  Weather already cached.")

    if not Path(HOLIDAYS_PATH).exists():
        holidays = build_holiday_dataframe()
        save_holidays(holidays)
    else:
        print("  Holidays already cached.")


def step_features():
    print("\n[4/6] Building feature matrix...")
    if Path(FEATURES_PATH).exists():
        print(f"  {FEATURES_PATH} already exists — skipping.")
        return
    demand = pd.read_parquet(HOURLY_DEMAND_PATH)
    weather = load_weather()
    holidays = load_holidays()
    features = build_feature_matrix(demand, weather, holidays)
    features.to_parquet(FEATURES_PATH)
    print(f"  Saved features: {features.shape}")


def step_baselines(train_demand, test_demand):
    print("\n[5/6] Training baselines...")
    setup_mlflow(MLFLOW_EXP_BASELINES)
    preds = run_all_baselines(train_demand, test_demand)
    results = []
    for name, pred in preds.items():
        metrics = evaluate_model(name, test_demand.values, pred.values)
        results.append(metrics)
        print(f"  {name}: MAE={metrics['MAE']}")
    return results


def step_ml_models(df, train_df, test_df, feature_cols):
    print("\n[6/6] Training ML models...")
    setup_mlflow(MLFLOW_EXP_ML)

    X_train = train_df[feature_cols]
    y_train = train_df["demand"]
    X_test  = test_df[feature_cols]
    y_test  = test_df["demand"]

    results = []

    # XGBoost
    print("  XGBoost...")
    xgb_model = train_xgboost(X_train, y_train, X_test, y_test)
    xgb_preds = xgb_model.predict(X_test)
    xgb_metrics = evaluate_model("XGBoost", y_test, xgb_preds)
    results.append(xgb_metrics)
    joblib.dump(xgb_model, MODELS_DIR / "xgboost.pkl")
    imp = xgb_importance(xgb_model, feature_cols)
    imp.to_parquet(MODELS_DIR / "xgb_importance.parquet")
    log_sklearn_model("XGBoost", xgb_model, xgb_model.get_params(), xgb_metrics, feature_cols)
    print(f"    MAE={xgb_metrics['MAE']}")

    # LightGBM
    print("  LightGBM...")
    lgb_model = train_lightgbm(X_train, y_train, X_test, y_test)
    lgb_preds = lgb_model.predict(X_test)
    lgb_metrics = evaluate_model("LightGBM", y_test, lgb_preds)
    results.append(lgb_metrics)
    joblib.dump(lgb_model, MODELS_DIR / "lightgbm.pkl")
    imp = lgbm_importance(lgb_model, feature_cols)
    imp.to_parquet(MODELS_DIR / "lgb_importance.parquet")
    log_sklearn_model("LightGBM", lgb_model, lgb_model.get_params(), lgb_metrics, feature_cols)
    print(f"    MAE={lgb_metrics['MAE']}")

    # CatBoost
    print("  CatBoost...")
    cb_model = train_catboost(X_train, y_train, X_test, y_test)
    cb_preds = cb_model.predict(X_test)
    cb_metrics = evaluate_model("CatBoost", y_test, cb_preds)
    results.append(cb_metrics)
    save_catboost_model(cb_model, MODELS_DIR / "catboost.cbm")
    imp = cb_importance(cb_model, feature_cols)
    imp.to_parquet(MODELS_DIR / "cb_importance.parquet")
    log_catboost_model("CatBoost", cb_model, cb_model.get_params(), cb_metrics, feature_cols)
    print(f"    MAE={cb_metrics['MAE']}")

    # Save test predictions for app
    preds_df = pd.DataFrame({
        "actual":   y_test.values,
        "XGBoost":  xgb_preds,
        "LightGBM": lgb_preds,
        "CatBoost": cb_preds,
    }, index=test_df.index)
    preds_df.to_parquet(MODELS_DIR / "test_predictions.parquet")
    print(f"  Saved predictions → {MODELS_DIR / 'test_predictions.parquet'}")

    return results


def main():
    step_download()
    step_process()
    step_external()
    step_features()

    demand = pd.read_parquet(HOURLY_DEMAND_PATH)
    features = pd.read_parquet(FEATURES_PATH)
    feature_cols = get_feature_columns(features)

    train_feat, test_feat = train_test_split_temporal(features, TEST_MONTHS)
    train_demand = demand["demand"][demand.index <= train_feat.index[-1]]
    test_demand  = demand["demand"][demand.index > train_feat.index[-1]]

    baseline_results = step_baselines(train_demand, test_demand)
    ml_results = step_ml_models(features, train_feat, test_feat, feature_cols)

    all_results = baseline_results + ml_results
    leaderboard = build_leaderboard(all_results)
    Path(LEADERBOARD_PATH).parent.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(LEADERBOARD_PATH, index=False)
    print(f"\nLeaderboard saved → {LEADERBOARD_PATH}")
    print(leaderboard.to_string(index=False))


if __name__ == "__main__":
    main()
