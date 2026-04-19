from pathlib import Path

# ── Root ──────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent

# ── Data paths ────────────────────────────────────────────────────────────────
DATA_DIR          = ROOT_DIR / "data"
DATA_RAW_DIR      = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_EXTERNAL_DIR = DATA_DIR / "external"

HOURLY_DEMAND_PATH = DATA_PROCESSED_DIR / "hourly_demand.parquet"
FEATURES_PATH      = DATA_PROCESSED_DIR / "features.parquet"
WEATHER_PATH       = DATA_EXTERNAL_DIR  / "weather_2023.csv"
HOLIDAYS_PATH      = DATA_EXTERNAL_DIR  / "nyc_holidays_2023.csv"

# ── Model artifacts ───────────────────────────────────────────────────────────
MODELS_DIR = ROOT_DIR / "models"

# ── Reports ───────────────────────────────────────────────────────────────────
REPORTS_DIR  = ROOT_DIR / "reports"
FIGURES_DIR  = REPORTS_DIR / "figures"
LEADERBOARD_PATH = REPORTS_DIR / "model_comparison.csv"

# ── MLflow ────────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI    = str(ROOT_DIR / "mlruns")
MLFLOW_EXP_BASELINES   = "nyc-taxi-baselines"
MLFLOW_EXP_ML          = "nyc-taxi-ml"

# ── Dataset ───────────────────────────────────────────────────────────────────
DATASET_YEAR   = 2023
DATASET_MONTHS = list(range(1, 13))
TLC_BASE_URL   = "https://d37ci6vzurychx.cloudfront.net/trip-data"

RAW_COLUMNS = [
    "tpep_pickup_datetime",
    "PULocationID",
    "passenger_count",
    "trip_distance",
    "fare_amount",
]

# ── Feature engineering ───────────────────────────────────────────────────────
LAG_HOURS     = [1, 2, 3, 6, 12, 24, 48, 168]
ROLLING_WINDOWS = [3, 6, 12, 24, 48, 168]

# ── Train/test split ──────────────────────────────────────────────────────────
TEST_MONTHS = 2          # last 2 months (Nov–Dec) held out as test set
FORECAST_HORIZON = 24   # 24-hour ahead multi-step horizon

# ── Model defaults ────────────────────────────────────────────────────────────
XGBOOST_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=50,
    eval_metric="mae",
    random_state=42,
    n_jobs=-1,
)

LIGHTGBM_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=63,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)

CATBOOST_PARAMS = dict(
    iterations=500,
    learning_rate=0.05,
    depth=6,
    loss_function="RMSE",
    eval_metric="MAE",
    random_seed=42,
    verbose=0,
)

# ── NYC coordinates (for weather API) ────────────────────────────────────────
NYC_LAT = 40.7128
NYC_LON = -74.0060
