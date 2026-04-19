import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import MLFLOW_TRACKING_URI


def setup_mlflow(
    experiment_name: str,
    tracking_uri: str = MLFLOW_TRACKING_URI,
) -> str:
    mlflow.set_tracking_uri(tracking_uri)
    exp = mlflow.set_experiment(experiment_name)
    print(f"  MLflow experiment: '{experiment_name}'  (id={exp.experiment_id})")
    return exp.experiment_id


def log_sklearn_model(
    run_name: str,
    model,
    params: dict,
    metrics: dict,
    feature_names: list[str] | None = None,
    tags: dict | None = None,
):
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if tags:
            mlflow.set_tags(tags)
        mlflow.sklearn.log_model(model, artifact_path="model")
        if feature_names and hasattr(model, "feature_importances_"):
            imp_df = pd.DataFrame(
                {"feature": feature_names, "importance": model.feature_importances_}
            ).sort_values("importance", ascending=False)
            imp_path = "/tmp/feature_importance.csv"
            imp_df.to_csv(imp_path, index=False)
            mlflow.log_artifact(imp_path, artifact_path="artifacts")
    print(f"  Logged run '{run_name}' — MAE={metrics.get('MAE', '?')}")


def log_catboost_model(
    run_name: str,
    model,
    params: dict,
    metrics: dict,
    feature_names: list[str] | None = None,
):
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        # CatBoost can be logged via sklearn interface
        mlflow.sklearn.log_model(model, artifact_path="model")
        if feature_names:
            imp_df = pd.DataFrame(
                {"feature": feature_names, "importance": model.get_feature_importance()}
            ).sort_values("importance", ascending=False)
            imp_path = "/tmp/feature_importance_catboost.csv"
            imp_df.to_csv(imp_path, index=False)
            mlflow.log_artifact(imp_path, artifact_path="artifacts")
    print(f"  Logged CatBoost run '{run_name}' — MAE={metrics.get('MAE', '?')}")


def log_prophet_model(
    run_name: str,
    model,
    params: dict,
    metrics: dict,
):
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        try:
            import mlflow.prophet
            mlflow.prophet.log_model(model, artifact_path="model")
        except Exception:
            pass  # prophet mlflow integration may not be available
    print(f"  Logged Prophet run '{run_name}' — MAE={metrics.get('MAE', '?')}")


def compare_runs(experiment_name: str) -> pd.DataFrame:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=["metrics.MAE ASC"],
    )
    cols = [c for c in runs.columns if c.startswith("metrics.") or c in ("tags.mlflow.runName",)]
    return runs[cols].rename(columns=lambda c: c.replace("metrics.", "").replace("tags.mlflow.", ""))
