import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import FIGURES_DIR

FIGURES_DIR = Path(FIGURES_DIR)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 120, "font.size": 11})


def _save(fig, save_path):
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_forecast_vs_actual(y_true, y_pred, model_name: str, save_path=None):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(y_true.values, label="Actual", linewidth=1.2, alpha=0.9)
    ax.plot(y_pred if not hasattr(y_pred, "values") else y_pred.values,
            label=f"{model_name} forecast", linewidth=1.2, linestyle="--")
    ax.set_title(f"{model_name}: Forecast vs Actual")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Trips/hour")
    ax.legend()
    _save(fig, save_path)


def plot_residuals(y_true, y_pred, model_name: str, save_path=None):
    residuals = np.array(y_true) - np.array(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(residuals, bins=50, edgecolor="black", alpha=0.8)
    axes[0].set_title(f"{model_name} — Residuals distribution")
    axes[0].set_xlabel("Residual")

    from scipy import stats
    stats.probplot(residuals, plot=axes[1])
    axes[1].set_title("Q-Q Plot")
    fig.tight_layout()
    _save(fig, save_path)


def plot_feature_importance(
    importance_df: pd.DataFrame, top_n: int = 20, model_name: str = "", save_path=None
):
    top = importance_df.head(top_n)
    fig, ax = plt.subplots(figsize=(8, top_n * 0.35 + 1))
    ax.barh(top["feature"], top["importance"], color="steelblue")
    ax.set_xlabel("Importance")
    ax.set_title(f"{model_name} — Top {top_n} features")
    ax.invert_yaxis()
    _save(fig, save_path)


def plot_model_comparison(leaderboard_df: pd.DataFrame, save_path=None):
    metrics = ["MAE", "RMSE", "SMAPE"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 5))
    for ax, metric in zip(axes, metrics):
        vals = leaderboard_df.set_index("model")[metric]
        vals.plot.barh(ax=ax, color="steelblue")
        ax.set_title(metric)
        ax.invert_yaxis()
        ax.set_xlabel(metric)
    fig.suptitle("Model Comparison", fontsize=13, y=1.01)
    fig.tight_layout()
    _save(fig, save_path)


def plot_demand_heatmap(demand_df: pd.DataFrame, save_path=None):
    df = demand_df.copy()
    df["hour"]       = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    pivot = df.pivot_table(values="demand", index="hour", columns="day_of_week", aggfunc="mean")
    pivot.columns = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(pivot, cmap="YlOrRd", fmt=".0f", annot=True, linewidths=0.3, ax=ax)
    ax.set_title("Mean Hourly Taxi Demand by Hour × Day of Week")
    ax.set_ylabel("Hour of Day")
    _save(fig, save_path)


def plot_shap_summary(shap_values, X, save_path=None):
    try:
        import shap
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X, show=False, max_display=20)
        _save(plt.gcf(), save_path)
    except ImportError:
        print("shap not installed — skipping SHAP plot")
