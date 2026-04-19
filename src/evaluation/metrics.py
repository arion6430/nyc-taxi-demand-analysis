import numpy as np
import pandas as pd


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))


def mape(y_true, y_pred, eps: float = 1e-8) -> float:
    y_true, y_pred = np.array(y_true, dtype=float), np.array(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def smape(y_true, y_pred) -> float:
    y_true, y_pred = np.array(y_true, dtype=float), np.array(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2 + 1e-8
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100)


def r2_score_ts(y_true, y_pred) -> float:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-8))


def evaluate_model(name: str, y_true, y_pred) -> dict:
    return {
        "model":  name,
        "MAE":    round(mae(y_true, y_pred),   2),
        "RMSE":   round(rmse(y_true, y_pred),  2),
        "MAPE":   round(mape(y_true, y_pred),  3),
        "SMAPE":  round(smape(y_true, y_pred), 3),
        "R2":     round(r2_score_ts(y_true, y_pred), 4),
    }


def build_leaderboard(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
    df.index += 1
    return df
