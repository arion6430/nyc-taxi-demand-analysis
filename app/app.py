"""
NYC Taxi Demand Forecasting — Streamlit Dashboard
Запуск: streamlit run app/app.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from config import (
    HOURLY_DEMAND_PATH, LEADERBOARD_PATH, MODELS_DIR,
)
from app.components import demo_data
from app.components import overview, forecast, leaderboard, feature_importance

st.set_page_config(
    page_title="Прогнозирование спроса на такси NYC",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS_DIR = Path(MODELS_DIR)

# ── Загрузка данных ───────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Загрузка данных о спросе...")
def load_demand():
    if Path(HOURLY_DEMAND_PATH).exists():
        return pd.read_parquet(HOURLY_DEMAND_PATH)
    return demo_data.make_demo_demand()


@st.cache_data(show_spinner="Загрузка прогнозов...")
def load_predictions(demand_df):
    path = MODELS_DIR / "test_predictions.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return demo_data.make_demo_predictions(demand_df)


@st.cache_data(show_spinner="Загрузка таблицы результатов...")
def load_leaderboard():
    if Path(LEADERBOARD_PATH).exists():
        return pd.read_csv(LEADERBOARD_PATH)
    return demo_data.make_demo_leaderboard()


@st.cache_data(show_spinner="Загрузка важности признаков...")
def load_importance():
    result = {}
    for model in ("XGBoost", "LightGBM", "CatBoost"):
        slug = model.lower()
        name_map = {"xgboost": "xgb", "lightgbm": "lgb", "catboost": "cb"}
        path = MODELS_DIR / f"{name_map[slug]}_importance.parquet"
        if path.exists():
            result[model] = pd.read_parquet(path)
    if not result:
        result = demo_data.make_demo_feature_importance()
    return result


# ── Боковая панель ────────────────────────────────────────────────────────────

def sidebar():
    with st.sidebar:
        st.title("🚕 NYC Такси")
        st.caption("Дашборд прогнозирования спроса")
        st.divider()

        page = st.radio(
            "Навигация",
            ["📊 Обзор", "🔮 Прогноз", "🏆 Сравнение моделей", "🎯 Важность признаков"],
        )
        st.divider()

        real_data = Path(HOURLY_DEMAND_PATH).exists()
        if real_data:
            st.success("Загружены реальные данные")
        else:
            st.info("Демо-режим — запустите `python train.py` для загрузки реальных данных")

        st.divider()
        st.caption("NYC Yellow Taxi 2023 · Open-Meteo · Праздники NY")

    return page


# ── Главная ───────────────────────────────────────────────────────────────────

def main():
    page = sidebar()

    demand_df  = load_demand()
    preds_df   = load_predictions(demand_df)
    lb_df      = load_leaderboard()
    imp_dict   = load_importance()

    if page == "📊 Обзор":
        st.title("Спрос на такси NYC — Обзор")
        overview.render(demand_df)

    elif page == "🔮 Прогноз":
        st.title("Прогнозы моделей")
        forecast.render(preds_df)

    elif page == "🏆 Сравнение моделей":
        st.title("Сравнение моделей")
        leaderboard.render(lb_df)

    elif page == "🎯 Важность признаков":
        st.title("Важность признаков")
        feature_importance.render(imp_dict)


if __name__ == "__main__":
    main()
