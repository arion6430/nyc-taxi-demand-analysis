import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st


def _metrics(actual, pred):
    actual, pred = np.array(actual, float), np.array(pred, float)
    mae  = float(np.mean(np.abs(actual - pred)))
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    smape = float(np.mean(np.abs(actual - pred) / ((np.abs(actual) + np.abs(pred)) / 2 + 1e-8)) * 100)
    return mae, rmse, smape


def render_forecast_chart(preds_df: pd.DataFrame, model: str, zoom_days: int = 14):
    st.subheader(f"Прогноз vs Факт — {model}")
    end = preds_df.index[-1]
    start = end - pd.Timedelta(days=zoom_days)
    view = preds_df[preds_df.index >= start]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=view.index, y=view["actual"],
        name="Факт", line=dict(color="#94A3B8", width=1.2),
    ))
    fig.add_trace(go.Scatter(
        x=view.index, y=view[model],
        name=model, line=dict(color="#3B82F6", width=1.5, dash="dash"),
    ))
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", y=1.05),
        margin=dict(t=10, b=20),
        xaxis_title="",
        yaxis_title="Поездок / час",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_error_dist(preds_df: pd.DataFrame, model: str):
    residuals = preds_df["actual"].values - preds_df[model].values
    fig = px.histogram(
        x=residuals, nbins=60,
        labels={"x": "Остаток (факт − прогноз)", "y": "Количество"},
        color_discrete_sequence=["#3B82F6"],
        title="Распределение остатков",
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#EF4444")
    fig.update_layout(margin=dict(t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render_scatter(preds_df: pd.DataFrame, model: str):
    fig = px.scatter(
        x=preds_df["actual"], y=preds_df[model],
        labels={"x": "Факт", "y": "Прогноз"},
        opacity=0.3,
        color_discrete_sequence=["#3B82F6"],
        title="Факт vs Прогноз",
    )
    lim = max(preds_df["actual"].max(), preds_df[model].max())
    fig.add_shape(type="line", x0=0, y0=0, x1=lim, y1=lim,
                  line=dict(color="#EF4444", dash="dash"))
    fig.update_layout(margin=dict(t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render(preds_df: pd.DataFrame):
    ml_models = [c for c in preds_df.columns if c != "actual"]
    model = st.selectbox("Выберите модель", ml_models)
    zoom  = st.slider("Окно просмотра (дней)", 7, 60, 14)

    mae, rmse, smape = _metrics(preds_df["actual"], preds_df[model])
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE",   f"{mae:.1f}")
    c2.metric("RMSE",  f"{rmse:.1f}")
    c3.metric("SMAPE", f"{smape:.2f}%")

    render_forecast_chart(preds_df, model, zoom_days=zoom)

    col1, col2 = st.columns(2)
    with col1:
        render_error_dist(preds_df, model)
    with col2:
        render_scatter(preds_df, model)
