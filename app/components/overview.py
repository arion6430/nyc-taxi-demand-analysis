import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_kpi_row(demand: pd.DataFrame):
    total = int(demand["demand"].sum())
    avg_h = int(demand["demand"].mean())
    peak_h = int(demand["demand"].max())
    peak_time = demand["demand"].idxmax().strftime("%d %b, %H:00")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Всего поездок (2023)", f"{total:,}")
    c2.metric("Средний почасовой спрос", f"{avg_h:,}")
    c3.metric("Пиковый почасовой спрос", f"{peak_h:,}")
    c4.metric("Время пика", peak_time)


def render_time_series(demand: pd.DataFrame):
    st.subheader("Почасовой спрос в течение года")
    daily = demand.resample("D")["demand"].sum().reset_index()
    fig = px.line(daily, x="datetime", y="demand",
                  labels={"demand": "Поездок в день", "datetime": ""},
                  color_discrete_sequence=["#3B82F6"])
    fig.update_layout(hovermode="x unified", margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render_heatmap(demand: pd.DataFrame):
    st.subheader("Средний спрос: час × день недели")
    df = demand.copy()
    df["hour"] = df.index.hour
    df["dow"]  = df.index.dayofweek
    pivot = df.groupby(["hour", "dow"])["demand"].mean().unstack()
    pivot.columns = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]

    fig = px.imshow(
        pivot,
        color_continuous_scale="YlOrRd",
        labels={"x": "День недели", "y": "Час суток", "color": "Поездок"},
        aspect="auto",
    )
    fig.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render_monthly_bar(demand: pd.DataFrame):
    st.subheader("Поездки по месяцам")
    monthly = demand.resample("ME")["demand"].sum().reset_index()
    monthly["month"] = monthly["datetime"].dt.strftime("%b")
    fig = px.bar(monthly, x="month", y="demand",
                 labels={"demand": "Всего поездок", "month": ""},
                 color_discrete_sequence=["#3B82F6"])
    fig.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render(demand: pd.DataFrame):
    render_kpi_row(demand)
    st.divider()
    render_time_series(demand)
    col1, col2 = st.columns([3, 2])
    with col1:
        render_heatmap(demand)
    with col2:
        render_monthly_bar(demand)
