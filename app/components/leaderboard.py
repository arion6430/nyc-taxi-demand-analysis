import pandas as pd
import plotly.express as px
import streamlit as st


_METRIC_INFO = {
    "MAE":   ("Средняя абсолютная ошибка", True),
    "RMSE":  ("Среднеквадратичная ошибка", True),
    "MAPE":  ("Средняя абс. процентная ошибка (%)", True),
    "SMAPE": ("Симметричная MAPE (%)", True),
    "R2":    ("Коэффициент детерминации R²", False),
}


def _highlight(df: pd.DataFrame) -> pd.DataFrame.style:
    def color_col(col):
        _, lower_is_better = _METRIC_INFO.get(col.name, ("", True))
        best = col.min() if lower_is_better else col.max()
        return ["background-color: #DCFCE7; font-weight: bold" if v == best else "" for v in col]

    numeric = [c for c in df.columns if c in _METRIC_INFO]
    return df.style.apply(color_col, subset=numeric)


def render_table(lb: pd.DataFrame):
    st.subheader("Таблица результатов моделей")
    st.caption("Отсортировано по MAE (меньше — лучше). Зелёным выделен лучший результат в столбце.")
    styled = _highlight(lb.sort_values("MAE").reset_index(drop=True))
    st.dataframe(styled, use_container_width=True, hide_index=True)


def render_metric_bars(lb: pd.DataFrame):
    metric = st.selectbox("Метрика для визуализации", list(_METRIC_INFO.keys()), key="lb_metric")
    _, lower = _METRIC_INFO[metric]
    df_sorted = lb.sort_values(metric, ascending=lower)

    colors = ["#3B82F6" if m in ("XGBoost", "LightGBM", "CatBoost") else "#94A3B8"
              for m in df_sorted["model"]]

    fig = px.bar(
        df_sorted, x=metric, y="model", orientation="h",
        color="model",
        color_discrete_sequence=colors,
        labels={"model": "", metric: metric},
        title=f"{metric} по моделям",
    )
    fig.update_layout(showlegend=False, margin=dict(t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render_radar(lb: pd.DataFrame):
    st.subheader("Радар по нескольким метрикам")
    metrics = ["MAE", "RMSE", "SMAPE"]
    normed = lb.copy()
    for m in metrics:
        col_max = normed[m].max()
        col_min = normed[m].min()
        normed[m] = 1 - (normed[m] - col_min) / (col_max - col_min + 1e-8)

    fig = px.line_polar(
        normed.melt(id_vars="model", value_vars=metrics),
        r="value", theta="variable", color="model",
        line_close=True,
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(margin=dict(t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render(lb: pd.DataFrame):
    render_table(lb)
    st.divider()
    col1, col2 = st.columns([2, 1])
    with col1:
        render_metric_bars(lb)
    with col2:
        render_radar(lb)
