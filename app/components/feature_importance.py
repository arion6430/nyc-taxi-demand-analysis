import pandas as pd
import plotly.express as px
import streamlit as st


_FEATURE_GROUPS = {
    "lag_":         "#3B82F6",
    "rolling_":     "#10B981",
    "expanding_":   "#10B981",
    "hour":         "#F59E0B",
    "day_of_week":  "#F59E0B",
    "month":        "#F59E0B",
    "week_of_year": "#F59E0B",
    "is_holiday":   "#EF4444",
    "temperature":  "#8B5CF6",
    "precipitation":"#8B5CF6",
    "snowfall":     "#8B5CF6",
    "windspeed":    "#8B5CF6",
    "weathercode":  "#8B5CF6",
}


def _color(feature: str) -> str:
    for prefix, color in _FEATURE_GROUPS.items():
        if feature.startswith(prefix):
            return color
    return "#94A3B8"


def render_bar(imp_df: pd.DataFrame, model_name: str, top_n: int = 20):
    top = imp_df.head(top_n).copy()
    top["color"] = top["feature"].apply(_color)

    fig = px.bar(
        top, x="importance", y="feature", orientation="h",
        color="feature",
        color_discrete_map={row["feature"]: row["color"] for _, row in top.iterrows()},
        labels={"importance": "Важность", "feature": ""},
        title=f"{model_name} — Топ {top_n} признаков",
    )
    fig.update_layout(showlegend=False, yaxis=dict(autorange="reversed"),
                      margin=dict(t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render_legend():
    st.caption(
        "**Цветовые группы:** "
        ":blue[Лаговые признаки] | "
        ":green[Скользящие / накопленные] | "
        ":orange[Временны́е (час, день, месяц)] | "
        ":red[Праздники] | "
        ":violet[Погода]"
    )


def render_cumulative(imp_df: pd.DataFrame):
    imp_df = imp_df.copy()
    imp_df["cumulative"] = imp_df["importance"].cumsum()
    imp_df["rank"] = range(1, len(imp_df) + 1)

    fig = px.area(
        imp_df, x="rank", y="cumulative",
        labels={"rank": "Ранг признака", "cumulative": "Накопленная важность"},
        title="Кумулятивная важность признаков",
        color_discrete_sequence=["#3B82F6"],
    )
    fig.add_hline(y=0.8, line_dash="dash", line_color="#EF4444",
                  annotation_text="80%", annotation_position="right")
    fig.update_layout(margin=dict(t=50, b=20))
    st.plotly_chart(fig, use_container_width=True)


def render(importance_dict: dict[str, pd.DataFrame]):
    model = st.selectbox("Выберите модель", list(importance_dict.keys()), key="fi_model")
    top_n = st.slider("Топ N признаков", 10, 30, 20, key="fi_topn")

    imp = importance_dict[model].copy().sort_values("importance", ascending=False).reset_index(drop=True)

    render_legend()
    col1, col2 = st.columns([3, 2])
    with col1:
        render_bar(imp, model, top_n)
    with col2:
        render_cumulative(imp)
