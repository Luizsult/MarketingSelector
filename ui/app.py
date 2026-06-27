from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.game_solver import solve_game
from core.mcdm_solver import run_mcdm
from core.models import Channel, CriteriaWeights, GameConfig

# Page config
st.set_page_config(
    page_title="MarketingSelector",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CONFIG_DIR = Path(__file__).parent.parent / "config"


# Helpers
@st.cache_data
def _load_defaults() -> tuple[list[dict], dict, dict]:
    ch_raw = yaml.safe_load((CONFIG_DIR / "channels.yaml").read_text())
    game_raw = yaml.safe_load((CONFIG_DIR / "game_scenarios.yaml").read_text())
    return ch_raw["channels"], ch_raw.get("weights", {}), game_raw


def _channel_dataframe(channels: list[Channel]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Канал": ch.name,
            "Охват (млн)": ch.reach,
            "CTR": ch.ctr,
            "Конверсия": ch.conversion_rate,
            "Brand awareness": ch.brand_awareness,
            "CPC (руб)": ch.cost_per_click,
        }
        for ch in channels
    ])


def _radar_chart(channels: list[Channel]) -> go.Figure:
    categories = ["Охват", "CTR", "Конверсия", "Brand aw.", "Эфф. CPC"]
    fig = go.Figure()
    for ch in channels:
        values = [
            ch.reach / max(c.reach for c in channels),
            ch.ctr / max(c.ctr for c in channels),
            ch.conversion_rate / max(c.conversion_rate for c in channels),
            ch.brand_awareness / max(c.brand_awareness for c in channels),
            (1 / ch.cost_per_click) / max(1 / c.cost_per_click for c in channels),
        ]
        values += [values[0]]  # close polygon
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories + [categories[0]],
            fill="toself",
            name=ch.name,
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Профили каналов (нормализованные)",
        height=420,
    )
    return fig


def _payoff_heatmap(config: GameConfig) -> go.Figure:
    A = np.array(config.payoff_matrix)
    fig = px.imshow(
        A,
        x=config.competitor_strategies,
        y=config.our_strategies,
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        text_auto=".2f",
        title="Матрица выигрышей (доля рынка, п.п.)",
        labels={"x": "Стратегия конкурента", "y": "Наша стратегия", "color": "Выигрыш"},
        aspect="auto",
    )
    fig.update_layout(height=380)
    return fig


def _strategy_pie(names: list[str], probs: list[float], title: str) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=names,
        values=probs,
        hole=0.4,
        textinfo="label+percent",
    ))
    fig.update_layout(title=title, height=350)
    return fig


# Sidebar — channel editor
def _sidebar_channels(defaults: list[dict]) -> tuple[list[Channel], CriteriaWeights]:
    st.sidebar.header("Каналы и веса критериев")

    use_defaults = st.sidebar.checkbox("Использовать дефолтные каналы", value=True)

    if use_defaults:
        channels = [Channel(**d) for d in defaults]
    else:
        n = st.sidebar.number_input("Число каналов", min_value=2, max_value=10, value=3, step=1)
        channels = []
        for i in range(int(n)):
            with st.sidebar.expander(f"Канал {i + 1}", expanded=(i == 0)):
                name = st.text_input("Название", value=f"Канал_{i + 1}", key=f"name_{i}")
                reach = st.number_input("Охват (млн)", min_value=0.1, value=5.0, key=f"reach_{i}")
                ctr = st.slider("CTR", 0.0, 1.0, 0.05, 0.001, format="%.3f", key=f"ctr_{i}")
                conv = st.slider("Конверсия", 0.0, 1.0, 0.03, 0.001, format="%.3f", key=f"conv_{i}")
                aw = st.slider("Brand awareness", 0.0, 1.0, 0.5, 0.01, key=f"aw_{i}")
                cpc = st.number_input("CPC (руб)", min_value=0.1, value=20.0, key=f"cpc_{i}")
                channels.append(Channel(
                    name=name, reach=reach, ctr=ctr,
                    conversion_rate=conv, brand_awareness=aw, cost_per_click=cpc,
                ))

    st.sidebar.subheader("Веса критериев")
    w_reach = st.sidebar.slider("Охват", 0.0, 1.0, 0.20, 0.01)
    w_ctr = st.sidebar.slider("CTR", 0.0, 1.0, 0.25, 0.01)
    w_conv = st.sidebar.slider("Конверсия", 0.0, 1.0, 0.30, 0.01)
    w_aw = st.sidebar.slider("Brand awareness", 0.0, 1.0, 0.15, 0.01)
    w_eff = st.sidebar.slider("Эфф. CPC", 0.0, 1.0, 0.10, 0.01)

    total = w_reach + w_ctr + w_conv + w_aw + w_eff
    if total == 0:
        st.sidebar.error("Сумма весов не может быть 0")
        st.stop()

    weights = CriteriaWeights(
        reach=w_reach, ctr=w_ctr, conversion_rate=w_conv,
        brand_awareness=w_aw, cost_efficiency=w_eff,
    )
    st.sidebar.caption(f"Сумма весов: {total:.2f}")
    return channels, weights


# Main
def main() -> None:
    st.title("📊 MarketingSelector")
    st.caption("Выбор рекламной кампании")

    ch_defaults, _, game_raw = _load_defaults()
    channels, weights = _sidebar_channels(ch_defaults)

    game_cfg = GameConfig(
        our_strategies=game_raw["our_strategies"],
        competitor_strategies=game_raw["competitor_strategies"],
        payoff_matrix=game_raw["payoff_matrix"],
    )

    # Run calculations
    try:
        mcdm_result = run_mcdm(channels, weights)
        game_result = solve_game(game_cfg)
    except Exception as exc:
        st.error(f"Ошибка вычислений: {exc}")
        return

    tab1, tab2, tab3 = st.tabs(["MCDM — Каналы", "Игра с конкурентом", "Рекомендации"])

    # Tab 1: MCDM
    with tab1:
        st.subheader("Ранжирование каналов методом TOPSIS")

        col_a, col_b = st.columns([1, 1])
        with col_a:
            df = _channel_dataframe(channels)
            st.dataframe(df, use_container_width=True)

        with col_b:
            names = mcdm_result.channel_names
            scores = mcdm_result.scores
            df_scores = pd.DataFrame({
                "Канал": names,
                "Оценка TOPSIS": scores,
                "Ранг": [mcdm_result.ranking.index(n) + 1 for n in names],
            }).sort_values("Ранг")
            fig_bar = px.bar(
                df_scores, x="Оценка TOPSIS", y="Канал",
                orientation="h",
                color="Оценка TOPSIS",
                color_continuous_scale="Blues",
                title="TOPSIS-оценки каналов",
                text_auto=".3f",
            )
            fig_bar.update_layout(yaxis=dict(categoryorder="total ascending"), height=350)
            st.plotly_chart(fig_bar, use_container_width=True)

        st.plotly_chart(_radar_chart(channels), use_container_width=True)

        st.markdown("**Расстояния до идеального/антиидеального решения:**")
        df_dist = pd.DataFrame({
            "Канал": names,
            "d⁺ (до идеала)": [round(x, 5) for x in mcdm_result.distances_to_ideal],
            "d⁻ (до антиидеала)": [round(x, 5) for x in mcdm_result.distances_to_anti_ideal],
            "C (близость)": [round(x, 4) for x in scores],
        }).sort_values("C (близость)", ascending=False)
        st.dataframe(df_dist, use_container_width=True, hide_index=True)

    # Tab 2: Game
    with tab2:
        st.subheader("Конкурентная игра — Nash-равновесие в смешанных стратегиях")

        st.markdown(
            """
            Игра нулевой суммы: **мы** выбираем стратегию распределения бюджета,
            **конкурент** — ответную стратегию. Выигрыш = изменение доли рынка (п.п.).
            """
        )

        st.plotly_chart(_payoff_heatmap(game_cfg), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                _strategy_pie(
                    game_result.our_strategy_names,
                    game_result.row_strategy,
                    "Наша оптимальная смешанная стратегия",
                ),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                _strategy_pie(
                    game_result.competitor_strategy_names,
                    game_result.col_strategy,
                    "Ожидаемая стратегия конкурента",
                ),
                use_container_width=True,
            )

        v = game_result.game_value
        color = "green" if v >= 0 else "red"
        st.markdown(
            f"**Ценность игры:** <span style='color:{color}; font-size:1.3em'>"
            f"{v:+.4f} п.п. доли рынка</span>",
            unsafe_allow_html=True,
        )

        df_strategies = pd.DataFrame({
            "Наша стратегия": game_result.our_strategy_names,
            "Вероятность": [f"{p:.3f}" for p in game_result.row_strategy],
        })
        st.dataframe(df_strategies, use_container_width=True, hide_index=True)

    # Tab 3: Recommendations
    with tab3:
        st.subheader("Итоговые рекомендации")

        top_channel = mcdm_result.ranking[0]
        top_idx = mcdm_result.channel_names.index(top_channel)
        top_score = mcdm_result.scores[top_idx]
        budget_strategy = game_result.recommended_strategy
        game_value = game_result.game_value

        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Лучший канал (TOPSIS)", top_channel, f"оценка {top_score:.3f}")
        col_m2.metric("Стратегия бюджета", budget_strategy.replace("_", " ").title())
        col_m3.metric("Ожидаемый прирост доли рынка", f"{game_value:+.2f} п.п.")

        st.divider()
        st.markdown("### Полный рейтинг каналов")
        df_full = pd.DataFrame({
            "Ранг": range(1, len(mcdm_result.ranking) + 1),
            "Канал": mcdm_result.ranking,
            "TOPSIS-оценка": [
                round(mcdm_result.scores[mcdm_result.channel_names.index(n)], 4)
                for n in mcdm_result.ranking
            ],
        })
        st.dataframe(df_full, use_container_width=True, hide_index=True)

        st.markdown("### Смешанная стратегия бюджета")
        df_budget = pd.DataFrame({
            "Стратегия": game_result.our_strategy_names,
            "Доля бюджета": [f"{p * 100:.1f}%" for p in game_result.row_strategy],
            "Nash-вероятность": [round(p, 4) for p in game_result.row_strategy],
        }).sort_values("Nash-вероятность", ascending=False)
        st.dataframe(df_budget, use_container_width=True, hide_index=True)

        st.info(
            f"**Вывод:** инвестировать в первую очередь в **{top_channel}** "
            f"(TOPSIS = {top_score:.3f}), распределяя маркетинговый бюджет по стратегии "
            f"**{budget_strategy}** с ожидаемым приростом доли рынка "
            f"**{game_value:+.2f} п.п.**"
        )


if __name__ == "__main__":
    main()