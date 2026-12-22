"""Camada 3 — Interface Web do Data Pilot (Streamlit + Plotly).

Execute sempre com:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.agent import ToolCallTrace, ask_data_pilot, load_agent_config
from src.metrics import (
    format_brl,
    get_monthly_revenue_df,
    get_summary_metrics,
    get_top_cities_df,
)
from src.prepare_data import load_clean_data

st.set_page_config(
    page_title="Data Pilot — Painel de Vendas + IA",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_clean_data()


def render_sidebar(df: pd.DataFrame) -> str:
    with st.sidebar:
        st.title("Data Pilot")
        st.caption("O Python calcula. A IA só explica.")
        st.divider()

        page = st.radio(
            "Navegação",
            options=["Painel de Vendas", "Conversa com os Dados"],
            index=0,
        )

        st.divider()
        min_date = df["order_date"].min().strftime("%d/%m/%Y")
        max_date = df["order_date"].max().strftime("%d/%m/%Y")
        st.markdown("**Base carregada**")
        st.caption(
            f"{len(df)} pedidos únicos  \n"
            f"Período: {min_date} a {max_date}  \n"
            f"Separador CSV: `;` | Decimal: `,`"
        )

        config = load_agent_config()
        st.markdown("**Status da IA (OpenRouter)**")
        if config.is_configured:
            st.success(f"Conectado • `{config.model}`")
        else:
            st.warning("Configure `OPENROUTER_API_KEY` no arquivo `.env`")

        return page


def render_dashboard(df: pd.DataFrame) -> None:
    st.header("Painel de Vendas")
    st.caption(
        "Métricas de receita, pedidos, ticket médio, clientes únicos, receita média por cliente, "
        "receita mensal e ranking de cidades consideram apenas pedidos **concluídos**."
    )

    categories = ["Todas"] + sorted(df["category"].dropna().unique().tolist())
    min_dt = df["order_date"].min().date()
    max_dt = df["order_date"].max().date()

    col_cat, col_date = st.columns([1.2, 1.8])
    with col_cat:
        selected_category = st.selectbox("Categoria", options=categories, index=0)
    with col_date:
        date_range = st.date_input(
            "Período",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
            format="DD/MM/YYYY",
        )

    start_date_str: str | None = None
    end_date_str: str | None = None
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date_str = date_range[0].isoformat()
        end_date_str = date_range[1].isoformat()
    elif isinstance(date_range, tuple) and len(date_range) == 1:
        start_date_str = date_range[0].isoformat()
        end_date_str = date_range[0].isoformat()

    category_filter = None if selected_category == "Todas" else selected_category
    kpis = get_summary_metrics(
        df,
        category=category_filter,
        start_date=start_date_str,
        end_date=end_date_str,
    )

    row1 = st.columns(3)
    row1[0].metric("Receita Total", str(kpis["total_revenue"]["formatted"]))
    row1[1].metric("Pedidos Concluídos", str(kpis["total_orders"]["formatted"]))
    row1[2].metric("Ticket Médio", str(kpis["average_ticket"]["formatted"]))

    row2 = st.columns(3)
    row2[0].metric("Clientes Únicos", str(kpis["unique_customers"]["formatted"]))
    row2[1].metric("Taxa de Cancelamento", str(kpis["cancellation_rate"]["formatted"]))
    row2[2].metric(
        "Receita Média / Cliente",
        str(kpis["average_revenue_per_customer"]["formatted"]),
        help="Receita total de pedidos concluídos dividida pelo número de clientes únicos (ARPU).",
    )

    st.divider()

    chart_left, chart_right = st.columns([1.45, 1])

    with chart_left:
        st.subheader("Receita por Mês")
        monthly_df = get_monthly_revenue_df(
            df,
            category=category_filter,
            start_date=start_date_str,
            end_date=end_date_str,
        )
        if monthly_df.empty:
            st.info("Nenhum pedido concluído encontrado para os filtros selecionados.")
        else:
            monthly_df = monthly_df.copy()
            monthly_df["receita_fmt"] = monthly_df["revenue"].apply(format_brl)
            fig_monthly = px.bar(
                monthly_df,
                x="year_month",
                y="revenue",
                text="receita_fmt",
                hover_data={"year_month": True, "revenue": ":.2f", "orders": True, "receita_fmt": False},
                labels={"year_month": "Mês", "revenue": "Receita (R$)", "orders": "Pedidos"},
                color_discrete_sequence=["#2563EB"],
            )
            fig_monthly.update_traces(textposition="outside", cliponaxis=False)
            fig_monthly.update_layout(
                xaxis_title="Mês",
                yaxis_title="Receita (R$)",
                yaxis_tickprefix="R$ ",
                margin=dict(t=24, r=16, l=16, b=16),
                height=390,
            )
            st.plotly_chart(fig_monthly, use_container_width=True)

    with chart_right:
        st.subheader("Top 5 Cidades que Mais Vendem")
        top_cities_df = get_top_cities_df(
            df,
            top_n=5,
            category=category_filter,
            start_date=start_date_str,
            end_date=end_date_str,
        )
        if top_cities_df.empty:
            st.info("Sem dados de cidades para os filtros selecionados.")
        else:
            top_cities_df = top_cities_df.sort_values("revenue", ascending=True).copy()
            top_cities_df["receita_fmt"] = top_cities_df["revenue"].apply(format_brl)
            fig_cities = px.bar(
                top_cities_df,
                x="revenue",
                y="city",
                orientation="h",
                text="receita_fmt",
                hover_data={"city": True, "revenue": ":.2f", "orders": True, "receita_fmt": False},
                labels={"city": "Cidade", "revenue": "Receita (R$)", "orders": "Pedidos"},
                color_discrete_sequence=["#0F766E"],
            )
            fig_cities.update_traces(textposition="outside", cliponaxis=False)
            fig_cities.update_layout(
                xaxis_title="Receita (R$)",
                yaxis_title="",
                xaxis_tickprefix="R$ ",
                margin=dict(t=24, r=48, l=16, b=16),
                height=390,
            )
            st.plotly_chart(fig_cities, use_container_width=True)

    with st.expander("Ver amostra dos dados limpos"):
        preview = df.copy()
        if category_filter:
            preview = preview[preview["category"] == category_filter]
        if start_date_str:
            preview = preview[preview["order_date"] >= pd.to_datetime(start_date_str)]
        if end_date_str:
            preview = preview[preview["order_date"] <= pd.to_datetime(end_date_str)]
        st.dataframe(preview, use_container_width=True, hide_index=True)


def _render_tool_traces(traces: list[ToolCallTrace]) -> None:
    if not traces:
        return
    with st.expander(f"Ver cálculo executado pelo Python ({len(traces)} ferramenta(s))"):
        for idx, trace in enumerate(traces, start=1):
            st.markdown(f"**{idx}. `{trace.name}`**")
            st.json({"parametros": trace.arguments, "resultado": trace.result})


def render_chat(df: pd.DataFrame) -> None:
    header_col, clear_col = st.columns([4, 1])
    with header_col:
        st.header("Conversa com os Dados")
        st.caption(
            "Pergunte em português. O modelo do OpenRouter escolhe qual função Python executar "
            "e explica apenas os números retornados pelo código."
        )
    with clear_col:
        st.write("")
        if st.button("Limpar conversa", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    config = load_agent_config()
    if not config.is_configured:
        st.info(
            "Para ativar o chat com IA, copie `.env.example` para `.env`, "
            "preencha `OPENROUTER_API_KEY` com sua chave gratuita do OpenRouter "
            "e reinicie a aplicação."
        )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    suggestions = [
        "Qual foi a receita total e o ticket médio?",
        "Qual é a receita média por cliente?",
        "Quais são as 5 cidades que mais vendem?",
        "Qual foi a receita de Eletrônicos entre 2025-07-01 e 2025-12-31?",
        "Qual é a taxa de cancelamento geral?",
    ]

    st.markdown("**Perguntas sugeridas:**")
    suggestion_cols = st.columns(len(suggestions))
    clicked_prompt: str | None = None
    for idx, suggestion in enumerate(suggestions):
        if suggestion_cols[idx].button(suggestion, key=f"sugg_{idx}", use_container_width=True):
            clicked_prompt = suggestion

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_tool_traces(msg.get("tool_calls", []))
                if msg.get("model_used"):
                    st.caption(f"Modelo: `{msg['model_used']}`")

    user_input = st.chat_input("Faça uma pergunta sobre as vendas (ex.: qual mês vendeu mais?)")
    prompt = clicked_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history_for_agent = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        with st.chat_message("assistant"):
            with st.spinner("Consultando métricas em Python via OpenRouter..."):
                response = ask_data_pilot(prompt, df, history=history_for_agent)

            st.markdown(response.answer)
            _render_tool_traces(response.tool_calls)
            if response.model_used:
                st.caption(f"Modelo: `{response.model_used}`")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response.answer,
                "tool_calls": response.tool_calls,
                "model_used": response.model_used,
            }
        )


def main() -> None:
    df = get_dataset()
    selected_page = render_sidebar(df)

    if selected_page == "Painel de Vendas":
        render_dashboard(df)
    else:
        render_chat(df)


if __name__ == "__main__":
    main()
