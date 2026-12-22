"""Camada 2 — Regras de negócio e cálculo determinístico de métricas.

Regra de ouro: o Python calcula, a IA só explica.
Todas as métricas de receita, pedidos, ticket médio, clientes únicos,
receita média por cliente, receita mensal e ranking de cidades consideram
exclusivamente pedidos com status == 'concluído'.
A taxa de cancelamento compara pedidos 'cancelado' sobre o total de pedidos
do recorte filtrado.
"""

from __future__ import annotations

import pandas as pd

COMPLETED_STATUS = "concluído"
CANCELED_STATUS = "cancelado"


def format_brl(value: float) -> str:
    """Formata um número em moeda brasileira (ex.: R$ 12.345,67)."""
    formatted = f"{value:,.2f}"
    return "R$ " + formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def format_percent(value: float) -> str:
    """Formata um percentual no padrão brasileiro (ex.: 14,25%)."""
    return f"{value:.2f}%".replace(".", ",")


def _filter_dataframe(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Aplica filtros opcionais de categoria e período de datas."""
    filtered = df.copy()

    if category and category.strip().lower() not in {"todas", "all", "todos"}:
        target = category.strip().lower()
        filtered = filtered[filtered["category"].str.strip().str.lower() == target]

    if start_date:
        start_ts = pd.to_datetime(start_date, errors="coerce")
        if pd.notna(start_ts):
            filtered = filtered[filtered["order_date"] >= start_ts]

    if end_date:
        end_ts = pd.to_datetime(end_date, errors="coerce")
        if pd.notna(end_ts):
            filtered = filtered[filtered["order_date"] <= end_ts]

    return filtered


def _completed_orders(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    filtered = _filter_dataframe(df, category=category, start_date=start_date, end_date=end_date)
    return filtered[filtered["status"] == COMPLETED_STATUS]


def _filters_metadata(
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, str | None]:
    clean_category = (
        None
        if not category or category.strip().lower() in {"todas", "all", "todos"}
        else category.strip()
    )
    return {
        "category": clean_category,
        "start_date": start_date or None,
        "end_date": end_date or None,
    }


def get_total_revenue(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Calcula a receita total considerando apenas pedidos concluídos."""
    completed = _completed_orders(df, category=category, start_date=start_date, end_date=end_date)
    value = round(float(completed["revenue"].sum()), 2)
    return {
        "metric": "receita_total",
        "value": value,
        "formatted": format_brl(value),
        "orders_considered": int(completed["order_id"].nunique()),
        "filters": _filters_metadata(category, start_date, end_date),
    }


def get_total_orders(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Conta o total de pedidos concluídos."""
    completed = _completed_orders(df, category=category, start_date=start_date, end_date=end_date)
    value = int(completed["order_id"].nunique())
    return {
        "metric": "total_pedidos_concluidos",
        "value": value,
        "formatted": str(value),
        "filters": _filters_metadata(category, start_date, end_date),
    }


def get_average_ticket(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Calcula o ticket médio (receita total / pedidos concluídos)."""
    completed = _completed_orders(df, category=category, start_date=start_date, end_date=end_date)
    orders_count = int(completed["order_id"].nunique())
    value = round(float(completed["revenue"].sum() / orders_count), 2) if orders_count > 0 else 0.0
    return {
        "metric": "ticket_medio",
        "value": value,
        "formatted": format_brl(value),
        "orders_considered": orders_count,
        "filters": _filters_metadata(category, start_date, end_date),
    }


def get_unique_customers(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Conta clientes únicos com pelo menos um pedido concluído."""
    completed = _completed_orders(df, category=category, start_date=start_date, end_date=end_date)
    value = int(completed["customer_id"].nunique())
    return {
        "metric": "clientes_unicos",
        "value": value,
        "formatted": str(value),
        "filters": _filters_metadata(category, start_date, end_date),
    }


def get_cancellation_rate(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Calcula a taxa de cancelamento (%) sobre todos os pedidos do recorte."""
    filtered = _filter_dataframe(df, category=category, start_date=start_date, end_date=end_date)
    total_orders = int(filtered["order_id"].nunique())
    canceled_orders = int(filtered.loc[filtered["status"] == CANCELED_STATUS, "order_id"].nunique())
    rate = round((canceled_orders / total_orders) * 100.0, 2) if total_orders > 0 else 0.0
    return {
        "metric": "taxa_cancelamento",
        "value": rate,
        "formatted": format_percent(rate),
        "canceled_orders": canceled_orders,
        "total_orders": total_orders,
        "filters": _filters_metadata(category, start_date, end_date),
    }


def get_average_revenue_per_customer(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Métrica nova (evolução): receita média por cliente único (pedidos concluídos)."""
    completed = _completed_orders(df, category=category, start_date=start_date, end_date=end_date)
    unique_customers = int(completed["customer_id"].nunique())
    revenue = float(completed["revenue"].sum())
    value = round(revenue / unique_customers, 2) if unique_customers > 0 else 0.0
    return {
        "metric": "receita_media_por_cliente",
        "value": value,
        "formatted": format_brl(value),
        "unique_customers": unique_customers,
        "total_revenue": round(revenue, 2),
        "filters": _filters_metadata(category, start_date, end_date),
    }


def get_monthly_revenue_df(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Retorna DataFrame com receita mensal e quantidade de pedidos concluídos."""
    completed = _completed_orders(df, category=category, start_date=start_date, end_date=end_date)
    if completed.empty:
        return pd.DataFrame(columns=["year_month", "revenue", "orders"])

    monthly = (
        completed.groupby("year_month", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    monthly["revenue"] = monthly["revenue"].round(2)
    return monthly


def get_monthly_revenue(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Retorna a receita por mês em formato serializável para o agente de IA."""
    monthly = get_monthly_revenue_df(df, category=category, start_date=start_date, end_date=end_date)
    items = [
        {
            "month": row["year_month"],
            "revenue": float(row["revenue"]),
            "formatted_revenue": format_brl(float(row["revenue"])),
            "orders": int(row["orders"]),
        }
        for _, row in monthly.iterrows()
    ]
    return {
        "metric": "receita_mensal",
        "months": items,
        "filters": _filters_metadata(category, start_date, end_date),
    }


def get_top_cities_df(
    df: pd.DataFrame,
    top_n: int = 5,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Gráfico novo (evolução): retorna as N cidades que mais vendem (pedidos concluídos)."""
    completed = _completed_orders(df, category=category, start_date=start_date, end_date=end_date)
    if completed.empty:
        return pd.DataFrame(columns=["city", "revenue", "orders"])

    limit = max(1, min(int(top_n), 20))
    cities = (
        completed.groupby("city", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
        .head(limit)
        .reset_index(drop=True)
    )
    cities["revenue"] = cities["revenue"].round(2)
    return cities


def get_top_cities(
    df: pd.DataFrame,
    top_n: int = 5,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Retorna o ranking das cidades que mais vendem em formato serializável para o chat."""
    cities = get_top_cities_df(
        df,
        top_n=top_n,
        category=category,
        start_date=start_date,
        end_date=end_date,
    )
    items = [
        {
            "rank": idx + 1,
            "city": row["city"],
            "revenue": float(row["revenue"]),
            "formatted_revenue": format_brl(float(row["revenue"])),
            "orders": int(row["orders"]),
        }
        for idx, row in cities.iterrows()
    ]
    return {
        "metric": "top_cidades",
        "top_n": len(items),
        "cities": items,
        "filters": _filters_metadata(category, start_date, end_date),
    }


def get_revenue_by_category(
    df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Retorna o resumo de receita e pedidos concluídos por categoria."""
    completed = _completed_orders(df, start_date=start_date, end_date=end_date)
    if completed.empty:
        return {
            "metric": "receita_por_categoria",
            "categories": [],
            "filters": _filters_metadata(None, start_date, end_date),
        }

    grouped = (
        completed.groupby("category", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    items = [
        {
            "category": row["category"],
            "revenue": round(float(row["revenue"]), 2),
            "formatted_revenue": format_brl(float(row["revenue"])),
            "orders": int(row["orders"]),
        }
        for _, row in grouped.iterrows()
    ]
    return {
        "metric": "receita_por_categoria",
        "categories": items,
        "filters": _filters_metadata(None, start_date, end_date),
    }


def get_summary_metrics(
    df: pd.DataFrame,
    category: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, object]:
    """Agrupa todos os KPIs do painel para garantir consistência entre painel e chat."""
    return {
        "total_revenue": get_total_revenue(df, category, start_date, end_date),
        "total_orders": get_total_orders(df, category, start_date, end_date),
        "average_ticket": get_average_ticket(df, category, start_date, end_date),
        "unique_customers": get_unique_customers(df, category, start_date, end_date),
        "cancellation_rate": get_cancellation_rate(df, category, start_date, end_date),
        "average_revenue_per_customer": get_average_revenue_per_customer(
            df, category, start_date, end_date
        ),
    }
