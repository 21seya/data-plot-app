"""Camada 4 — Definição e execução das ferramentas (Tool Calling).

Sem framework de agentes: cada função de negócio em src/metrics.py é descrita
com nome, descrição clara em português e esquema JSON de parâmetros. O modelo
escolhe qual ferramenta chamar, e o Python executa pelo nome no registro.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from src.metrics import (
    get_average_revenue_per_customer,
    get_average_ticket,
    get_cancellation_rate,
    get_monthly_revenue,
    get_revenue_by_category,
    get_top_cities,
    get_total_orders,
    get_total_revenue,
    get_unique_customers,
)

ToolFunction = Callable[..., dict[str, object]]

TOOL_REGISTRY: dict[str, ToolFunction] = {
    "get_total_revenue": get_total_revenue,
    "get_total_orders": get_total_orders,
    "get_average_ticket": get_average_ticket,
    "get_unique_customers": get_unique_customers,
    "get_cancellation_rate": get_cancellation_rate,
    "get_average_revenue_per_customer": get_average_revenue_per_customer,
    "get_monthly_revenue": get_monthly_revenue,
    "get_top_cities": get_top_cities,
    "get_revenue_by_category": get_revenue_by_category,
}


def _date_category_properties(categories: list[str] | None = None) -> dict[str, Any]:
    category_prop: dict[str, Any] = {
        "type": "string",
        "description": "Filtra por uma categoria específica de produto. Omita para considerar todas.",
    }
    if categories:
        category_prop["enum"] = categories

    return {
        "category": category_prop,
        "start_date": {
            "type": "string",
            "description": "Data inicial opcional no formato YYYY-MM-DD (ex.: 2025-01-01).",
        },
        "end_date": {
            "type": "string",
            "description": "Data final opcional no formato YYYY-MM-DD (ex.: 2025-06-30).",
        },
    }


def build_tool_schemas(categories: list[str] | None = None) -> list[dict[str, Any]]:
    """Monta a lista de ferramentas no formato OpenAI/OpenRouter Tool Calling."""
    common_props = _date_category_properties(categories)

    return [
        {
            "type": "function",
            "function": {
                "name": "get_total_revenue",
                "description": (
                    "Calcula a receita total (faturamento em R$) considerando apenas pedidos concluídos. "
                    "Use quando o usuário perguntar quanto a loja vendeu, faturou ou qual foi a receita total. "
                    "Aceita filtros opcionais de categoria e período de datas."
                ),
                "parameters": {
                    "type": "object",
                    "properties": common_props,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_total_orders",
                "description": (
                    "Conta a quantidade de pedidos concluídos. "
                    "Use quando o usuário perguntar quantos pedidos ou vendas concluídas foram realizados. "
                    "Aceita filtros opcionais de categoria e período de datas."
                ),
                "parameters": {
                    "type": "object",
                    "properties": common_props,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_average_ticket",
                "description": (
                    "Calcula o ticket médio (receita total dividida pelo número de pedidos concluídos). "
                    "Use quando o usuário perguntar qual é o valor médio por pedido ou ticket médio. "
                    "Aceita filtros opcionais de categoria e período de datas."
                ),
                "parameters": {
                    "type": "object",
                    "properties": common_props,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_unique_customers",
                "description": (
                    "Conta quantos clientes únicos (distintos) fizeram ao menos um pedido concluído. "
                    "Use quando o usuário perguntar quantos clientes compraram. "
                    "Aceita filtros opcionais de categoria e período de datas."
                ),
                "parameters": {
                    "type": "object",
                    "properties": common_props,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_cancellation_rate",
                "description": (
                    "Calcula a taxa de cancelamento em percentual (%): pedidos cancelados divididos pelo "
                    "total de pedidos no recorte filtrado. Use quando o usuário perguntar sobre cancelamentos. "
                    "Aceita filtros opcionais de categoria e período de datas."
                ),
                "parameters": {
                    "type": "object",
                    "properties": common_props,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_average_revenue_per_customer",
                "description": (
                    "Calcula a receita média por cliente único (ARPU) considerando pedidos concluídos "
                    "(receita total dividida pelos clientes únicos). Use quando o usuário perguntar quanto "
                    "cada cliente gasta em média ou qual é a receita média por cliente. "
                    "NÃO confunda com ticket médio (que divide por pedidos)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": common_props,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_monthly_revenue",
                "description": (
                    "Retorna a série histórica de receita e quantidade de pedidos concluídos mês a mês (YYYY-MM). "
                    "Use quando o usuário perguntar sobre evolução mensal, melhor/pior mês ou receita por mês."
                ),
                "parameters": {
                    "type": "object",
                    "properties": common_props,
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_top_cities",
                "description": (
                    "Retorna o ranking das cidades que mais vendem em receita (pedidos concluídos). "
                    "Use quando o usuário perguntar quais cidades vendem mais, top cidades ou ranking por cidade."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "top_n": {
                            "type": "integer",
                            "description": "Quantidade de cidades no ranking (padrão: 5, máximo: 20).",
                            "default": 5,
                        },
                        **common_props,
                    },
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_revenue_by_category",
                "description": (
                    "Compara a receita e os pedidos concluídos de todas as categorias de produto. "
                    "Use quando o usuário perguntar qual categoria vende mais ou quiser comparar categorias."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_date": common_props["start_date"],
                        "end_date": common_props["end_date"],
                    },
                    "additionalProperties": False,
                },
            },
        },
    ]


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any] | None,
    df: pd.DataFrame,
) -> dict[str, object]:
    """Executa uma ferramenta registrada pelo nome com validação básica de argumentos."""
    func = TOOL_REGISTRY.get(tool_name)
    if func is None:
        return {
            "error": f"Ferramenta desconhecida: '{tool_name}'.",
            "available_tools": list(TOOL_REGISTRY.keys()),
        }

    raw_args = arguments or {}
    allowed_params = {"category", "start_date", "end_date"}
    if tool_name == "get_top_cities":
        allowed_params.add("top_n")
    elif tool_name == "get_revenue_by_category":
        allowed_params.discard("category")

    filtered_args = {
        key: value
        for key, value in raw_args.items()
        if key in allowed_params and value is not None and value != ""
    }

    try:
        return func(df, **filtered_args)
    except Exception as exc:  # noqa: BLE001 - retorna erro estruturado ao modelo
        return {
            "error": f"Erro ao executar '{tool_name}': {exc}",
            "arguments": filtered_args,
        }
