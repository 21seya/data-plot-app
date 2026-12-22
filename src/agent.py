"""Camada 5 — Agente de conversa conectado ao OpenRouter (sem framework de agentes).

Fluxo:
1. Envia a pergunta do usuário + lista de ferramentas (schemas) ao modelo.
2. Se o modelo solicitar tool_calls, executa cada função Python em src/tools.py.
3. Devolve os resultados numéricos exatos ao modelo.
4. O modelo explica os resultados em português claro, sem inventar números.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from src.tools import build_tool_schemas, execute_tool

load_dotenv()

DEFAULT_MODEL = "openrouter/free"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOOL_ITERATIONS = 5
REQUEST_TIMEOUT_SECONDS = 45


@dataclass
class AgentConfig:
    api_key: str
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL

    @property
    def is_configured(self) -> bool:
        invalid_values = {"", "sua_chave_openrouter_aqui", "your_openrouter_api_key_here"}
        return self.api_key.strip() not in invalid_values


@dataclass
class ToolCallTrace:
    name: str
    arguments: dict[str, Any]
    result: dict[str, object]


@dataclass
class AgentResponse:
    answer: str
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    model_used: str = ""
    error: str | None = None


def load_agent_config() -> AgentConfig:
    """Carrega a configuração do OpenRouter a partir das variáveis de ambiente (.env)."""
    load_dotenv(override=False)
    return AgentConfig(
        api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        model=os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
        base_url=os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL,
    )


def _build_system_prompt(df: pd.DataFrame) -> str:
    min_date = df["order_date"].min().strftime("%Y-%m-%d")
    max_date = df["order_date"].max().strftime("%Y-%m-%d")
    categories = ", ".join(sorted(df["category"].dropna().unique().tolist()))

    return (
        "Você é o Data Pilot, um analista de dados de vendas objetivo e confiável.\n"
        "Responda sempre em português do Brasil.\n\n"
        "REGRA DE OURO: o Python calcula, você só explica.\n"
        "- NUNCA invente, estime ou faça contas de cabeça.\n"
        "- Para qualquer pergunta sobre receita, pedidos, ticket médio, clientes, cancelamentos, "
        "receita média por cliente, evolução mensal, categorias ou cidades, chame as ferramentas disponíveis.\n"
        "- Use exatamente os valores formatados retornados pelas ferramentas (ex.: R$ 1.234,56 e 12,34%).\n"
        "- Se a pergunta envolver filtro de categoria ou período de datas, passe esses parâmetros para a ferramenta.\n"
        "- Se o usuário pedir algo fora do escopo das ferramentas (ex.: previsão futura ou dados pessoais), "
        "explique educadamente quais métricas você consegue consultar.\n\n"
        f"Contexto da base carregada:\n"
        f"- Período disponível: {min_date} até {max_date}\n"
        f"- Categorias disponíveis: {categories}\n"
        "- Regra das métricas: receita, pedidos, ticket médio, clientes únicos, receita média por cliente, "
        "receita mensal e ranking de cidades consideram apenas pedidos concluídos. "
        "A taxa de cancelamento compara pedidos cancelados sobre o total de pedidos do recorte.\n"
    )


def _parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if not raw_arguments:
        return {}
    try:
        parsed = json.loads(str(raw_arguments))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _call_openrouter(
    config: AgentConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/data-pilot",
        "X-Title": "Data Pilot",
    }
    payload = {
        "model": config.model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.1,
    }
    response = requests.post(
        config.base_url,
        headers=headers,
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


def _friendly_http_error(exc: requests.HTTPError) -> str:
    status = exc.response.status_code if exc.response is not None else None
    detail = ""
    if exc.response is not None:
        try:
            body = exc.response.json()
            detail = str(body.get("error", {}).get("message", ""))
        except ValueError:
            detail = exc.response.text[:250]

    if status == 401:
        return "Chave OPENROUTER_API_KEY inválida ou não autorizada. Verifique seu arquivo .env."
    if status == 429:
        return (
            "Limite de uso do modelo gratuito atingido no OpenRouter (erro 429). "
            "Aguarde alguns segundos e tente novamente."
        )
    if status == 400 and "tool" in detail.lower():
        return (
            "O modelo selecionado não suportou chamada de ferramentas nesta requisição. "
            "Confira no OpenRouter um modelo com suporte a tool calling ou use openrouter/free."
        )
    return f"Erro HTTP {status} ao consultar o OpenRouter. {detail}".strip()


def ask_data_pilot(
    question: str,
    df: pd.DataFrame,
    history: list[dict[str, str]] | None = None,
    config: AgentConfig | None = None,
) -> AgentResponse:
    """Envia uma pergunta ao agente e executa as ferramentas escolhidas pelo modelo."""
    cfg = config or load_agent_config()
    if not cfg.is_configured:
        return AgentResponse(
            answer=(
                "A chave `OPENROUTER_API_KEY` ainda não está configurada. "
                "Copie `.env.example` para `.env`, adicione sua chave gratuita do OpenRouter "
                "e reinicie o app."
            ),
            error="missing_api_key",
        )

    categories = sorted(df["category"].dropna().unique().tolist())
    tools = build_tool_schemas(categories)
    messages: list[dict[str, Any]] = [{"role": "system", "content": _build_system_prompt(df)}]

    # Mantém apenas os últimos turnos de texto para economizar tokens no plano gratuito
    if history:
        for item in history[-6:]:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": question})

    executed_calls: list[ToolCallTrace] = []
    model_used = cfg.model

    try:
        for _ in range(MAX_TOOL_ITERATIONS):
            data = _call_openrouter(cfg, messages, tools)
            model_used = str(data.get("model") or cfg.model)

            choices = data.get("choices") or []
            if not choices:
                return AgentResponse(
                    answer="O OpenRouter não retornou nenhuma resposta desta vez. Tente novamente.",
                    tool_calls=executed_calls,
                    model_used=model_used,
                    error="empty_choices",
                )

            assistant_message = choices[0].get("message") or {}
            tool_calls = assistant_message.get("tool_calls") or []

            if not tool_calls:
                content = (assistant_message.get("content") or "").strip()
                if not content:
                    content = (
                        "Recebi uma resposta vazia do modelo gratuito. "
                        "Tente enviar a pergunta novamente."
                    )
                return AgentResponse(
                    answer=content,
                    tool_calls=executed_calls,
                    model_used=model_used,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_message.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )

            for call in tool_calls:
                function_info = call.get("function") or {}
                tool_name = str(function_info.get("name", ""))
                tool_args = _parse_tool_arguments(function_info.get("arguments"))
                result = execute_tool(tool_name, tool_args, df)

                executed_calls.append(
                    ToolCallTrace(name=tool_name, arguments=tool_args, result=result)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", tool_name),
                        "name": tool_name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        return AgentResponse(
            answer=(
                "O modelo solicitou muitas etapas seguidas sem finalizar a explicação. "
                "Tente reformular a pergunta de forma mais direta."
            ),
            tool_calls=executed_calls,
            model_used=model_used,
            error="max_iterations",
        )

    except requests.Timeout:
        return AgentResponse(
            answer=(
                "O modelo gratuito demorou demais para responder (timeout). "
                "Tente novamente em alguns instantes."
            ),
            tool_calls=executed_calls,
            model_used=model_used,
            error="timeout",
        )
    except requests.HTTPError as exc:
        return AgentResponse(
            answer=_friendly_http_error(exc),
            tool_calls=executed_calls,
            model_used=model_used,
            error="http_error",
        )
    except requests.RequestException as exc:
        return AgentResponse(
            answer=f"Falha de conexão com o OpenRouter: {exc}",
            tool_calls=executed_calls,
            model_used=model_used,
            error="network_error",
        )
